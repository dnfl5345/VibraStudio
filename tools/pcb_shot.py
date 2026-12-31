r"""Relay-board vibration test (ATVT-200 table, sine 10-60 Hz): record the accelerometers and the CL-3000
displacement sensor for every shot of the run sheet, and print the values to write on the sheet.

  .venv312\Scripts\python.exe tools\pcb_shot.py [--out D:\folder] [--rate 12800] [--range 50] [--max 180]

One session keeps the DAQ and the displacement sensor open. Type a line, then Enter:

  map                 find which input is which sensor by tapping (writes channel_map.csv)
  12 P1_A_f10_r1      shot: run-sheet number and file name. Recording starts at once; Enter stops it.
  knock NAME [s]      tap test: records s seconds (default 6), prints the lowest peak of every sensor
  unitdisp -0.8855 up check the displacement unit against the value CL-NavigatorN shows for the untouched target
                      (up / down = which way the value goes when the surface comes closer; optional)
  unit 0.1            check the displacement unit with a piece of known thickness (mm) put on the target
  move 4 11           position 4 was moved and is position 11 from now on (logged with the time)
  note TEXT           a line in log.csv (settings changed, anything unusual)
  q                   quit

Files go to <out>\<pose>\NAME.npz (+ NAME.cl3000.npz). Nothing is overwritten: a second NAME becomes
NAME_b, NAME_c. log.csv in <out> gets one row per shot. The accelerometers and the displacement sensor
have separate sample clocks; the files hold what is needed to line them up to some tens of ms.
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vibrastudio.config import AcquisitionConfig, ChannelConfig  # noqa: E402
from vibrastudio.daq.engine import AcquisitionEngine, auto_connect  # noqa: E402
from vibrastudio.shaker.cl3000 import Cl3000, Cl3000Error, Recorder  # noqa: E402
from vibrastudio.shaker.resonance import tone  # noqa: E402

POSITIONS = [1, 3, 4, 6, 7, 8, 9, 10]
PLACE = {1: "table centre", 3: "table corner, camera side", 4: "table corner, far side", 6: "camera A body",
         7: "displacement sensor jig", 8: "board, R9-R10", 9: "board, R2/R3-R5/R6", 10: "R9 top", 11: "camera B tripod"}
EXPECT_TABLE_G = {10: 0.59, 20: 2.17, 30: 5.02, 40: 9.15, 50: 13.2, 60: 24.56}
EXPECT_DISP_UM = {1: {10: 3.9, 20: 14.1, 30: 32.4}, 2: {10: 6.7, 20: 25.4, 30: 60.9}}
LIMIT_BOARD_G = 25.0
NOTICE_BOARD_G = 23.0     # the g values use nominal sensitivities and may be some 10 % off: tell the user from here on
LOG_COLS = ["no", "name", "start", "set_hz", "path", "settings", "remarks", "seconds", "f_hz", "p08_g", "p01_g", "disp_um",
            "p03_p04_diff_pct", "h2_p01_pct", "h2_p08_pct", "p01_horiz_pct", "p11_g", "p08_peak_g", "checks",
            "p07_g", "p07_over_p01", "disp_start", "disp_points", "disp_rate", "disp_lost", "disp_seconds", "disp_unit"]


def say(*a) -> None:
    print(*a, flush=True)


def peak_freq(x: np.ndarray, fs: float, lo: float, hi: float) -> float:
    n = x.size
    sp = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n)))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    m = np.flatnonzero((fr >= lo) & (fr <= hi))
    if m.size < 3:
        return float("nan")
    k = m[np.argmax(sp[m])]
    if 0 < k < sp.size - 1:
        a, b, c = np.log(sp[k - 1] + 1e-30), np.log(sp[k] + 1e-30), np.log(sp[k + 1] + 1e-30)
        den = a - 2 * b + c
        return float(fr[k] + (0.5 * (a - c) / den if den else 0.0) * (fr[1] - fr[0]))
    return float(fr[k])


def top_peaks(x: np.ndarray, fs: float, lo: float, hi: float, count: int = 5) -> list[tuple[float, float]]:
    """(frequency, amplitude 0-pk) of the largest spectral peaks between lo and hi, largest first."""
    n = x.size
    w = np.hanning(n)
    sp = np.abs(np.fft.rfft((x - x.mean()) * w)) * 2.0 / w.sum()
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    k = np.flatnonzero((sp[1:-1] > sp[:-2]) & (sp[1:-1] >= sp[2:])) + 1
    k = k[(fr[k] >= lo) & (fr[k] <= hi)]
    out: list[tuple[float, float]] = []
    for i in k[np.argsort(sp[k])[::-1]]:
        if all(abs(fr[i] - f) > 2.0 for f, _ in out):
            out.append((float(fr[i]), float(sp[i])))
        if len(out) == count:
            break
    return out


def disp_log(disp: dict | None, unit: str) -> dict:
    if disp is None:
        return dict(disp_points=0, disp_unit="no displacement record")
    fs, n = float(disp["fs"]), int(disp["disp_mm"].size)
    t0 = float(disp["t_start_epoch"])
    return dict(disp_start=datetime.fromtimestamp(t0).isoformat(timespec="milliseconds") if np.isfinite(t0) else "", disp_points=n,
                disp_rate=f"{fs:.2f}", disp_lost=int(disp["samples_lost"]), disp_seconds=f"{n / fs:.2f}" if fs > 0 else "", disp_unit=unit)


class Session:
    def __init__(self, a) -> None:
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.lines: queue.Queue = queue.Queue()
        self.cl: Cl3000 | None = None
        self.engine = None
        self.phys: list[str] = []
        self.map: list[dict] = []          # one row per input: physical, position, axis, vertical, serial, sensitivity
        self.settings = ""
        self.unit_ok = False
        self.unit_txt = "UNCONFIRMED (1 count = 0.0001 mm assumed)"

    # -- start ---------------------------------------------------------------------
    def open(self) -> bool:
        res = auto_connect()
        say(res.summary())
        if not res.ok:
            return False
        self.phys = [str(c) for c in res.channels]
        self.load_map()
        acq = AcquisitionConfig(sample_rate=float(self.a.rate), min_val=-float(self.a.range), max_val=float(self.a.range))
        chans = [ChannelConfig(physical_channel=p, label=self.label(i), sensitivity_mv_g=float(self.map[i]["sensitivity_mv_g"] or 100.0))
                 for i, p in enumerate(self.phys)]
        self.engine = AcquisitionEngine(chans, acq, buffer_seconds=30.0)
        self.engine.start()
        try:
            self.cl = Cl3000()
            for attempt in range(3):
                try:
                    self.cl.open()
                    break
                except Cl3000Error:
                    if attempt == 2:
                        raise
                    time.sleep(1.0)
            first, count, value = self.cl.status()
            say(f"CL-3000: now {value:.4f} mm" + ("" if np.isfinite(value) else "  <-- NO VALUE: the target is out of range"))
        except Cl3000Error as exc:
            self.cl = None
            say(f"CL-3000 NOT CONNECTED: shots are recorded without it ({exc})")
        t0 = time.time()
        say("waiting for the accelerometer supply to settle (about 25 s) ...")
        while self.engine.iepe_settling() and time.time() - t0 < 60:
            time.sleep(0.5)
        time.sleep(3.0)
        if self.engine.error:
            say("DAQ ERROR:", self.engine.error)
            return False
        cl_txt = "CL-3000 on USB (its own clock; rate and filter as set in CL-NavigatorN)" if self.cl else "no displacement sensor"
        self.settings = (f"{len(self.phys)} ch NI 9230 IEPE AC-coupled at {self.engine.fs:g} S/s, range +/-{self.a.range:g} g, "
                         f"nominal 100 mV/g, raw (no filter, no averaging); {cl_txt}")
        say(f"ready: {self.settings}")
        free = shutil.disk_usage(self.out).free / 1e9
        say(f"folder {self.out}  (free {free:.0f} GB)")
        if not (self.out / "channel_map.csv").exists():
            say("no channel_map.csv yet: type  map  first")
        self.load_unit()
        if self.cl is not None and not self.unit_ok:
            say("displacement unit not confirmed yet: type  unitdisp VALUE up  (VALUE = what CL-NavigatorN shows now, in mm)")
        return True

    # -- displacement unit ---------------------------------------------------------
    def load_unit(self) -> None:
        path = self.out / "unit_check.json"
        if path.exists():
            u = json.loads(path.read_text(encoding="utf-8"))
            self.unit_ok = bool(u.get("confirmed"))
            self.unit_txt = u.get("text", self.unit_txt)
            say("displacement unit:", self.unit_txt)

    def disp_counts(self, seconds: float) -> np.ndarray:
        rec = Recorder(self.cl)
        rec.begin()
        t_end = time.time() + seconds
        while time.time() < t_end:
            time.sleep(0.25)
            rec.poll()
        c = rec.result()["counts"].astype(np.int64)
        return c[np.abs(c) < 2_000_000_000]

    def do_unit_display(self, shown_mm: float, closer: str) -> None:
        """Confirm the unit against the value CL-NavigatorN shows for the same, untouched target."""
        if self.cl is None:
            say("    no displacement sensor")
            return
        c = self.disp_counts(3.0)
        if c.size < 100:
            say("    no value from the sensor: not decided")
            return
        mine, lo, hi = float(c.mean()) * 1e-4, float(c.min()) * 1e-4, float(c.max()) * 1e-4
        diff_um = (mine - shown_mm) * 1000.0
        if abs(shown_mm) < 0.05:
            say(f"    the shown value {shown_mm:+.4f} mm is too close to zero to tell a unit error: move the target at least 0.05 mm off zero")
            return
        ok = bool(abs(diff_um) <= 5.0)
        sign = {"up": "; value goes UP when the surface comes closer", "down": "; value goes DOWN when the surface comes closer"}.get(closer, "")
        txt = (f"CL-NavigatorN showed {shown_mm:+.4f} mm, this program read {mine:+.4f} mm (3 s, {lo:+.4f} to {hi:+.4f}), difference {diff_um:+.1f} um; "
               + ("1 count = 0.0001 mm CONFIRMED against the KEYENCE display (not an independent thickness check)" if ok
                  else "1 count = 0.0001 mm NOT confirmed (more than 5 um apart)") + sign)
        self.unit_ok, self.unit_txt = ok, txt
        (self.out / "unit_check.json").write_text(json.dumps(dict(confirmed=ok, text=txt, method="KEYENCE display", shown_mm=shown_mm, read_mm=float(mine),
                                                               read_min_mm=float(lo), read_max_mm=float(hi), closer=closer,
                                                               time=datetime.now().isoformat(timespec="seconds")), indent=1), encoding="utf-8")
        self.log(dict(no="", name="", start=datetime.now().isoformat(timespec="seconds"), remarks="unit check: " + txt))
        say("    " + txt)

    def do_unit(self, mm: float) -> None:
        if self.cl is None:
            say("    no displacement sensor")
            return
        say(f"    unit check with a {mm:g} mm piece. Target bare, hands off: press Enter")
        if self.wait_line() is None:
            return
        a = self.disp_counts(3.0)
        say(f"    bare: {a.mean():.1f} counts (spread {a.std():.1f}, {a.size} points). Put the piece on the spot, hands off: press Enter")
        if self.wait_line() is None:
            return
        b = self.disp_counts(3.0)
        if a.size < 100 or b.size < 100:
            say("    no value from the sensor in one of the two states: not decided")
            return
        d = float(b.mean() - a.mean())
        per_mm = abs(d) / mm
        ok = bool(0.8 <= per_mm / 10000.0 <= 1.2)
        sign = "value goes UP when the surface comes closer" if d > 0 else "value goes DOWN when the surface comes closer"
        txt = (f"{mm:g} mm piece changed the value by {d:+.0f} counts ({per_mm:.0f} counts per mm); {sign}; "
               + ("1 count = 0.0001 mm CONFIRMED" if ok else "1 count = 0.0001 mm NOT confirmed"))
        self.unit_ok, self.unit_txt = ok, txt
        (self.out / "unit_check.json").write_text(json.dumps(dict(confirmed=ok, text=txt, piece_mm=mm, bare_counts=float(a.mean()),
                                                               with_piece_counts=float(b.mean()), bare_std=float(a.std()), with_piece_std=float(b.std()),
                                                               time=datetime.now().isoformat(timespec="seconds")), indent=1), encoding="utf-8")
        self.log(dict(no="", name="", start=datetime.now().isoformat(timespec="seconds"), remarks="unit check: " + txt))
        say("    " + txt)
        say("    (the piece's own thickness tolerance and how flat it sits are part of this number)")

    def close(self) -> None:
        if self.engine is not None:
            self.engine.stop()
        if self.cl is not None:
            self.cl.close()

    # -- channel map ---------------------------------------------------------------
    def load_map(self) -> None:
        self.map = [dict(physical=p, position="", axis="XYZ"[i % 3], vertical="", out_of_board="", serial="", sensitivity_mv_g="100") for i, p in enumerate(self.phys)]
        path = self.out / "channel_map.csv"
        if path.exists():
            with open(path, encoding="utf-8-sig", newline="") as fh:
                rows = {r["physical"]: r for r in csv.DictReader(fh)}
            for m in self.map:
                if m["physical"] in rows:
                    m.update({k: rows[m["physical"]].get(k, m[k]) for k in m})
            say(f"channel_map.csv loaded: positions {sorted({int(m['position']) for m in self.map if m['position']})}")

    def save_map(self) -> None:
        with open(self.out / "channel_map.csv", "w", encoding="utf-8-sig", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["physical", "position", "axis", "vertical", "out_of_board", "serial", "sensitivity_mv_g", "sensitivity_source", "label", "place", "note"])
            wr.writeheader()
            for i, m in enumerate(self.map):
                pos = int(m["position"]) if m["position"] else 0
                wr.writerow(dict(m, label=self.label(i), place=PLACE.get(pos, ""), sensitivity_source="nominal (no certificate value yet)",
                                 note="axis letter ASSUMED from the input order ai0/ai1/ai2 = X/Y/Z"))

    def label(self, i: int) -> str:
        m = self.map[i]
        if m["position"]:
            return f"P{int(m['position']):02d}_{m['axis']}"
        return self.phys[i].split("Mod")[-1].replace("/", "_").join(["M", ""])

    def labels(self) -> list[str]:
        return [self.label(i) for i in range(len(self.phys))]

    def chan(self, pos: int, vertical: bool = True) -> list[int]:
        """Input indices of a position: the up-down channel, or the two others."""
        return [i for i, m in enumerate(self.map) if m["position"] and int(m["position"]) == pos and (m["vertical"] == "yes") == vertical]

    def capture(self, seconds: float) -> np.ndarray:
        mark = int(self.engine.ring.total)
        time.sleep(seconds)
        return self.engine.ring.read_range(mark)[0]

    def wait_line(self) -> str | None:
        line = self.lines.get()
        return None if line is None else line.strip()

    def do_map(self) -> None:
        say("Channel map. Cables stay as they are. For each position: Enter, then tap the sensor a few times within 5 s.")
        used: set[int] = set()
        for pos in POSITIONS:
            say(f"\nposition {pos} ({PLACE[pos]}): press Enter, then tap it in any direction   (s = skip, q = stop)")
            ans = self.wait_line()
            if ans is None or ans.lower() == "q":
                break
            if ans.lower() == "s":
                continue
            x = self.capture(5.0)
            hp = x - np.median(x, axis=1, keepdims=True)
            jump = np.abs(hp).max(axis=1) / (np.median(np.abs(hp), axis=1) * 1.4826 + 1e-6)
            mod = jump.reshape(-1, 3).max(axis=1)
            k = int(np.argmax(mod))
            order = np.sort(mod)[::-1]
            say(f"   strongest: inputs {self.phys[3 * k]} .. ai2 (peak {np.abs(hp[3 * k:3 * k + 3]).max():.2f} g; next sensor {order[1] / order[0] * 100:.0f} % of it)")
            if order[0] < 8:
                say("   no clear tap seen: this position is left unassigned (run  map  again later)")
                continue
            if k in used:
                say("   WARNING: these inputs were already given to another position")
            used.add(k)
            say("   now press Enter and tap it UP-DOWN (along the table motion) within 5 s")
            if self.wait_line() is None:
                break
            x = self.capture(5.0)
            hp = x[3 * k:3 * k + 3] - np.median(x[3 * k:3 * k + 3], axis=1, keepdims=True)
            pk = np.abs(hp).max(axis=1)
            v = int(np.argmax(pk))
            say(f"   up-down channel: ai{v} ({'XYZ'[v]})  peaks {pk[0]:.2f} / {pk[1]:.2f} / {pk[2]:.2f} g")
            o = -1
            if pos in (8, 9, 10):
                say("   now press Enter and tap it OUT OF THE BOARD (normal to the board) within 5 s")
                if self.wait_line() is None:
                    break
                x = self.capture(5.0)
                hp = x[3 * k:3 * k + 3] - np.median(x[3 * k:3 * k + 3], axis=1, keepdims=True)
                pk = np.abs(hp).max(axis=1)
                o = int(np.argmax(pk))
                say(f"   out-of-board channel: ai{o} ({'XYZ'[o]})  peaks {pk[0]:.2f} / {pk[1]:.2f} / {pk[2]:.2f} g"
                    + ("   <-- SAME as the up-down channel: tap again later" if o == v else ""))
            for j in range(3):
                self.map[3 * k + j].update(position=str(pos), vertical="yes" if j == v else "no",
                                           out_of_board=("yes" if j == o else "no") if o >= 0 else "")
        self.save_map()
        for i, c in enumerate(self.engine.channels):
            c.label = self.label(i)
        say(f"\nsaved {self.out / 'channel_map.csv'}")
        for pos in POSITIONS:
            v = self.chan(pos)
            say(f"   P{pos:02d} {PLACE[pos]:28s} " + (f"{self.phys[v[0]].rsplit('/', 1)[0]}  up-down = {self.label(v[0])}" if v else "-- not assigned"))

    # -- recording -----------------------------------------------------------------
    def record(self, max_s: float, fixed: bool) -> tuple[np.ndarray, int, float, dict | None, int]:
        """Collect until Enter (or max_s; with fixed, exactly max_s). Returns data, first sample, start time, CL result, lost."""
        eng = self.engine
        parts: list[np.ndarray] = []
        nxt = first = int(eng.ring.total)
        lost = 0
        t_start = time.time()
        rec = None
        if self.cl is not None:
            try:
                rec = Recorder(self.cl, lambda: int(eng.ring.total))
                rec.begin()
            except Cl3000Error as exc:
                say(f"   CL-3000: not recorded ({exc})")
                rec = None
        stop = False
        while not stop:
            try:
                line = self.lines.get(timeout=0.2)
                if not fixed or line is None:
                    stop = True
            except queue.Empty:
                pass
            if time.time() - t_start >= max_s:
                stop = True
            block, a, b = eng.ring.read_range(nxt)
            if b > a:
                if a > nxt:
                    lost += a - nxt
                    parts.append(np.full((block.shape[0], a - nxt), np.nan, np.float32))
                parts.append(block.astype(np.float32))
                nxt = b
            if rec is not None:
                try:
                    rec.poll()
                except Cl3000Error as exc:
                    say(f"   CL-3000: reading stopped ({exc})")
                    rec = None
            if eng.error:
                say("   DAQ ERROR:", eng.error)
                break
        data = np.concatenate(parts, axis=1) if parts else np.zeros((len(self.phys), 0), np.float32)
        return data, first, t_start, (rec.result(float(eng.fs)) if rec is not None else None), lost

    def free_name(self, folder: Path, name: str) -> str:
        cand = [name] + [f"{name}_{c}" for c in "bcdefghijk"]
        for n in cand:
            if not (folder / f"{n}.npz").exists():
                return n
        return f"{name}_{datetime.now():%H%M%S}"

    def save(self, name: str, data, first, t_start, disp, meta: dict) -> Path:
        m = re.match(r"([A-Za-z]+\d*)_", name)
        folder = self.out / (m.group(1) if m and meta.get("kind") != "knock" else "other")
        folder.mkdir(parents=True, exist_ok=True)
        final = self.free_name(folder, name)
        if final != name:
            say(f"   {name} exists already: saved as {final}")
        path = folder / f"{final}.npz"
        fs = float(self.engine.fs)
        np.savez_compressed(path, data=data, fs=fs, channels=np.array(self.labels()), physical=np.array(self.phys),
                            sample_start=np.int64(first), t_start_epoch=np.float64(t_start),
                            t_start=np.array(datetime.fromtimestamp(t_start).isoformat(timespec="milliseconds")),
                            channel_map=np.array(json.dumps(self.map)), meta=np.array(json.dumps(meta)),
                            sensitivity_mv_g=np.array([float(m["sensitivity_mv_g"] or 100.0) for m in self.map]),
                            units=np.array("g with the nominal sensitivity above; volts = data * sensitivity_mv_g / 1000"))
        if disp is not None:
            np.savez_compressed(folder / f"{final}.cl3000.npz", **disp)
        return path

    def log(self, row: dict) -> None:
        path = self.out / "log.csv"
        new = not path.exists()
        with open(path, "a", encoding="utf-8-sig", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=LOG_COLS, extrasaction="ignore")
            if new:
                wr.writeheader()
            wr.writerow(row)

    # -- values for the run sheet ---------------------------------------------------
    def values(self, data: np.ndarray, disp: dict | None, set_hz: float | None, pose: int | None) -> tuple[dict, list[str]]:
        fs = float(self.engine.fs)
        x = np.nan_to_num(data.astype(float))
        out: dict = {}
        warn: list[str] = []

        def one(pos, vertical=True):
            idx = self.chan(pos, vertical)
            return idx if idx else None

        v8, v1 = one(8), one(1)
        ref = v8 or v1
        if ref is None or x.shape[1] < fs:
            return out, ["no channel map (type  map) or record too short: no values"]
        lo, hi = ((set_hz - 5, set_hz + 5) if set_hz else (5.0, 100.0))
        f = peak_freq(x[ref[0]], fs, max(2.0, lo), hi)
        out["f_hz"] = f
        amp = np.abs(tone(x, fs, f))
        amp2 = np.abs(tone(x, fs, 2 * f))
        if v8:
            out["p08_g"] = float(amp[v8[0]])
            out["h2_p08_pct"] = float(100 * amp2[v8[0]] / max(amp[v8[0]], 1e-9))
            pk = float(np.abs(x[[i for i, m in enumerate(self.map) if m["position"] == "8"]]).max())
            out["p08_peak_g"] = pk
            if pk > LIMIT_BOARD_G:
                warn.append(f"STOP: position 8 reached {pk:.1f} g (limit {LIMIT_BOARD_G:g} g). Do not go higher.")
            elif pk > NOTICE_BOARD_G:
                warn.append(f"NOTICE: position 8 reached {pk:.1f} g, above {NOTICE_BOARD_G:g} g (nominal sensitivity, the true value may be 10 % higher)")
        if v1:
            out["p01_g"] = float(amp[v1[0]])
            out["h2_p01_pct"] = float(100 * amp2[v1[0]] / max(amp[v1[0]], 1e-9))
            h = one(1, False)
            if h:
                out["p01_horiz_pct"] = float(100 * max(amp[i] for i in h) / max(amp[v1[0]], 1e-9))
            if set_hz and int(round(set_hz)) in EXPECT_TABLE_G:
                e = EXPECT_TABLE_G[int(round(set_hz))]
                out["_table_expected"] = e
                if not e / 2 <= out["p01_g"] <= e * 2:
                    warn.append(f"STOP AND CHECK: table {out['p01_g']:.2f} g against {e:g} g expected (more than 2x apart)")
        v7 = one(7)
        if v7:
            out["p07_g"] = float(amp[v7[0]])
            if v1:
                out["p07_over_p01"] = float(amp[v7[0]] / max(amp[v1[0]], 1e-9))
        v3, v4, v11 = one(3), one(4), one(11)
        if v3 and v4:
            out["p03_p04_diff_pct"] = float(100 * abs(amp[v3[0]] - amp[v4[0]]) / max(amp[v3[0]], amp[v4[0]], 1e-9))
        if v11:
            i11 = [i for i, m in enumerate(self.map) if m["position"] == "11"]
            out["p11_g"] = float(max(amp[i] for i in i11))
        for key, lim, txt in (("p03_p04_diff_pct", 10, "positions 3 and 4 differ"), ("h2_p01_pct", 10, "2nd harmonic at the table"),
                              ("h2_p08_pct", 10, "2nd harmonic at the board"), ("p01_horiz_pct", 10, "table horizontal / vertical")):
            if key in out and out[key] > lim:
                warn.append(f"check: {txt} {out[key]:.1f} % (limit {lim} %)")
        if "p11_g" in out and out["p11_g"] > 0.05:
            warn.append(f"check: position 11 (camera B tripod) {out['p11_g']:.3f} g (limit 0.05 g)")
        rng = float(self.a.range)
        sat = [self.label(i) for i in range(x.shape[0]) if np.abs(x[i]).max() >= 0.98 * rng]
        if sat:
            warn.append(f"REPEAT: saturated channel(s) {', '.join(sat)}")
        if disp is not None:
            d, dfs = disp["disp_mm"].astype(float), float(disp["fs"])
            ok = np.isfinite(d)
            if ok.mean() < 0.999:
                warn.append(f"REPEAT?: displacement sensor had no value on {100 * (1 - ok.mean()):.1f} % of the points")
            if ok.sum() > dfs and dfs > 2.5 * f:
                d = np.where(ok, d, np.nanmean(d))
                out["disp_um"] = float(abs(tone(d[None, :], dfs, f)[0]) * 1000.0)
                out["_disp_mean_mm"] = float(np.nanmean(d))
                e = EXPECT_DISP_UM.get(pose or 0, {}).get(int(round(set_hz)) if set_hz else -1)
                if e:
                    out["_disp_expected"] = e
                    if not e / 2 <= out["disp_um"] <= e * 2:
                        warn.append(f"STOP AND CHECK: displacement {out['disp_um']:.1f} um against {e:g} um expected (more than 2x apart)")
            if int(disp["samples_lost"]):
                warn.append(f"REPEAT: displacement sensor lost {int(disp['samples_lost'])} points")
        return out, warn

    def shot(self, no: str, name: str) -> None:
        m = re.search(r"_f(\d+(?:\.\d+)?)", name)
        set_hz = float(m.group(1)) if m else None
        mp = re.match(r"P(\d+)_", name)
        pose = int(mp.group(1)) if mp else (1 if name.startswith("B0_") else None)   # B0 = first three check shots, pose-1 values
        say(f">>> RECORDING {name} (no. {no})  --  start the camera now, LED on.  Enter = stop  (max {self.a.max:g} s)")
        data, first, t_start, disp, lost = self.record(float(self.a.max), fixed=False)
        secs = data.shape[1] / float(self.engine.fs)
        val, warn = self.values(data, disp, set_hz, pose)
        if lost:
            warn.append(f"REPEAT: {lost} accelerometer samples lost")
        path = self.save(name, data, first, t_start, disp, dict(no=no, set_hz=set_hz, pose=pose, values=val, warnings=warn, settings=self.settings))
        say(f"    saved {path}  ({secs:.1f} s, {data.shape[0]} ch" + (f", displacement {disp['disp_mm'].size} points at {float(disp['fs']):.1f}/s = {disp['disp_mm'].size / float(disp['fs']):.1f} s, lost {int(disp['samples_lost'])})" if disp else ", NO displacement)"))
        say("    ------------------------------------------------------------")
        if "f_hz" in val:
            say(f"    frequency          {val['f_hz']:.2f} Hz" + (f"   (set {set_hz:g})" if set_hz else ""))
            if "p08_g" in val:
                say(f"    board  (P08)       {val['p08_g']:.3f} g 0-pk     highest instant value {val['p08_peak_g']:.1f} g")
            if "p01_g" in val:
                say(f"    table  (P01)       {val['p01_g']:.3f} g 0-pk" + (f"     expected {val['_table_expected']:g}" if "_table_expected" in val else ""))
            if "p07_g" in val:
                say(f"    jig    (P07)       {val['p07_g']:.3f} g 0-pk" + (f"     {val['p07_over_p01']:.3f} x table" if "p07_over_p01" in val else ""))
            if "disp_um" in val:
                say(f"    displacement       {val['disp_um']:.2f} um 0-pk" + ("  [thickness check open]" if "THICKNESS CHECK OPEN" in self.unit_txt else "" if self.unit_ok else "  [UNIT UNCONFIRMED]") + (f"     expected {val['_disp_expected']:g}" if "_disp_expected" in val else "")
                    + f"     (mean position {val['_disp_mean_mm']:+.3f} mm)")
            chk = []
            for key, txt in (("p03_p04_diff_pct", "3 vs 4"), ("h2_p01_pct", "2nd harm. table"), ("h2_p08_pct", "2nd harm. board"), ("p01_horiz_pct", "table horiz/vert")):
                if key in val:
                    chk.append(f"{txt} {val[key]:.1f} %")
            if "p11_g" in val:
                chk.append(f"P11 {val['p11_g']:.3f} g")
            say("    checks             " + ("; ".join(chk) if chk else "-"))
        for w in warn:
            say("    !!! " + w)
        say("    ------------------------------------------------------------")
        f3 = lambda k: (f"{val[k]:.4g}" if k in val else "")  # noqa: E731
        self.log(dict(no=no, name=path.stem, start=datetime.fromtimestamp(t_start).isoformat(timespec="seconds"), set_hz=set_hz if set_hz else "",
                      path=str(path), settings=self.settings, remarks="", seconds=f"{secs:.1f}", f_hz=f3("f_hz"), p08_g=f3("p08_g"), p01_g=f3("p01_g"),
                      disp_um=f3("disp_um"), p03_p04_diff_pct=f3("p03_p04_diff_pct"), h2_p01_pct=f3("h2_p01_pct"), h2_p08_pct=f3("h2_p08_pct"),
                      p01_horiz_pct=f3("p01_horiz_pct"), p11_g=f3("p11_g"), p08_peak_g=f3("p08_peak_g"), p07_g=f3("p07_g"), p07_over_p01=f3("p07_over_p01"), checks=" | ".join(warn), **disp_log(disp, self.unit_txt)))

    def knock(self, name: str, seconds: float) -> None:
        say(f">>> TAP TEST {name}: {seconds:g} s from now -- tap")
        data, first, t_start, disp, lost = self.record(seconds, fixed=True)
        fs = float(self.engine.fs)
        x = np.nan_to_num(data.astype(float))
        path = self.save(name, data, first, t_start, disp, dict(kind="knock", settings=self.settings))
        say(f"    saved {path}")
        res = []
        say("    five largest spectral peaks 20-1000 Hz (largest first) of the strongest channel of each sensor:")
        for pos in sorted({int(m["position"]) for m in self.map if m["position"]}):
            idx = [i for i, m in enumerate(self.map) if m["position"] == str(pos)]
            best = max(idx, key=lambda i: np.abs(x[i] - x[i].mean()).max())
            pk = top_peaks(x[best], fs, 20.0, 1000.0)
            line = f"P{pos:02d} {self.label(best)} (hit {np.abs(x[best] - x[best].mean()).max():.2f} g): " + ", ".join(f"{f:.1f} Hz {a_:.4f} g" for f, a_ in pk)
            res.append(line)
            say("      " + line + (f"     lowest of these {min(f for f, _ in pk):.1f} Hz" if pk else ""))
        txt = ""
        if disp is not None:
            d, dfs = disp["disp_mm"].astype(float), float(disp["fs"])
            if np.isfinite(d).all() and d.size > dfs:
                pk = top_peaks(d, dfs, 20.0, dfs / 2.2)
                txt = ", ".join(f"{f:.1f} Hz {a_ * 1000:.3f} um" for f, a_ in pk)
                say(f"    displacement sensor (swing {np.ptp(d) * 1000:.1f} um" + ("" if self.unit_ok else ", UNIT UNCONFIRMED") + "): " + txt
                    + ("" if not pk or pk[0][0] >= 200 else "   <-- largest peak below 200 Hz"))
            else:
                say("    displacement sensor: no value on part of the record")
        self.log(dict(no="", name=path.stem, start=datetime.fromtimestamp(t_start).isoformat(timespec="seconds"), path=str(path),
                      settings=self.settings, remarks="tap test: " + " | ".join(res) + (f" | displacement: {txt}" if txt else ""),
                      seconds=f"{x.shape[1] / fs:.1f}", **disp_log(disp, self.unit_txt)))

    def live(self) -> None:
        """Frequency and amplitude over the last 2 s, in two halves, to see whether the drive is steady."""
        fs = float(self.engine.fs)
        x = self.engine.ring.latest(int(2 * fs)).astype(float)
        v8, v1 = self.chan(8), self.chan(1)
        k = (v8 or v1 or [0])[0]
        out = []
        for half in (x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:]):
            f = peak_freq(half[k], fs, 3.0, 100.0)
            a = np.abs(tone(half, fs, f))
            out.append((f, a[k], a[v1[0]] if v1 else float("nan")))
        steady = abs(out[0][0] - out[1][0]) < 0.3 and abs(out[0][1] - out[1][1]) < 0.05 * max(out[1][1], 1e-6)
        say(f"    LIVE {self.label(k)}: {out[0][0]:.2f} Hz {out[0][1]:.3f} g -> {out[1][0]:.2f} Hz {out[1][1]:.3f} g; P01 {out[1][2]:.3f} g; "
            + ("STEADY" if steady and out[1][1] > 0.05 else ("NO DRIVE" if out[1][1] <= 0.05 else "CHANGING")))

    # -- the loop ------------------------------------------------------------------
    def loop(self) -> None:
        def reader() -> None:
            for line in sys.stdin:
                self.lines.put(line)
            self.lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
        while True:
            say("\n[ number name | knock NAME | map | unitdisp -0.8855 up | unit 0.1 | move 4 11 | note TEXT | q ]")
            line = self.wait_line()
            if line is None or line.lower() in ("q", "quit", "exit"):
                break
            if not line:
                continue
            p = line.split()
            cmd = p[0].lower()
            try:
                if cmd == "live":
                    self.live()
                elif cmd == "map":
                    self.do_map()
                elif cmd == "unitdisp" and len(p) in (2, 3):
                    self.do_unit_display(float(p[1]), p[2].lower() if len(p) == 3 else "")
                elif cmd == "unit" and len(p) == 2:
                    self.do_unit(float(p[1]))
                elif cmd == "knock" and len(p) >= 2:
                    self.knock(p[1], float(p[2]) if len(p) > 2 else 6.0)
                elif cmd == "move" and len(p) == 3:
                    n = 0
                    for m in self.map:
                        if m["position"] == str(int(p[1])):
                            m["position"] = str(int(p[2]))
                            n += 1
                    self.save_map()
                    now = datetime.now().isoformat(timespec="seconds")
                    self.log(dict(no="", name="", start=now, remarks=f"position {p[1]} moved, now position {p[2]} ({n} inputs)"))
                    say(f"    position {p[1]} -> {p[2]} ({n} inputs) at {now}; channel_map.csv and log.csv updated")
                elif cmd == "note":
                    self.log(dict(no="", name="", start=datetime.now().isoformat(timespec="seconds"), remarks=line[4:].strip()))
                    say("    noted")
                elif len(p) == 2 and re.fullmatch(r"\d+", p[0]):
                    self.shot(p[0], p[1])
                elif len(p) == 1 and re.match(r"[A-Za-z]", p[0]):
                    self.shot("", p[0])
                else:
                    say("    not understood")
            except Exception as exc:  # noqa: BLE001  keep the session alive during a test day
                say(f"    ERROR: {type(exc).__name__}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(r"D:\PCB_test") / f"{datetime.now():%Y%m%d}"))
    ap.add_argument("--rate", type=float, default=12800.0)
    ap.add_argument("--range", type=float, default=50.0, help="accelerometer range in g")
    ap.add_argument("--max", type=float, default=180.0, help="longest shot in seconds")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    s = Session(a)
    try:
        if not s.open():
            return 2
        s.loop()
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
