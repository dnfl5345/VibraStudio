r"""Tables from the shots of pcb_shot.py (relay-board test). No new recording; reads NAME.npz and NAME.cl3000.npz.

  .venv312\Scripts\python.exe tools\pcb_tables.py shots D:\PCB_test\20270104\B0\*.npz
  .venv312\Scripts\python.exe tools\pcb_tables.py phase FILE... [--ref 3] [--side 6 8]
  .venv312\Scripts\python.exe tools\pcb_tables.py harm  FILE... [--n 6]
  .venv312\Scripts\python.exe tools\pcb_tables.py line  FILE --freq 29.66      (or --fps 149.23 --order 4)
  any of them: --map D:\PCB_test\20261231\channel_map.csv   to use a corrected channel map instead of the one stored in the shot

shots  one row per shot: time, drive frequency, board/table/jig amplitude, displacement, um per g, mean position, checks
phase  up-down amplitude of every position, ratio and phase against a reference position; side channels of chosen positions
harm   harmonics of the drive frequency per position and for the displacement sensor (% of the fundamental)
line   is there a separate line at a given frequency close to the drive frequency, or only the skirt of the fundamental

Amplitudes are 0-peak at the drive frequency, means over 5 s pieces (the drive frequency wanders a little, so one fit over
a whole record reads low). The first and last 1 s of a record are left out. g values use the sensitivities stored in the
file (nominal unless the channel map was updated). Phases between accelerometer channels are valid (one task, one clock);
the displacement sensor has its own clock, so no phase is given for it.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vibrastudio.shaker.resonance import tone  # noqa: E402

G = 9.80665
PIECE = 5.0


class Shot:
    def __init__(self, path: str, map_csv: str | None = None) -> None:
        self.path = Path(path)
        z = np.load(path, allow_pickle=False)
        self.x = np.nan_to_num(z["data"].astype(float))
        self.fs = float(z["fs"])
        self.ch = [str(c) for c in z["channels"]]
        self.map = json.loads(str(z["channel_map"]))
        if map_csv:                                   # a corrected channel map instead of the one stored with the shot
            import csv
            with open(map_csv, encoding="utf-8-sig", newline="") as fh:
                rows = {r["physical"]: r for r in csv.DictReader(fh)}
            phys = [str(c) for c in z["physical"]]
            self.map = [dict(position=rows[q]["position"], axis=rows[q]["axis"], vertical=rows[q]["vertical"]) for q in phys]
            self.ch = [f"P{int(m['position']):02d}_{m['axis']}" if m["position"] else c for m, c in zip(self.map, self.ch)]
        self.t_start = str(z["t_start"])
        self.name = self.path.stem
        cl = self.path.with_name(self.name + ".cl3000.npz")
        self.d = self.dfs = None
        self.lost = 0
        if cl.exists():
            c = np.load(cl, allow_pickle=False)
            self.d = c["disp_mm"].astype(float) * 1000.0          # um
            self.dfs = float(c["fs"])
            self.lost = int(c["samples_lost"])
        self.dur = self.x.shape[1] / self.fs
        self._f = None

    # channel lookups ---------------------------------------------------------------
    def positions(self) -> list[int]:
        return sorted({int(m["position"]) for m in self.map if m["position"]})

    def idx(self, pos: int) -> list[int]:
        return [i for i, m in enumerate(self.map) if m["position"] == str(pos)]

    def updown(self, pos: int) -> int | None:
        v = [i for i in self.idx(pos) if self.map[i]["vertical"] == "yes"]
        return v[0] if v else None

    def side(self, pos: int) -> list[int]:
        return [i for i in self.idx(pos) if self.map[i]["vertical"] != "yes"]

    # pieces ------------------------------------------------------------------------
    def pieces(self):
        n = int((self.dur - 2.0) // PIECE)
        for i in range(max(n, 1)):
            t0 = 1.0 + i * PIECE
            t1 = min(t0 + PIECE, self.dur)
            yield t0, t1

    def seg(self, t0: float, t1: float) -> np.ndarray:
        return self.x[:, int(t0 * self.fs):int(t1 * self.fs)]

    def dseg(self, t0: float, t1: float) -> np.ndarray | None:
        if self.d is None:
            return None
        s = self.d[int(t0 * self.dfs):int(t1 * self.dfs)]
        return s if s.size > self.dfs and np.isfinite(s).all() else None

    def drive(self) -> float:
        """Drive frequency of the whole record, from the strongest accelerometer channel."""
        if self._f is None:
            xs = self.seg(1.0, self.dur - 1.0)
            n = xs.shape[1]
            sp = np.abs(np.fft.rfft((xs - xs.mean(axis=1, keepdims=True)) * np.hanning(n), axis=1))
            fr = np.fft.rfftfreq(n, 1 / self.fs)
            band = (fr >= 3) & (fr <= 100)
            self._f = float(fr[np.argmax((sp ** 2).sum(axis=0) * band)])
        return self._f

    def ref_channel(self) -> int:
        for pos in (8, 1):
            k = self.updown(pos) if pos in self.positions() else None
            if k is not None:
                return k
        return int(np.argmax(self.x.std(axis=1)))

    def phasors(self, order: int = 1):
        """Per piece: drive frequency, complex amplitude of every channel at order x drive, displacement amplitude (um)."""
        k = self.ref_channel()
        out = []
        for t0, t1 in self.pieces():
            xs = self.seg(t0, t1)
            fine = np.linspace(self.drive() - 0.5, self.drive() + 0.5, 201)
            f = float(fine[np.argmax([abs(tone(xs[k:k + 1], self.fs, q)[0]) for q in fine])])
            p = tone(xs, self.fs, order * f)
            ds = self.dseg(t0, t1)
            da = float(abs(tone(ds[None, :], self.dfs, order * f)[0])) if ds is not None and order * f < self.dfs / 2.5 else float("nan")
            out.append((f, p, da))
        return out


def mean_phasor(rows, i: int, ref: int | None = None):
    """Mean amplitude of channel i and mean phase against channel ref (deg), over the pieces."""
    amp = float(np.mean([abs(p[i]) for _, p, _ in rows]))
    if ref is None:
        return amp, float("nan"), float("nan")
    ang = np.array([np.angle(p[i] / p[ref], deg=True) for _, p, _ in rows])
    ang = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ang)))))
    sd = float(np.std([np.angle(p[i] / p[ref] * np.exp(-1j * np.radians(ang))) for _, p, _ in rows]) * 180 / np.pi)
    return amp, float(ang), sd


def um(g: float, f: float) -> float:
    return g * G / (2 * np.pi * f) ** 2 * 1e6


def files(args: list[str]) -> list[str]:
    out: list[str] = []
    for a in args:
        hit = sorted(glob.glob(a)) or [a]
        out += [h for h in hit if not h.endswith(".cl3000.npz")]
    return out


# ---- tables -----------------------------------------------------------------------
def t_shots(shots: list[Shot]) -> None:
    print(f"{'shot':<12} {'start':<8} {'s':>5} {'f Hz':>7} {'P08 g':>7} {'P01 g':>7} {'P07/P01':>7} {'disp um':>8} {'um/g':>6} {'mean mm':>8} "
          f"{'3v4 %':>6} {'P03/P01':>7} {'P04/P01':>7} {'P10/P08':>7} {'f range':>13} {'disp range um':>14} {'lost':>4} {'steady':>6}")
    for s in sorted(shots, key=lambda q: q.t_start):
        rows = s.phasors()
        f = float(np.mean([r[0] for r in rows]))
        fr = (min(r[0] for r in rows), max(r[0] for r in rows))
        a = {pos: (mean_phasor(rows, s.updown(pos))[0] if s.updown(pos) is not None else float("nan")) for pos in (1, 3, 4, 7, 8, 10)}
        dd = [r[2] for r in rows if np.isfinite(r[2])]
        disp = float(np.mean(dd)) if dd else float("nan")
        mean_mm = float(np.nanmean(s.d)) / 1000.0 if s.d is not None else float("nan")
        d34 = 100 * abs(a[3] - a[4]) / max(a[3], a[4]) if np.isfinite(a[3]) and np.isfinite(a[4]) else float("nan")
        drange = f"{min(dd):.2f}-{max(dd):.2f}" if dd else "-"
        a8 = [abs(r[1][s.updown(8)]) for r in rows] if s.updown(8) is not None else [1.0]
        steady = "yes" if fr[1] - fr[0] <= 0.15 and (max(a8) - min(a8)) <= 0.03 * np.mean(a8) else "NO"
        print(f"{s.name:<12} {s.t_start[11:19]:<8} {s.dur:5.1f} {f:7.2f} {a[8]:7.3f} {a[1]:7.3f} {a[7] / a[1]:7.3f} {disp:8.2f} {disp / a[8]:6.2f} {mean_mm:8.4f} "
              f"{d34:6.1f} {a[3] / a[1]:7.3f} {a[4] / a[1]:7.3f} {a[10] / a[8]:7.3f} {fr[0]:6.2f}-{fr[1]:<6.2f} {drange:>14} {s.lost:4d} {steady:>6}")
    print("disp um = displacement sensor at the drive frequency (0-pk); um/g = per g of the board (P08); 3v4 = |P03-P04| / larger;")
    print("steady = NO when the drive frequency moved more than 0.15 Hz or the board amplitude more than 3 % between 5 s pieces: the row is then not a result")


def t_phase(shots: list[Shot], ref_pos: int, side: list[int]) -> None:
    for s in shots:
        rows = s.phasors()
        f = float(np.mean([r[0] for r in rows]))
        ref = s.updown(ref_pos)
        if ref is None:
            print(f"{s.name}: no up-down channel for position {ref_pos}")
            continue
        a_ref = mean_phasor(rows, ref)[0]
        print(f"\n{s.name}  {f:.2f} Hz   reference P{ref_pos:02d} ({s.ch[ref]})   phases folded: a value near +-180 means the sensor is mounted the other way round")
        print(f"  {'channel':<8} {'g 0-pk':>8} {'um':>7} {'ratio to ref':>12} {'phase deg':>10} {'sd':>5} {'difference to ref, um':>22}")
        chans = [s.updown(p) for p in s.positions() if s.updown(p) is not None]
        for p in side:
            chans += s.side(p)
        for i in chans:
            a, ph, sd = mean_phasor(rows, i, ref)
            fold = ((ph + 90) % 180) - 90
            diff = abs(a / a_ref * np.exp(1j * np.radians(fold)) - 1) * a_ref if s.map[i]["vertical"] == "yes" else float("nan")
            tag = "" if s.map[i]["vertical"] == "yes" else "  (side)"
            print(f"  {s.ch[i]:<8} {a:8.4f} {um(a, f):7.0f} {a / a_ref:12.4f} {ph:+10.2f} {sd:5.2f} " + (f"{um(diff, f):22.1f}" if np.isfinite(diff) else f"{'':>22}") + tag)
    print("\n'difference to ref' takes the two up-down signals as moving together (phase folded) and includes sensitivity errors: 1 % of 1.5 mm is 15 um.")


def t_harm(shots: list[Shot], n: int) -> None:
    for s in shots:
        base = s.phasors(1)
        f = float(np.mean([r[0] for r in base]))
        chans = [s.updown(p) for p in s.positions() if s.updown(p) is not None]
        a1 = {i: mean_phasor(base, i)[0] for i in chans}
        d1 = float(np.nanmean([r[2] for r in base]))
        print(f"\n{s.name}  drive {f:.3f} Hz   acceleration ratio % (displacement ratio %)")
        print(f"  {'channel':<8} {'f1':>9} " + " ".join(f"{str(k) + 'f':>16}" for k in range(2, n + 1)))
        hs = {k: s.phasors(k) for k in range(2, n + 1)}
        for i in chans:
            cells = []
            for k in range(2, n + 1):
                r = 100 * mean_phasor(hs[k], i)[0] / a1[i]
                cells.append(f"{r:7.2f} ({r / k ** 2:6.3f})")
            print(f"  {s.ch[i]:<8} {a1[i]:7.3f} g " + " ".join(cells))
        if np.isfinite(d1):
            cells = []
            for k in range(2, n + 1):
                dk = float(np.nanmean([r[2] for r in hs[k]]))
                cells.append(f"{'':>7} ({100 * dk / d1:6.2f})" if np.isfinite(dk) else f"{'-':>16}")
            print(f"  {'DISP':<8} {d1:6.2f} um " + " ".join(cells))
        print("  harmonic frequencies: " + ", ".join(f"{k}f = {k * f:.2f} Hz" for k in range(2, n + 1)))


def spectrum(v: np.ndarray, fs: float):
    from scipy.signal.windows import blackmanharris
    n = v.size
    w = blackmanharris(n)
    s = np.abs(np.fft.rfft((v - v.mean()) * w, n * 8)) * 2 / w.sum()
    return np.fft.rfftfreq(n * 8, 1 / fs), s


def t_line(s: Shot, freq: float | None, fps: float | None, order: int) -> None:
    t0, t1 = 1.0, s.dur - 1.0
    k = s.ref_channel()
    f, sp = spectrum(s.seg(t0, t1)[k], s.fs)
    m = (f > s.drive() - 0.5) & (f < s.drive() + 0.5)
    f1 = float(f[m][np.argmax(sp[m])])
    if freq is None:
        hf = order * f1
        freq = abs(hf - round(hf / fps) * fps)
        print(f"{order}f = {hf:.2f} Hz seen at {fps:g} fps folds to {freq:.2f} Hz")
    off = freq - f1
    width = 4.0 / (t1 - t0)
    print(f"{s.name}: {t1 - t0:.0f} s, fundamental {f1:.3f} Hz, looking at {freq:.3f} Hz (offset {off:+.3f} Hz); line width of this window about +-{width:.2f} Hz")
    if abs(off) < 1.5 * width:
        print("  the offset is inside or next to the fundamental's own line: this record is too short to tell")
    chans = [(s.ch[i], s.seg(t0, t1)[i], s.fs) for i in [s.updown(p) for p in s.positions()] if i is not None]
    ds = s.dseg(t0, t1)
    if ds is not None:
        chans.append(("DISP", ds, s.dfs))
    print(f"  {'channel':<8} {'at the frequency %':>18} {'mirror side %':>14} {'floor around %':>15} {'stands out?':>12}")
    for name, v, fs in chans:
        ff, ss = spectrum(v, fs)
        mm = (ff > f1 - 0.5) & (ff < f1 + 0.5)
        a1 = ss[mm].max()
        ff1 = ff[mm][np.argmax(ss[mm])]
        at = lambda q: 100 * ss[np.argmin(abs(ff - q))] / a1  # noqa: E731
        here = max(at(ff1 + off + dq) for dq in np.linspace(-0.02, 0.02, 9))
        mirror = max(at(ff1 - off + dq) for dq in np.linspace(-0.02, 0.02, 9))
        ring = [at(ff1 + o) for o in np.concatenate((np.linspace(off - 0.25, off - 0.08, 15), np.linspace(off + 0.08, off + 0.25, 15)))
                if abs(o) > 1.2 * width]
        floor = float(np.median(ring)) if ring else float("nan")
        verdict = "yes" if np.isfinite(floor) and here > 4 * max(floor, mirror) else "no"
        print(f"  {name:<8} {here:18.3f} {mirror:14.3f} {floor:15.3f} {verdict:>12}")
    # wander of the drive
    rows = s.phasors()
    fs_ = [r[0] for r in rows]
    amps = [abs(r[1][k]) for r in rows]
    print(f"  drive over 5 s pieces: {min(fs_):.3f}-{max(fs_):.3f} Hz, amplitude spread {100 * np.std(amps) / np.mean(amps):.2f} %")
    print("  'stands out' = more than 4x both the floor around it and the same offset on the other side of the fundamental;")
    print("  a skirt from the wandering drive frequency is the same % in every channel and about symmetric.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["shots", "phase", "harm", "line"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--map", help="channel_map.csv to use instead of the map stored with each shot (e.g. a shot taken before the map was corrected)")
    ap.add_argument("--ref", type=int, default=3, help="phase: reference position (default 3)")
    ap.add_argument("--side", type=int, nargs="*", default=[6], help="phase: positions whose side channels are listed too")
    ap.add_argument("--n", type=int, default=6, help="harm: highest harmonic")
    ap.add_argument("--freq", type=float, help="line: frequency to look at, Hz")
    ap.add_argument("--fps", type=float, help="line: camera frame rate; looks at where a harmonic folds to")
    ap.add_argument("--order", type=int, default=4, help="line: harmonic order used with --fps")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    shots = [Shot(p, a.map) for p in files(a.files)]
    if a.table == "shots":
        t_shots(shots)
    elif a.table == "phase":
        t_phase(shots, a.ref, a.side)
    elif a.table == "harm":
        t_harm(shots, a.n)
    else:
        if a.freq is None and a.fps is None:
            ap.error("line needs --freq or --fps")
        for s in shots:
            t_line(s, a.freq, a.fps, a.order)
    return 0


if __name__ == "__main__":
    sys.exit(main())
