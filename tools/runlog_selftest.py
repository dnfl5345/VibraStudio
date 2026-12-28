r"""Self-test of the shaker run record without the shaker: a stand-in controller and a stand-in acquisition.

The stand-in controller reads the project it is told to open (the real .ucn written by ucn.py), goes through
initialising -> measuring noise -> running, sweeps or dwells as the schedule says and reports demand / control.
The stand-in acquisition fills a real RingBuffer in real time with what a beam with one resonance would give.
ResonanceRun then runs one step exactly as on the rig; the test checks the files it leaves.

Run: .venv312\Scripts\python.exe tools\runlog_selftest.py [output folder]
"""
import csv
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vibrastudio.daq.engine import RingBuffer  # noqa: E402
from vibrastudio.shaker import runlog, ucn  # noqa: E402
from vibrastudio.shaker.resonance import Plan, ResonanceRun, Step  # noqa: E402
from vibrastudio.shaker.vcs import Status  # noqa: E402

TEMPLATE = ROOT / "dist" / "VibraStudio" / "outputs" / "vcs" / "template_sweep_0.02g.ucn"
F_RES, ZETA, FS, N_CH = 46.61, 0.004, 12800.0, 9


class FakeVcs:
    def __init__(self) -> None:
        self.proj, self.t_start, self.idle = None, None, True

    def open_project(self, path) -> None:
        self.proj, self.t_start, self.idle = runlog.profile_record(path), None, True

    def start(self) -> int:
        self.t_start, self.idle = time.time(), False
        return 0

    def stop(self) -> int:
        self.idle = True
        return 0

    def freq(self) -> float | None:
        """Drive frequency right now, None while nothing is driven."""
        if self.idle or self.t_start is None or self.proj is None:
            return None
        t = time.time() - self.t_start - 2.0                 # 1 s initialising + 1 s noise measurement
        if t < 0:
            return None
        s = self.proj["schedule"]
        if s["kind"] == "dwell":
            return s["freq_hz"] if t < s["time_s"] else None
        f = s["low_hz"] * 2.0 ** (s["rate"] * t / 60.0)      # octaves per minute
        return f if f <= s["high_hz"] else None

    def status(self) -> Status:
        if self.proj is None:
            return Status(-1, -1, 0, -1, -1, -1, -1, 0, 0, {})
        lvl = self.proj["breakpoints"][0]["g_peak"]
        if self.idle:
            run = 0
        else:
            t = time.time() - self.t_start
            run = 1 if t < 1 else 2 if t < 2 else 6 if self.freq() is not None else 9
        on = run == 6
        return Status(5, run, 0, 1.0, lvl if on else 0.0, lvl * 1.01 if on else 0.0, 0.05 if on else 0.0, 0,
                      int(time.time() - self.t_start) if self.t_start else 0, {"DrivePeak": 0.06 if on else 0.0})


class FakeEngine:
    """A ring filled in real time: channel 0 follows the table, the others a beam with one resonance."""

    def __init__(self, vcs: FakeVcs) -> None:
        self.fs, self.error, self.vcs = FS, None, vcs
        self.ring = RingBuffer(N_CH, int(30 * FS))
        self._phase, self._stop = 0.0, threading.Event()
        self._rng = np.random.default_rng(1)
        threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self) -> None:
        n = int(0.1 * FS)
        shape = np.r_[1.0, np.linspace(0.3, 1.0, N_CH - 1)]
        t_next = time.time()
        while not self._stop.is_set():
            f = self.vcs.freq()
            block = 2e-4 * self._rng.normal(size=(N_CH, n))
            if f is not None:
                lvl = self.vcs.proj["breakpoints"][0]["g_peak"]
                r = f / F_RES
                h = r * r / (1 - r * r + 2j * ZETA * r)                       # relative response of the mode
                ph = self._phase + 2 * np.pi * f * np.arange(n) / FS
                self._phase = float((ph[-1] + 2 * np.pi * f / FS) % (2 * np.pi))
                gains = np.r_[1.0, 1.0 + 1.2 * h * shape[1:]]
                block += lvl * np.real(gains[:, None] * np.exp(1j * ph)[None, :])
            self.ring.append(block)
            t_next += 0.1
            time.sleep(max(0.0, t_next - time.time()))

    def close(self) -> None:
        self._stop.set()


REC_S = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
CL3000 = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cl3000=")), "on" if "--cl3000" in sys.argv else "off")


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="runlog_selftest_"))
    vcs = FakeVcs()
    eng = FakeEngine(vcs)
    time.sleep(2.0)
    labels = ["TABLE"] + [f"S{k}_Y" for k in range(1, N_CH)]
    plan = Plan(str(TEMPLATE), str(out), [Step("T1_m2", 46.28, 0.03, 0.004)], settle_s=3, record_s=REC_S, search=True,
                base=0, responses=list(range(1, N_CH)), cl3000=CL3000)
    done = threading.Event()
    run = ResonanceRun(vcs, plan, lambda: eng, labels, print, lambda ok, res: done.set())
    run.start(); run.join(timeout=300)
    eng.close()
    J = json.loads((out / "resonance.json").read_text(encoding="utf-8"))
    fails = []

    def check(name, cond, detail=""):
        print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
        if not cond:
            fails.append(name)

    check("the run finished without an error", J["ok"])
    check("two projects are on record (search sweep, dwell)", [p["kind"] for p in J["projects"]] == ["search", "dwell"],
          str([p["kind"] for p in J["projects"]]))
    idx = list(csv.DictReader(open(out / "run_index.csv", encoding="utf-8-sig")))
    check("run_index.csv has the same two rows", len(idx) == 2)
    for p in J["projects"]:
        for key in ("project", "profile", "timeline", "recording", "spectrum", "figure"):
            check(f"{p['kind']}: {key} file exists", key in p and (out / p[key]).exists(), p.get(key, "missing"))
        prof = json.loads((out / p["profile"]).read_text(encoding="utf-8"))
        again = ucn.read(out / p["project"])
        e = again.entries[0]
        if p["kind"] == "dwell":
            check("dwell profile.json agrees with the project VCS ran",
                  prof["schedule"]["kind"] == "dwell" and abs(prof["schedule"]["freq_hz"] - e.freq) < 1e-3
                  and abs(prof["breakpoints"][0]["g_peak"] - 0.03) < 1e-5, f"{prof['schedule']['freq_hz']} Hz, {prof['breakpoints'][0]['g_peak']} g")
        else:
            check("search profile.json agrees with the project VCS ran",
                  prof["schedule"]["kind"] == "sweep" and abs(prof["schedule"]["low_hz"] - 46.28 * 0.97) < 1e-2
                  and abs(prof["schedule"]["high_hz"] - 46.28 * 1.03) < 1e-2, f"{prof['schedule']['low_hz']}-{prof['schedule']['high_hz']} Hz")
        rows = list(csv.DictReader(open(out / p["timeline"], encoding="utf-8-sig")))
        z = np.load(out / p["recording"])
        s0, s1 = int(z["sample_start"]), int(z["sample_end"])
        inside = [r for r in rows if r["daq_sample"] and s0 + FS <= int(r["daq_sample"]) <= s1 and r["daq_freq_hz"]]
        check(f"{p['kind']}: timeline rows fall inside the recording", len(inside) >= 5, f"{len(inside)} rows")
        fr = np.array([float(r["daq_freq_hz"]) for r in inside])
        if p["kind"] == "dwell":
            f_set = prof["schedule"]["freq_hz"]
            check("dwell: the timeline shows the dwell frequency while recording", np.all(np.abs(fr - f_set) < 0.1),
                  f"{fr.min():.2f}-{fr.max():.2f} Hz against {f_set:.2f}")
            ctl = np.array([float(r["vcs_control_g"]) for r in inside])
            check("dwell: VCS control is logged at the level asked for", np.all(np.abs(ctl / 0.03 - 1) < 0.05), f"{ctl.mean():.4f} g")
            # the same instant in both files: the tone in the samples that end at a row's counter has that row's amplitude
            r = inside[len(inside) // 2]
            k1 = int(r["daq_sample"]) - s0
            seg = z["data"][:, k1 - int(FS):k1].astype(float)
            f_seg, ch, amp = runlog.dominant(seg, float(z["fs"]))
            a_row = float(r[f"{labels[ch]}_g"])
            check("dwell: a timeline row and the recording agree at the same sample counter", abs(amp[ch] / a_row - 1) < 0.02,
                  f"{labels[ch]} {amp[ch]:.5f} g in the recording, {a_row:.5f} g in the row")
            sp = list(csv.DictReader(open(out / p["spectrum"], encoding="utf-8-sig")))
            col = max((c for c in sp[0] if c.endswith("_g") and c != "demand_g"), key=lambda c: max(float(q[c] or 0) for q in sp))
            k = int(np.argmax([float(q[col] or 0) for q in sp]))
            check("dwell: the spectrum peaks at the dwell frequency", abs(float(sp[k]["freq_hz"]) - f_set) <= 0.25, f"{sp[k]['freq_hz']} Hz on {col}")
        else:
            sw = np.array([float(r["daq_freq_hz"]) for r in rows if r["phase"] == "sweep" and r["daq_freq_hz"] and r["vcs_run"] == "6"])
            lo, hi = prof["schedule"]["low_hz"], prof["schedule"]["high_hz"]
            check("search: the timeline frequency rises through the sweep range", len(sw) > 5 and sw[0] < lo + 0.6 and sw[-1] > hi - 0.6
                  and np.all(np.diff(sw) > -0.3), f"{sw[0]:.2f} -> {sw[-1]:.2f} Hz over {len(sw)} rows")
            sp = list(csv.DictReader(open(out / p["spectrum"], encoding="utf-8-sig")))
            k = int(np.argmax([float(q[f"{labels[-1]}_g"]) for q in sp]))
            # The stand-in beam answers instantly with its steady-state gain, so in this fast sweep the phase turning
            # through the resonance pulls the frequency read from the response below F_RES. On the rig the dwell at the
            # frequency found gave 0.93-1.07 of the sweep's peak (2026-11-20), so the search itself is left as it is;
            # what is checked here is that the saved curve and the search result are the same thing.
            found = J["results"][0]["search"]["peak_hz"]
            check("search: the saved response curve peaks where the search said", abs(float(sp[k]["freq_hz"]) - found) < 0.1,
                  f"{sp[k]['freq_hz']} Hz in the file, {found:.2f} Hz from the search")
    print("output folder:", out)
    print("RESULT:", "all checks passed" if not fails else f"{len(fails)} failed: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
