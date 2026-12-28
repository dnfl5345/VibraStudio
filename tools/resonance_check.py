r"""Shaker resonance run without the GUI: DAQ + rig + ECON VCS.

VCS must be running with the Sine test open (see vibrastudio/shaker). VibraStudio must be closed
(it would hold the DAQ).

  .venv312\Scripts\python.exe tools\resonance_check.py --template T.ucn --step 46.6:0.02:0.011 [--step ...]
      [--settle 8] [--record 10] [--no-search] [--limit 20] [--rig rigs\cantilever_8triax.json] [--no-daq] [--cl3000 auto|on|off]
  .venv312\Scripts\python.exe tools\resonance_check.py --status
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vibrastudio.shaker.resonance import Plan, ResonanceRun, Step  # noqa: E402
from vibrastudio.shaker.vcs import Vcs, vcs_process_running  # noqa: E402


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--template")
    ap.add_argument("--step", action="append", default=[], help="Hz:g[:zeta]")
    ap.add_argument("--settle", type=float, default=8.0)
    ap.add_argument("--record", type=float, default=10.0)
    ap.add_argument("--limit", type=float, default=20.0)
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--no-daq", action="store_true")
    ap.add_argument("--cl3000", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                    help="KEYENCE CL-3000 displacement sensor: auto = record it if it answers (default), on = required, off")
    ap.add_argument("--rig", default=str(Path(__file__).resolve().parents[1] / "rigs" / "cantilever_8triax.json"))
    ap.add_argument("--out")
    a = ap.parse_args()

    vcs = Vcs()
    s = vcs.status()
    print("VCS:", s.line())
    if a.status:
        print(s.raw)
        vcs.close()
        return 0 if (s.connected or vcs_process_running()) else 1
    if not s.connected and not vcs_process_running():
        vcs.close()
        return 1

    engine, labels, base, resp = None, [], -1, []
    if not a.no_daq:
        from vibrastudio.config import AppConfig
        from vibrastudio.daq.engine import AcquisitionEngine, auto_connect
        from vibrastudio.rig import Rig
        res = auto_connect()
        print(res.summary())
        if not res.ok:
            return 2
        rig = Rig.load(a.rig)
        chans = [c for c in rig.to_channels(res.channels) if c.enabled]
        labels = [c.label for c in chans]
        heights = {sn.name: sn.position_cm[2] for sn in rig.sensors}
        ys = [(heights[c.label.split("_")[0]], i) for i, c in enumerate(chans)
              if c.direction == "Y" and c.label.split("_")[0] in heights]
        base = min(ys)[1]
        resp = [i for _, i in ys if i != base]
        engine = AcquisitionEngine(chans, AppConfig().acquisition)
        engine.start()
        print(f"DAQ: {len(chans)} channels at {engine.fs:g} Hz, base {labels[base]}, responses {[labels[i] for i in resp]}")
        t0 = time.time()
        while engine.iepe_settling() and time.time() - t0 < 60:
            time.sleep(0.5)
        time.sleep(3.0)
        print(f"DAQ settled after {time.time() - t0:.0f} s")

    steps = []
    for n, txt in enumerate(a.step, start=1):
        p = [float(v) for v in txt.split(":")]
        steps.append(Step(f"mode{n}", p[0], p[1], p[2] if len(p) > 2 else 0.0))
    out = a.out or str(Path("outputs") / f"resonance_{datetime.now():%Y%m%d_%H%M%S}")
    plan = Plan(a.template, out, steps, settle_s=a.settle, record_s=a.record, search=not a.no_search,
                limit_g=a.limit, base=base, responses=resp, cl3000=a.cl3000)
    done = {}
    run = ResonanceRun(vcs, plan, lambda: engine, labels, lambda t: print(t, flush=True),
                       lambda ok, results: done.update(ok=ok))
    run.start()
    try:
        while run.is_alive():
            run.join(0.5)
    except KeyboardInterrupt:
        run.request_stop()
        run.join(90)
    if engine is not None:
        engine.stop()
    vcs.close()
    print("output:", out, "| ok:", done.get("ok"))
    return 0 if done.get("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
