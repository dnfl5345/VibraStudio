r"""Run a saved VCS project as it is, and compare what VCS reports with our own accelerometers.

  .venv312\Scripts\python.exe tools\vcs_run_check.py --project P.ucn --seconds 300 [--limit 20] [--out DIR]

VCS must be running with the test type of the project open; VibraStudio must be closed (DAQ).
The project is opened and started through the remote interface, stopped after --seconds (or when
VCS ends or aborts, or a sensor exceeds --limit g). Saved: Y channels + the base sensor, and a
time line of VCS demand / control / drive against the base sensor's frequency and amplitude.
"""
import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vibrastudio.shaker.resonance import peak_frequency, tone  # noqa: E402
from vibrastudio.shaker.vcs import ABORTED, ENDED, IDLE, RUNNING, Vcs, vcs_window_state  # noqa: E402


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--limit", type=float, default=20.0)
    ap.add_argument("--rig", default=str(Path(__file__).resolve().parents[1] / "rigs" / "cantilever_8triax.json"))
    ap.add_argument("--out")
    ap.add_argument("--no-open", action="store_true", help="the project is already open in VCS")
    a = ap.parse_args()
    out = Path(a.out or Path("outputs") / f"vcs_check_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    def say(text: str) -> None:
        print(f"{datetime.now():%H:%M:%S}  {text}", flush=True)

    vcs = Vcs()
    hung, msg = vcs_window_state()
    if hung or msg:
        say(f"VCS is not ready: hung={hung} message={msg!r}")
        return 1

    from vibrastudio.config import AppConfig
    from vibrastudio.daq.engine import AcquisitionEngine, auto_connect
    from vibrastudio.rig import Rig
    res = auto_connect()
    if not res.ok:
        say("DAQ not available: " + res.summary())
        return 2
    rig = Rig.load(a.rig)
    chans = [c for c in rig.to_channels(res.channels) if c.enabled]
    labels = [c.label for c in chans]
    heights = {s.name: s.position_cm[2] for s in rig.sensors}
    ys = sorted((heights[c.label.split("_")[0]], i) for i, c in enumerate(chans)
                if c.direction == "Y" and c.label.split("_")[0] in heights)
    base = ys[0][1]
    keep = sorted({i for _, i in ys} | {i for i, c in enumerate(chans) if c.label.startswith(labels[base].split("_")[0] + "_")})
    engine = AcquisitionEngine(chans, AppConfig().acquisition)
    blocks: list[np.ndarray] = []
    lock = threading.Lock()
    rec = {"on": False}

    def feed(block: np.ndarray) -> None:
        if rec["on"]:
            with lock:
                blocks.append(np.asarray(block[keep], np.float32).copy())

    engine.add_listener(feed)
    engine.start()
    fs = float(engine.fs)
    say(f"DAQ {len(chans)} ch at {fs:g} Hz; base {labels[base]}; saving {[labels[i] for i in keep]}")
    t0 = time.time()
    while engine.iepe_settling() and time.time() - t0 < 60:
        time.sleep(0.5)
    time.sleep(3.0)

    def base_now(seconds: float = 2.0):
        d = np.asarray(engine.ring.latest(int(seconds * fs)), float)
        x = d[base]
        f = peak_frequency(x, fs, 0.5 * fs / 2, span=0.5 * fs / 2 - 3.0)
        amp = float(abs(tone(d[[base]], fs, f)[0])) if np.isfinite(f) else float("nan")
        n = d.shape[1]
        t = np.arange(n) - 0.5 * (n - 1)
        ac = d - d.mean(axis=1, keepdims=True)
        ac = ac - np.outer(ac @ t / (t @ t), t)
        pk = np.abs(ac[:, -int(0.5 * fs):]).max(axis=1)
        k = int(np.argmax(pk))
        return f, amp, float(pk[k]), labels[k]

    f, amp, pk, who = base_now()
    say(f"at rest: base line {1e3 * amp:.2f} mg at {f:.1f} Hz, largest peak {1e3 * pk:.1f} mg ({who})")
    timeline: list[dict] = []
    result = dict(project=a.project, started=datetime.now().isoformat(timespec="seconds"), ok=False, reason="")
    try:
        if not a.no_open:
            vcs.open_project(a.project)
            for _ in range(8):
                time.sleep(0.5)
                hung, msg = vcs_window_state()
                if hung or msg:
                    raise RuntimeError(f"VCS after opening: hung={hung} message={msg!r}")
        s = vcs.status()
        say("VCS: " + s.line())
        if not s.connected or s.run not in (IDLE, ENDED, ABORTED):
            raise RuntimeError("VCS is not idle with a project open")
        rec["on"] = True
        t_rec = time.time()
        say(f"StartTest -> {vcs.start()}")
        t_start, t_run, last, nudged = time.time(), None, "", False
        while True:
            time.sleep(1.0)
            s = vcs.status()
            f, amp, pk, who = base_now()
            now = time.time()
            row = dict(t=round(now - t_start, 1), run=s.run, demand_g=s.demand, control_g=s.control, drive_v=s.drive,
                       level=s.level, base_hz=f, base_g=amp, peak_g=pk, peak_at=who,
                       t_run=None if t_run is None else round(now - t_run, 1))
            timeline.append(row)
            if s.run_text != last:
                last = s.run_text
                say(f"VCS: {s.line()}")
            if s.run == RUNNING and t_run is None:
                t_run = now
            if t_run is not None and int(now - t_run) % 10 == 0:
                say(f"   t={now - t_run:5.0f} s  VCS control {s.control:.4f} / demand {s.demand:.4f} g, drive {s.drive:.3f} V | "
                    f"NI base {amp:.4f} g at {f:6.2f} Hz | largest peak {pk:.2f} g ({who})")
            hung, msg = vcs_window_state()
            if hung or msg:
                raise RuntimeError(f"VCS: hung={hung} message={msg!r}")
            if pk > a.limit:
                raise RuntimeError(f"{who} reached {pk:.1f} g, limit {a.limit:g} g")
            if s.run == ABORTED:
                raise RuntimeError(f"VCS aborted: {s.abort_text or s.abort}")
            if s.run == 5 and not nudged and now - t_start > 8:           # pre-test ended, waiting for Continue
                nudged = True
                say(f"pre-test ended; ContinueTest -> {vcs.resume()}")
            if t_run is not None and s.run in (ENDED, IDLE):
                result.update(ok=True, reason="VCS finished the schedule")
                break
            if t_run is not None and now - t_run >= a.seconds:
                result.update(ok=True, reason=f"stopped after {a.seconds:g} s")
                break
            if t_run is None and now - t_start > 180:
                raise RuntimeError("VCS did not reach the running state in 180 s")
    except Exception as exc:  # noqa: BLE001 - whatever happens, the shaker is stopped below
        result["reason"] = str(exc)
        say(f"STOPPED: {exc}")
    finally:
        try:
            say(f"StopTest -> {vcs.stop()}")
            for _ in range(60):
                time.sleep(0.5)
                s = vcs.status()
                if s.run in (IDLE, ENDED, ABORTED) or not s.connected:
                    break
            say("VCS: " + s.line())
        except Exception as exc:  # noqa: BLE001
            say(f"stop failed: {exc}")
        time.sleep(1.5)
        rec["on"] = False
        f, amp, pk, who = base_now()
        say(f"after stop: base line {1e3 * amp:.2f} mg at {f:.1f} Hz")
        engine.stop()
        vcs.close()
    with lock:
        data = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(keep), 0), np.float32)
    np.savez_compressed(out / "recording.npz", data=data, fs=fs, channels=np.array([labels[i] for i in keep]))
    result.update(seconds_recorded=data.shape[1] / fs, channels=[labels[i] for i in keep], base=labels[base], timeline=timeline)
    (out / "vcs_check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    say(f"saved {out} ({data.shape[1] / fs:.0f} s, {data.shape[0]} ch); result: ok={result['ok']} ({result['reason']})")
    return 0 if result["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
