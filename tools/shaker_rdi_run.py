r"""One shaker dwell with the RDI camera recording inside the DAQ window, then hand-over and video analysis.

Sequence (this laptop, 192.168.0.160, conducts; the RDI laptop, 192.168.0.161, serves request files):
  1. RDI side: heartbeat fresh, ping says Ready; clock difference measured from several pings.
  2. tools\resonance_check.py runs the search sweep and the dwell (VCS + all DAQ channels).
  3. When the dwell's recording window opens, a record request goes to the RDI laptop.
  4. The dwell recording + a per-channel summary are copied to \\192.168.0.161\RDI_share\daq\<recording name>\.
  5. An analyze request is sent; report, comparison table and figure are copied back next to the DAQ files.

  .venv312\Scripts\python.exe tools\shaker_rdi_run.py --template T.ucn --step 46.28:0.02:0.004 [--video 10] [--record 28]
  .venv312\Scripts\python.exe tools\shaker_rdi_run.py --post-only outputs\shaker_rdi_YYYYMMDD_HHMMSS     (no drive: steps 4-5)

The dwell record is collected while it runs, so --record may exceed the 30 s ring (limit 120 s). The video must start within
(record - video) seconds of the request; the measured overlap is printed and stored either way.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARE = r"\\192.168.0.161\RDI_share"
RIG = ROOT / "rigs" / "cantilever_8triax.json"
MAX_RECORD_S = 120.0


# ---------------------------------------------------------------- request files
def send(req: dict, rid: str) -> str:
    tmp = os.path.join(SHARE, "requests", rid + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(req, f)
    os.replace(tmp, os.path.join(SHARE, "requests", rid + ".json"))
    return os.path.join(SHARE, "status", rid + ".json")


def status(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def wait(path: str, states, timeout: float, poll: float = 0.2):
    end = time.time() + timeout
    while time.time() < end:
        st = status(path)
        if st and st.get("state") in states:
            return st
        time.sleep(poll)
    return status(path)


def heartbeat_age() -> float | None:
    hb = status(os.path.join(SHARE, "status", "_agent_heartbeat.json"))
    return None if not hb else time.time() - hb["t"]["epoch"]


def clock_offset(tag: str, n: int = 5) -> dict:
    """RDI clock minus this PC's clock (seconds), plus the agent's ping answer in 'last'."""
    # 1) readiness: one ping through the agent (it answers in seconds, too coarse for timing)
    last = wait(send({"command": "ping"}, f"clk_{tag}"), ("done", "error"), 40)
    if not last or last.get("state") != "done":
        return {"ok": False, "last": last}
    # 2) timing: the file server stamps a new file's modification time with its own clock, so a write
    #    that takes a few ms bounds the offset to [mtime - t_after, mtime - t_before]
    probe = os.path.join(SHARE, "requests", f"clk_{tag}.probe")
    lo, hi, probes = -1e9, 1e9, []
    try:
        for _ in range(n + 3):
            t0 = time.time()
            with open(probe, "wb") as f:
                f.write(b"x")
                f.flush()
                os.fsync(f.fileno())
            t1 = time.time()
            m = os.stat(probe).st_mtime
            probes.append({"t_before": t0, "t_after": t1, "mtime_rdi": m})
            lo, hi = max(lo, m - t1), min(hi, m - t0)
            time.sleep(0.25)
    finally:
        try:
            os.remove(probe)
        except OSError:
            pass
    if lo > hi:          # clocks drifted during the probes or the stamps are coarse: fall back to the spread
        mids = [p["mtime_rdi"] - (p["t_before"] + p["t_after"]) / 2 for p in probes]
        lo, hi = min(mids), max(mids)
    return {"ok": True, "offset_s": (lo + hi) / 2, "half_width_s": (hi - lo) / 2, "probes": probes, "last": last}


# ---------------------------------------------------------------- hand-over
def accel_summary(npz_path: str, recording: str) -> dict:
    z = np.load(npz_path, allow_pickle=True)
    x, ch, fs = z["data"], [str(c) for c in z["channels"]], float(z["fs"])
    n = x.shape[1]
    t = np.arange(n) / fs
    i = ch.index("S8_Y")
    spec = np.abs(np.fft.rfft(x[i] * np.hanning(n), 8 * n))
    f0 = float(np.fft.rfftfreq(8 * n, 1 / fs)[int(np.argmax(spec))])
    a = 2 * (x * np.exp(-2j * np.pi * f0 * t)).mean(axis=1)
    w2 = (2 * np.pi * f0) ** 2
    rig = json.loads(RIG.read_text(encoding="utf-8"))
    height = {s["name"]: s["position_cm"][2] for s in rig["sensors"]}
    return {
        "recording": recording, "drive_hz_measured": f0, "fs_hz": fs, "n_samples": n,
        "t_start_epoch_pc160": float(z["t_start_epoch"]), "t_start_pc160": str(z["t_start"]),
        "reference_channel": "S8_Y",
        "units": {"amp_g": "g peak", "disp_mm": "mm peak = amp_g*9.80665/(2*pi*f)^2*1000", "phase_deg": "relative to S8_Y"},
        "sensitivity_note": "nominal 100 mV/g on every channel; per-sensor calibration not applied",
        "channels": [{"name": c, "amp_g": float(abs(v)), "disp_mm": float(abs(v) * 9.80665 / w2 * 1000),
                      "phase_deg": float(np.degrees(np.angle(v / a[i]))),
                      "height_cm_above_clamp": height.get(c.split("_")[0])} for c, v in zip(ch, a)],
    }


def copy_atomic(src: str, dst_dir: str) -> None:
    tmp = os.path.join(dst_dir, os.path.basename(src) + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, os.path.join(dst_dir, os.path.basename(src)))


def overlap(summary: dict, cam_final: dict, clk: dict | None) -> dict:
    """Seconds of video inside the DAQ file, on this PC's clock."""
    off = clk["offset_s"] if clk and clk.get("ok") else 0.0
    d0 = summary["t_start_epoch_pc160"]
    d1 = d0 + summary["n_samples"] / summary["fs_hz"]
    v0 = cam_final["t_click"]["epoch"] - off
    v1 = cam_final["t_review_seen"]["epoch"] - off
    return {"clock_offset_used_s": off, "clock_half_width_s": (clk or {}).get("half_width_s"),
            "daq": [d0, d1], "video_on_pc_clock": [v0, v1], "video_s": v1 - v0,
            "overlap_s": max(0.0, min(d1, v1) - max(d0, v0)), "video_start_after_daq_start_s": v0 - d0}


def post(out: Path, cam: dict, clk: dict | None, tag: str, analyze: bool = True) -> int:
    final = cam.get("final") or {}
    if final.get("state") != "done" or not final.get("rdi_file"):
        print("no finished RDI recording; hand-over skipped")
        return 4
    name = Path(final["rdi_file"].replace("\\", "/")).stem
    npzs = [p for p in glob.glob(str(out / "*Hz.npz")) if "search" not in p]
    if not npzs:
        print("no dwell recording in", out)
        return 5
    summ = accel_summary(npzs[0], name)
    ov = overlap(summ, final, clk)
    summ["video_overlap"] = ov
    (out / "accel_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"recording {name}: drive {summ['drive_hz_measured']:.3f} Hz, S8_Y {summ['channels'][23]['amp_g']:.3f} g; "
          f"video {ov['video_s']:.1f} s, {ov['overlap_s']:.1f} s inside the DAQ file "
          f"(clock offset {ov['clock_offset_used_s']:+.2f} s)", flush=True)
    if ov["overlap_s"] < ov["video_s"] - 0.5:
        print("WARNING: part of the video lies outside the DAQ file")

    dst = os.path.join(SHARE, "daq", name)
    os.makedirs(dst, exist_ok=True)
    files = [npzs[0], str(out / "accel_summary.json")] + glob.glob(str(out / "*Hz.profile.json")) + \
        glob.glob(str(out / "*Hz.timeline.csv")) + [str(out / f) for f in ("resonance.json", "rdi_camera.json", "run_index.csv")]
    for f in files:
        if os.path.exists(f) and "search" not in os.path.basename(f):
            copy_atomic(f, dst)
    print("DAQ files ->", dst, flush=True)
    if not analyze:
        return 0

    t0 = time.time()
    st = wait(send({"command": "analyze", "name": name}, f"ana_{tag}"), ("done", "error"), 240, poll=1.0)
    if not st or st.get("state") != "done":
        print("analyze:", (st or {}).get("state"), (st or {}).get("error"))
        return 6
    src = os.path.join(SHARE, "analysis", name)
    got = out / "rdi_analysis"
    got.mkdir(exist_ok=True)
    for f in ("report.md", "compare_accel.csv", "summary.png", "result.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), got / f)
    print(f"analyze: done in {time.time() - t0:.0f} s -> {got}")
    cmp_csv = got / "compare_accel.csv"
    if cmp_csv.exists():
        rows = [r.split(",") for r in cmp_csv.read_text(encoding="utf-8").strip().splitlines()]
        h = rows[0]
        k = {n: h.index(n) for n in ("roi", "accel_disp_mm", "video_px", "px_per_mm", "ratio_video_over_accel")}
        print(" roi  accel_mm  video_px  px/mm  video/accel")
        for r in rows[1:]:
            print(f" {r[k['roi']]:4s} {float(r[k['accel_disp_mm']]):8.4f} {float(r[k['video_px']]):9.4f} "
                  f"{float(r[k['px_per_mm']]):6.2f} {float(r[k['ratio_video_over_accel']]):8.2f}")
    return 0


# ---------------------------------------------------------------- main
def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--template")
    ap.add_argument("--step")
    ap.add_argument("--video", type=float, default=10.0)
    ap.add_argument("--record", type=float, default=28.0)
    ap.add_argument("--settle", type=float, default=8.0)
    ap.add_argument("--limit", type=float, default=20.0)
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--no-analyze", action="store_true")
    ap.add_argument("--cl3000", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                    help="KEYENCE CL-3000 displacement sensor: auto = record it if it answers (default), on = required, off")
    ap.add_argument("--post-only", help="existing output folder: copy DAQ files and analyze, no drive")
    a = ap.parse_args()
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    age = heartbeat_age()
    print(f"RDI agent heartbeat: {'missing' if age is None else f'{age:.1f} s old (clocks may differ)'}", flush=True)
    clk = clock_offset(tag)
    if clk.get("ok"):
        print(f"clock: RDI - this PC = {clk['offset_s']:+.3f} s (+/- {clk['half_width_s']:.3f})", flush=True)
    else:
        print("clock: no usable ping; is rdi_agent.py running on the RDI laptop?")
        return 2

    if a.post_only:
        out = Path(a.post_only)
        cam = json.loads((out / "rdi_camera.json").read_text(encoding="utf-8"))
        return post(out, cam, None, tag, analyze=not a.no_analyze)   # today's offset says nothing about that day

    if not a.template or not a.step:
        ap.error("--template and --step are required")
    if a.record > MAX_RECORD_S:
        ap.error(f"--record must be <= {MAX_RECORD_S:g} (48 ch at 12.8 kS/s is about 5 MB of memory per second)")
    if a.video + 3 > a.record:
        ap.error("--video must be at least 3 s shorter than --record")

    st = clk["last"]
    acq, ag = st.get("acquisition", {}), st.get("agent", {})
    print("RDI: app running", ag.get("acquisition_running"), "| locked", ag.get("screen_locked"), "| state", acq.get("state"),
          "| fps", acq.get("framerate_fps"), "| dialogs", acq.get("dialogs"), flush=True)
    if not ag.get("acquisition_running") or ag.get("screen_locked") or acq.get("state") != "Ready" or acq.get("dialogs"):
        print("RDI side is not ready; no drive started.")
        return 2

    out = ROOT / "outputs" / f"shaker_rdi_{tag}"
    cmd = [sys.executable, "-u", str(ROOT / "tools" / "resonance_check.py"), "--template", a.template, "--step", a.step,
           "--settle", str(a.settle), "--record", str(a.record), "--limit", str(a.limit), "--out", str(out)]
    if a.no_search:
        cmd.append("--no-search")
    cmd += ["--cl3000", a.cl3000]
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    cam: dict = {"clock": {k: clk[k] for k in ("offset_s", "half_width_s")}}

    def camera():
        cam["t_request"] = time.time()
        sp = send({"command": "record", "name": f"shaker_{tag}", "duration_sec": a.video, "save": True}, f"rec_{tag}")
        cam["status_path"] = sp
        s1 = wait(sp, ("recording", "saving", "done", "error"), 60, poll=0.05)
        late = ((s1 or {}).get("t_click", {}).get("epoch", 0) - clk["offset_s"]) - cam["t_request"] if s1 and "t_click" in s1 else None
        print(f"   [RDI] {(s1 or {}).get('state')}; record click {late if late is None else round(late, 2)} s after the request", flush=True)
        if late is not None and late > a.record - a.video:
            print("   [RDI] WARNING: the video started too late to fit in the DAQ window", flush=True)
        cam["final"] = wait(sp, ("done", "error"), a.video + 60)
        f = cam["final"] or {}
        print(f"   [RDI] final {f.get('state')} images {f.get('total_images')} file {f.get('rdi_file')} error {f.get('error')}", flush=True)

    th = None
    for line in p.stdout:
        print(line.rstrip(), flush=True)
        if th is None and "start the camera now" in line:
            th = threading.Thread(target=camera, daemon=True)
            th.start()
    rc = p.wait()
    if th is not None:
        th.join(a.video + 130)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rdi_camera.json").write_text(json.dumps(cam, ensure_ascii=False, indent=1), encoding="utf-8")
    print("shaker rc", rc, "| camera", (cam.get("final") or {}).get("state"), flush=True)
    if rc:
        return rc
    rp = post(out, cam, clk, tag, analyze=not a.no_analyze)
    print("output:", out)
    return rp


if __name__ == "__main__":
    raise SystemExit(main())
