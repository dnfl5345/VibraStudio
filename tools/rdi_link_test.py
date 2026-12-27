r"""Link test: ask the RDI laptop to record while this PC acquires all cDAQ accelerometer channels.

Sends requests through the shared folder (see \\192.168.0.161\RDI_share\automation\README.md).
No shaker drive is issued here.

Run: .venv312\Scripts\python.exe tools\rdi_link_test.py [duration_sec]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import nidaqmx
import nidaqmx.system as nisys
from nidaqmx.constants import AccelSensitivityUnits, AccelUnits, AcquisitionType, ExcitationSource
from scipy.signal import butter, sosfiltfilt

SHARE = r"\\192.168.0.161\RDI_share"
FS = 12800


def send(req: dict, rid: str) -> str:
    tmp = os.path.join(SHARE, "requests", rid + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(req, f)
    os.replace(tmp, os.path.join(SHARE, "requests", rid + ".json"))
    return os.path.join(SHARE, "status", rid + ".json")


def read_status(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def wait(path: str, states, timeout: float):
    end = time.time() + timeout
    while time.time() < end:
        st = read_status(path)
        if st and st.get("state") in states:
            return st
        time.sleep(0.1)
    raise TimeoutError(f"{path}: no state in {states} within {timeout}s")


def main():
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    tag = time.strftime("%H%M%S")

    t0 = time.time()
    st = wait(send({"command": "ping"}, f"ping160_{tag}"), ("done", "error"), 30)
    print(f"ping: {st.get('state')} in {time.time() - t0:.2f}s  ->", {k: v for k, v in st.items() if k not in ('request',)})
    if st.get("state") != "done":
        return 1
    clock_off = st.get("t_finished", st.get("t_accepted", {})).get("epoch", 0) - time.time()
    print(f"clock offset (RDI - this PC, includes poll delay): {clock_off:+.2f}s")

    for d in nisys.System.local().devices:
        if "Mod" not in d.name:
            try:
                d.reserve_network_device(override_reservation=False)
            except Exception:
                pass
    mods = [d.name for d in nisys.System.local().devices if "Mod" in d.name]
    settle, tail = 8.0, 2.0
    total = settle + dur + tail + 2.0
    n = int(FS * total)
    with nidaqmx.Task() as task:
        for m in mods:
            task.ai_channels.add_ai_accel_chan(
                m + "/ai0:2", min_val=-5, max_val=5, units=AccelUnits.G, sensitivity=100.0,
                sensitivity_units=AccelSensitivityUnits.MILLIVOLTS_PER_G,
                current_excit_source=ExcitationSource.INTERNAL, current_excit_val=0.004)
        task.timing.cfg_samp_clk_timing(FS, sample_mode=AcquisitionType.FINITE, samps_per_chan=n)
        task.start()
        t_daq0 = time.time()
        time.sleep(settle)
        t_req = time.time()
        spath = send({"command": "record", "name": f"link160_{tag}", "duration_sec": dur, "save": True}, f"rec160_{tag}")
        st_rec = wait(spath, ("recording", "saving", "done", "error"), 40)
        t_seen = time.time()
        print(f"record: state '{st_rec.get('state')}' seen {t_seen - t_req:.2f}s after request")
        x = np.array(task.read(n, timeout=total + 20))
        names = task.channel_names
    st_fin = wait(spath, ("done", "error"), 60)
    print("record final:", json.dumps({k: st_fin.get(k) for k in ("state", "error", "total_images", "rdi_file", "settings")}, ensure_ascii=False))

    xf = sosfiltfilt(butter(4, 5, "hp", fs=FS, output="sos"), x, axis=1)
    a = int((t_req - t_daq0) * FS)
    seg = xf[:, a:a + int(dur * FS)]
    rms = seg.std(axis=1) * 1000
    print(f"DAQ: {len(names)} ch, {x.shape[1] / FS:.1f}s; rms during recording window: median {np.median(rms):.2f} mg, max {rms.max():.2f} mg ({names[int(rms.argmax())]})")
    out = os.path.join(os.path.dirname(__file__), "..", "data_tmp")
    os.makedirs(out, exist_ok=True)
    fn = os.path.abspath(os.path.join(out, f"link160_{tag}.npz"))
    np.savez_compressed(fn, x=x.astype(np.float32), fs=FS, names=np.array(names), t_daq0=t_daq0, t_req=t_req,
                        status=json.dumps(st_fin, ensure_ascii=False))
    print("saved", fn)
    return 0 if st_fin.get("state") == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
