r"""Record the KEYENCE CL-3000 displacement sensor for a few seconds, without the shaker or the DAQ.

  .venv312\Scripts\python.exe tools\cl3000_check.py [--seconds 5] [--out FILE.npz] [--tone HZ]

Prints the current value, the measured sample rate, gaps, and the spread of the record. CL-NavigatorN
must be closed (one USB client at a time).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vibrastudio.shaker.cl3000 import Cl3000, Cl3000Error, Recorder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--out")
    ap.add_argument("--tone", type=float, help="report the amplitude at this frequency (Hz)")
    a = ap.parse_args()
    cl = Cl3000()
    try:
        t0 = time.time()
        cl.open()
        first, count, value = cl.status()
        print(f"connected in {time.time() - t0:.1f} s; unit {cl.unit} ({cl.mm_per_count:g} mm per count); "
              f"buffer {count} points from {first}; now {value:.4f} mm")
        rec = Recorder(cl)
        rec.begin()
        t_end = time.time() + a.seconds
        worst = 0.0
        while time.time() < t_end:
            time.sleep(0.25)
            t1 = time.time()
            rec.poll()
            worst = max(worst, time.time() - t1)
        r = rec.result()
    except Cl3000Error as exc:
        print("FAILED:", exc)
        return 1
    finally:
        cl.close()
    x, fs = r["disp_mm"].astype(float), float(r["fs"])
    ok = np.isfinite(x)
    print(f"{x.size} points in {a.seconds:g} s; rate {fs:.2f} points/s by the PC clock; lost {int(r['samples_lost'])}; "
          f"slowest read {worst * 1000:.0f} ms; polls {len(r['sync_t_epoch'])}")
    if fs > 0:
        print(f"the controller's buffer holds {30000 / fs:.1f} s at this rate")
    print(f"no value (out of range): {int((~ok).sum())} points ({100.0 * (~ok).mean() if x.size else 0:.1f} %)")
    if ok.sum() > 10:
        v = x[ok]
        print(f"mean {v.mean():.4f} mm, min {v.min():.4f}, max {v.max():.4f}, std {v.std() * 1000:.3f} um; "
              f"largest step between points {np.abs(np.diff(v)).max() * 1000:.3f} um")
        if a.tone and fs > 0:
            n = v.size
            w = np.hanning(n)
            amp = abs((v - v.mean()) @ (w * np.exp(-2j * np.pi * a.tone * np.arange(n) / fs))) * 2.0 / w.sum()
            print(f"amplitude at {a.tone:g} Hz: {amp * 1000:.3f} um peak")
    if a.out:
        np.savez_compressed(a.out, **r)
        print("saved", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
