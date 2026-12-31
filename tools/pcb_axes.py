r"""Amplitude of all three channels of every sensor in one shot of pcb_shot.py, at the drive frequency.

  .venv312\Scripts\python.exe tools\pcb_axes.py D:\PCB_test\20261231\B0\B0_f10.npz

Shows which channel is the largest per sensor and whether it is the up-down channel of the channel map
stored in the file, and compares the up-down amplitudes of positions 1, 3 and 4.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vibrastudio.shaker.resonance import tone  # noqa: E402


def main() -> int:
    z = np.load(sys.argv[1], allow_pickle=False)
    x = np.nan_to_num(z["data"].astype(float))
    fs = float(z["fs"])
    cmap = json.loads(str(z["channel_map"]))
    labels = [str(c) for c in z["channels"]]
    n = x.shape[1]
    w = np.hanning(n)
    fr = np.fft.rfftfreq(n, 1 / fs)
    band = (fr >= 3) & (fr <= 100)
    spec = np.abs(np.fft.rfft((x - x.mean(axis=1, keepdims=True)) * w, axis=1))
    k = np.argmax((spec ** 2).sum(axis=0) * band)
    f = float(fr[k])
    # refine on the strongest channel
    strongest = int(np.argmax(spec[:, k]))
    fine = np.linspace(f - 2 * fs / n, f + 2 * fs / n, 81)
    f = float(fine[np.argmax([abs(tone(x[strongest:strongest + 1], fs, ff)[0]) for ff in fine])])
    amp = np.abs(tone(x, fs, f))
    amp2 = np.abs(tone(x, fs, 2 * f))
    print(f"{Path(sys.argv[1]).name}: {n / fs:.1f} s, drive frequency {f:.3f} Hz (all 24 channels, 0-pk, nominal 100 mV/g)")
    print(f"{'pos':>4} {'inputs':<22} {'ai0 (X)':>9} {'ai1 (Y)':>9} {'ai2 (Z)':>9}   largest  map up-down  same?  2nd harm. of largest")
    updown: dict[int, float] = {}
    for pos in sorted({int(m["position"]) for m in cmap if m["position"]}):
        idx = [i for i, m in enumerate(cmap) if m["position"] == str(pos)]
        a = [amp[i] for i in idx]
        big = int(np.argmax(a))
        mp = [j for j, i in enumerate(idx) if cmap[i]["vertical"] == "yes"]
        mp_txt = "XYZ"[mp[0]] if mp else "-"
        same = "yes" if mp and mp[0] == big else "NO"
        second = sorted(a)[-2] / max(a[big], 1e-12)
        updown[pos] = a[big]
        print(f"{pos:>4} {cmap[idx[0]]['physical'].rsplit('/', 1)[0]:<22} {a[0]:9.4f} {a[1]:9.4f} {a[2]:9.4f}   {'XYZ'[big]:^7}  {mp_txt:^11}  {same:^5}  "
              f"{100 * amp2[idx[big]] / max(a[big], 1e-12):5.1f} %   (next channel {100 * second:.0f} % of largest)")
    if all(p in updown for p in (1, 3, 4)):
        v = [updown[p] for p in (1, 3, 4)]
        print(f"up-down amplitude (largest channel): P01 {v[0]:.4f}  P03 {v[1]:.4f}  P04 {v[2]:.4f} g; "
              f"P03/P01 {v[1] / v[0]:.3f}, P04/P01 {v[2] / v[0]:.3f}, P04/P03 {v[2] / v[1]:.3f}; spread (max-min)/mean {100 * (max(v) - min(v)) / np.mean(v):.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
