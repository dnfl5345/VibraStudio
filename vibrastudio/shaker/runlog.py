"""What the shaker was told to do, when, and what the sensors saw: the files that tie a run together.

For every project the controller runs (a search sweep, a dwell) the run folder gets

    NN_label.ucn             the project VCS ran
    NN_label.profile.json    the same in plain numbers: breakpoints (Hz, g), limits, schedule entry
    NN_label.timeline.csv    every ~0.3 s: clock time, VCS state / demand / control / drive, the acquisition's
                             sample counter, the frequency the sensors move at, every channel's amplitude there
    NN_label.npz             the recorded samples, with the sample counter and clock time of the first one
    NN_label.spectrum.csv    amplitude spectrum of the recording (dwell) or response against frequency (sweep)
    NN_label.png             profile, timeline and spectrum on one sheet

and the folder one ``run_index.csv`` with a row per project. The sample counter is the link: a timeline row
and a recorded sample with the same counter were taken at the same instant.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ucn

VERSION = 1


def profile_record(path: str | Path) -> dict:
    """The profile and schedule of a VCS sine project as plain numbers."""
    p = Path(path)
    b = p.read_bytes()
    proj = ucn.read(p)
    L = ucn._layout(b)
    w = L["words"]
    pts = []
    for i in range(L["n_points"]):
        o = L["points"] + 48 * i
        pts.append(dict(hz=round(ucn._f(b, o), 4), g_peak=round(ucn._f(b, o + 12) / ucn.G, 6),
                        slope_db_oct=round(ucn._f(b, o + 28), 3),
                        limits_db=[round(ucn._f(b, o + 32 + 4 * k), 2) for k in range(4)]))
    e = proj.entries[0]
    sched = dict(kind="sweep" if e.kind == ucn.SWEEP else "dwell", low_hz=round(e.low, 4), high_hz=round(e.high, 4),
                 freq_hz=round(e.freq, 4), rate=round(e.rate, 5), time_s=e.time_s, cycles=e.cycles,
                 level_ratio=round(e.level, 4), sweeps=e.sweeps)
    return dict(log_version=VERSION, file=p.name, bytes=len(b), sha1=hashlib.sha1(b).hexdigest(), lines=proj.lines,
                peak_acceleration_g=round(ucn._f(b, w + 40) / ucn.G, 6), peak_velocity_m_s=float(ucn._f(b, w + 44)),
                peak_displacement_m=float(ucn._f(b, w + 48)), breakpoints=pts, schedule=sched,
                note="g values are peak. Sweep rate is in the unit set in the VCS project (octaves per minute in the template).")


def demand_at(profile: dict, f: np.ndarray) -> np.ndarray:
    """Demand level (g peak) of the profile at frequencies f; nan outside the breakpoints."""
    bp = profile["breakpoints"]
    x, y = np.log([q["hz"] for q in bp]), np.log([q["g_peak"] for q in bp])
    f = np.asarray(f, float)
    out = np.exp(np.interp(np.log(np.maximum(f, 1e-9)), x, y))
    out[(f < bp[0]["hz"]) | (f > bp[-1]["hz"])] = np.nan
    return out


def dominant(data: np.ndarray, fs: float, f_min: float = 2.0) -> tuple[float, int, np.ndarray]:
    """(frequency of the largest line, channel that carries it, amplitude of every channel at that frequency)."""
    n = data.shape[1]
    w = np.hanning(n)
    ac = data - data.mean(axis=1, keepdims=True)
    sp = np.abs(np.fft.rfft(ac * w, axis=1)) * 2.0 / w.sum()
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    lo = int(np.searchsorted(fr, f_min))
    if sp.shape[1] <= lo + 2:
        return float("nan"), -1, np.zeros(data.shape[0])
    ch, k = np.unravel_index(int(np.argmax(sp[:, lo:])), sp[:, lo:].shape)
    k += lo
    f = float(fr[k])
    if 0 < k < sp.shape[1] - 1:
        a, b, c = (np.log(sp[ch, j] + 1e-30) for j in (k - 1, k, k + 1))
        den = a - 2 * b + c
        if den:
            f += float(0.5 * (a - c) / den * (fr[1] - fr[0]))
    t = np.arange(n) / fs
    amp = np.abs(ac @ (w * np.exp(-2j * np.pi * f * t))) * 2.0 / w.sum()
    return f, int(ch), amp


def spectrum(data: np.ndarray, fs: float, seg_s: float = 4.0, f_max: float = 2000.0) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude spectrum (g peak) of every channel: Hann segments of seg_s, half overlapping, amplitudes averaged."""
    n = int(min(seg_s * fs, data.shape[1]))
    w = np.hanning(n)
    hop = max(1, n // 2)
    acc, count = 0.0, 0
    for s0 in range(0, data.shape[1] - n + 1, hop):
        seg = data[:, s0:s0 + n]
        acc = acc + np.abs(np.fft.rfft((seg - seg.mean(axis=1, keepdims=True)) * w, axis=1)) * 2.0 / w.sum()
        count += 1
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    keep = fr <= f_max
    return fr[keep], (acc / max(count, 1))[:, keep]


def sweep_response(data: np.ndarray, fs: float, lo: float, hi: float, win_s: float = 1.0, hop_s: float = 0.1):
    """(time of each frame from the first sample, drive frequency, amplitude of every channel) along a recorded sweep."""
    win, hop = int(win_s * fs), int(hop_s * fs)
    T, F, A = [], [], []
    for s0 in range(0, data.shape[1] - win, hop):
        f, _ch, amp = dominant(data[:, s0:s0 + win], fs, f_min=max(2.0, lo - 2.0 / win_s))
        if lo - 1.0 / win_s <= f <= hi + 1.0 / win_s:
            T.append((s0 + win / 2) / fs); F.append(f); A.append(amp)
    T, F, A = np.array(T), np.array(F), np.array(A).reshape(len(F), data.shape[0])
    if len(F) > 6:                                       # only the sweep itself: not the ramp up before it, not the ring-down after it
        third = max(3, len(F) // 3)
        down = np.flatnonzero(np.diff(F[:third]) < -0.003)          # while the level ramps up the frequency read wanders
        i0 = int(down[-1] + 1) if len(down) else 0
        i1 = int(np.argmax(F))
        if i1 > i0 + 3:
            T, F, A = T[i0:i1 + 1], F[i0:i1 + 1], A[i0:i1 + 1]
    return T, F, A


class Timeline:
    """Rows of one project's run. ``add`` is cheap; ``save`` writes the csv."""

    HEAD = ["time", "epoch_s", "elapsed_s", "phase", "vcs_run", "vcs_state", "vcs_demand_g", "vcs_control_g", "vcs_drive_v",
            "vcs_drive_peak_v", "vcs_level", "vcs_test_time_s", "vcs_total_time_s", "vcs_abort", "daq_sample", "daq_freq_hz",
            "daq_strongest"]

    def __init__(self, labels: list[str]) -> None:
        self.labels = list(labels)
        self.rows: list[list] = []
        self.amp: list[np.ndarray] = []
        self.t0 = time.time()

    def add(self, phase: str, status, t: float, sample: int, f: float, strongest: str, amp) -> None:
        s = status
        raw = getattr(s, "raw", {}) or {}
        self.rows.append([datetime.fromtimestamp(t).isoformat(timespec="milliseconds"), round(t, 3), round(t - self.t0, 3), phase,
                          s.run, s.run_text, s.demand, s.control, s.drive, raw.get("DrivePeak"), s.level, s.test_time,
                          s.total_time, s.abort, sample, f, strongest])
        row = np.full(len(self.labels), np.nan)
        if amp is not None:
            k = min(len(amp), len(row))
            row[:k] = np.asarray(amp, float)[:k]
        self.amp.append(row)

    @classmethod
    def load(cls, path: Path) -> "Timeline":
        """A saved timeline back as an object (for drawing the figure again)."""
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rd = csv.reader(fh)
            head = next(rd)
            n = len(cls.HEAD)
            tl = cls([h[:-2] for h in head[n:]])

            def num(v):
                try:
                    return float(v)
                except ValueError:
                    return float("nan")
            for r in rd:
                tl.rows.append([r[0], num(r[1]), num(r[2]), r[3], r[4], r[5]] + [num(v) for v in r[6:16]] + [r[16]])
                tl.amp.append(np.array([num(v) for v in r[n:n + len(tl.labels)]]))
        return tl

    def save(self, path: Path) -> None:
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.writer(fh)
            wr.writerow(self.HEAD + [f"{name}_g" for name in self.labels])
            for r, a in zip(self.rows, self.amp):
                wr.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.3f}", r[3], r[4], r[5]] + [_n(v) for v in r[6:11]] + r[11:15]
                            + [_n(r[15], 3), r[16]] + [_n(v) for v in a])

    def column(self, name: str) -> np.ndarray:
        k = self.HEAD.index(name)
        out = []
        for r in self.rows:
            try:
                out.append(float(r[k]))
            except (TypeError, ValueError):
                out.append(np.nan)
        return np.array(out)

    def amplitudes(self) -> np.ndarray:
        return np.array(self.amp) if self.amp else np.zeros((0, len(self.labels)))


def _n(v, digits: int = 6) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(v) else f"{v:.{digits}g}" if digits != 3 else f"{v:.3f}"


def save_recording(path: Path, data: np.ndarray, fs: float, labels: list[str], sample_start: int, t_end: float, profile: dict) -> dict:
    """Recorded samples with what is needed to place them: sample counter, clock time, and the profile that was running."""
    n = data.shape[1]
    t_start = t_end - n / fs
    np.savez_compressed(path, data=data.astype(np.float32), fs=fs, channels=np.array(labels[: data.shape[0]]),
                        sample_start=np.int64(sample_start), sample_end=np.int64(sample_start + n),
                        t_start_epoch=np.float64(t_start), t_start=np.array(datetime.fromtimestamp(t_start).isoformat(timespec="milliseconds")),
                        profile=np.array(json.dumps(profile)))
    return dict(recording=path.name, sample_start=int(sample_start), sample_end=int(sample_start + n), duration_s=n / fs,
                t_start=datetime.fromtimestamp(t_start).isoformat(timespec="milliseconds"))


def save_spectrum(path: Path, f: np.ndarray, amp: np.ndarray, labels: list[str], profile: dict, first: str = "freq_hz",
                  extra: dict | None = None) -> None:
    """csv: frequency, the profile's demand there, then every channel (g peak). ``extra``: more leading columns."""
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        ex = extra or {}
        wr.writerow(list(ex) + [first, "demand_g"] + [f"{n}_g" for n in labels[: amp.shape[0]]])
        dem = demand_at(profile, f)
        for i in range(len(f)):
            wr.writerow([_n(v[i]) for v in ex.values()] + [f"{f[i]:.4f}", _n(dem[i])] + [_n(a) for a in amp[:, i]])


def overview(path: Path, title: str, profile: dict, tl: Timeline, f: np.ndarray, amp: np.ndarray, labels: list[str],
             rec: dict | None, x_label: str) -> bool:
    """One sheet: what was asked (profile), what happened in time (VCS and sensors), and the spectrum or sweep response."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except Exception:                                    # no plotting in this build: the data files are enough
        return False
    import matplotlib as mpl
    from matplotlib.ticker import FuncFormatter
    mpl.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    plain = FuncFormatter(lambda v, _pos: f"{v:g}")          # 0.001 instead of a power of ten (its minus sign has no glyph)
    ink, grid = "#0b0b0b", "#e3e7eb"
    c_dem, c_ctl, c_sen = "#eb6834", "#2a78d6", "#1baf7a"
    fig = Figure(figsize=(13, 9), dpi=100, facecolor="white"); FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.6], left=0.07, right=0.98, top=0.9, bottom=0.07, hspace=0.42)
    s = profile["schedule"]
    what = (f"sweep {s['low_hz']:g}-{s['high_hz']:g} Hz at rate {s['rate']:g}, {s['sweeps']} sweep(s)" if s["kind"] == "sweep"
            else f"dwell at {s['freq_hz']:g} Hz for {s['time_s']} s")
    lvl = profile["breakpoints"][0]["g_peak"]
    fig.suptitle(title, x=0.07, ha="left", fontsize=14, weight="bold", color=ink)
    fig.text(0.07, 0.925, f"profile: {what}, level {lvl:.4g} g peak  |  project {profile['file']}", fontsize=10, color="#52514e")
    t = tl.column("elapsed_s")
    # 1 level against time
    a = fig.add_subplot(gs[0])
    dem, ctl = tl.column("vcs_demand_g"), tl.column("vcs_control_g")
    a.plot(t, np.where(ctl > 0, ctl, np.nan), color=c_ctl, lw=2.4, label="VCS control (table)")
    a.plot(t, np.where(dem > 0, dem, np.nan), color=c_dem, lw=1.4, ls="--", label="VCS demand")
    A = tl.amplitudes()
    if A.size:
        a.plot(t, np.nanmax(A, axis=1), color=c_sen, lw=1.2, label="largest sensor")
    a.set_yscale("log"); a.yaxis.set_major_formatter(plain)
    hi_g = max(float(np.nanmax(A)) if A.size else 0.0, lvl) * 3
    a.set_ylim(max(lvl * 1e-3, 1e-6), hi_g)
    a.set_ylabel("g peak"); a.set_xlabel("time since the project was opened (s)")
    # 2 frequency against time
    b = fig.add_subplot(gs[1], sharex=a)
    b.plot(t, tl.column("daq_freq_hz"), ".", color=c_sen, ms=4, label="frequency seen by the sensors")
    if s["kind"] == "sweep":
        b.axhspan(s["low_hz"], s["high_hz"], color=c_dem, alpha=0.12, lw=0, label="sweep range of the profile")
        b.set_ylim(s["low_hz"] - 0.5 * (s["high_hz"] - s["low_hz"]), s["high_hz"] + 0.5 * (s["high_hz"] - s["low_hz"]))
    else:
        b.axhline(s["freq_hz"], color=c_dem, lw=1.5, label="dwell frequency of the profile")
        b.set_ylim(s["freq_hz"] * 0.9, s["freq_hz"] * 1.1)
    b.set_ylabel("Hz"); b.set_xlabel("time since the project was opened (s)")
    if rec:
        samp = tl.column("daq_sample")
        ok = np.isfinite(samp)
        if ok.sum() >= 2:
            t0 = np.interp(rec["sample_start"], samp[ok], t[ok]); t1 = np.interp(rec["sample_end"], samp[ok], t[ok])
            for ax in (a, b):
                ax.axvspan(t0, t1, color="#898781", alpha=0.15, lw=0)
            a.text(t0, a.get_ylim()[1], " recorded", va="top", fontsize=9, color="#52514e")
    # 3 spectrum or sweep response
    c = fig.add_subplot(gs[2])
    if amp.size:
        order = np.argsort(-np.nanmax(amp, axis=1))
        for i in order[4:]:
            c.plot(f, amp[i], color="#c3c2b7", lw=0.6)
        for i, col in zip(order[:4][::-1], ("#6250d6", "#eda100", "#1baf7a", "#2a78d6")):
            c.plot(f, amp[i], color=col, lw=1.3, label=labels[i] if i < len(labels) else f"ch{i}")
        if s["kind"] == "sweep":
            ff = np.linspace(profile["breakpoints"][0]["hz"], profile["breakpoints"][-1]["hz"], 50)
            c.plot(ff, demand_at(profile, ff), color=c_dem, lw=2.5, label="profile demand")
        else:                                             # a dwell is one frequency: a point, on a log axis from 2 Hz
            c.plot([s["freq_hz"]], [lvl], "o", color=c_dem, ms=9, mec="white", mew=1.2, label="profile demand", zorder=5)
            c.set_xscale("log"); c.set_xlim(2, max(float(f[-1]), 10.0)); c.xaxis.set_major_formatter(plain)
        c.set_yscale("log"); c.yaxis.set_major_formatter(plain)
        top = np.nanmax(amp)
        c.set_ylim(max(top * 1e-4, 1e-6), top * 3)
    c.set_xlabel(x_label); c.set_ylabel("g peak")
    for ax in (a, b, c):
        ax.grid(True, color=grid); ax.legend(fontsize=9, frameon=False, loc="best", ncol=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(path)
    return True


def write_index(out: Path, projects: list[dict]) -> None:
    cols = ["step", "kind", "label", "project", "profile", "timeline", "recording", "spectrum", "figure", "opened", "closed",
            "freq_lo_hz", "freq_hi_hz", "level_g", "seconds", "sample_start", "sample_end", "result"]
    with open(out / "run_index.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for p in projects:
            wr.writerow(p)


def redraw(folder: str | Path) -> int:
    """Spectrum file and figure of every project in a run folder again, from the files saved there."""
    out = Path(folder)
    n = 0
    with open(out / "run_index.csv", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if not r.get("recording") or not (out / r["recording"]).exists():
            continue
        prof = json.loads((out / r["profile"]).read_text(encoding="utf-8"))
        tl = Timeline.load(out / r["timeline"])
        z = np.load(out / r["recording"])
        data, fs, labels = z["data"].astype(float), float(z["fs"]), [str(v) for v in z["channels"]]
        stem = out / Path(r["project"]).stem
        if r["kind"] == "search":
            T, F, A = sweep_response(data, fs, float(r["freq_lo_hz"]), float(r["freq_hi_hz"]))
            if not len(F):
                continue
            save_spectrum(Path(str(stem) + ".spectrum.csv"), F, A.T, labels, prof, extra={"time_s": T})
            o = np.argsort(F)
            f, amp, xl = F[o], A.T[:, o], "drive frequency during the sweep (Hz)"
        else:
            f, amp = spectrum(data, fs, f_max=1000.0)
            save_spectrum(Path(str(stem) + ".spectrum.csv"), f, amp, labels, prof)
            f, amp, xl = f[1:], amp[:, 1:], "frequency (Hz), spectrum of the recording"
        rec = dict(sample_start=int(z["sample_start"]), sample_end=int(z["sample_end"]))
        title = f"{r['label']}: {'search sweep' if r['kind'] == 'search' else 'dwell'}  ({r['opened']})"
        if overview(Path(str(stem) + ".png"), title, prof, tl, f, amp, labels, rec, xl):
            n += 1
    return n


if __name__ == "__main__":
    import sys
    for d in sys.argv[1:]:
        print(d, "->", redraw(d), "figures")
