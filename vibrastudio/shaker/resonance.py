"""Resonance test on the shaker, driven from the modes found by an impact test.

For every chosen mode: sweep slowly through a narrow band around the impact frequency and find
where the response is largest (the resonance moves with amplitude: on 2026-11-20 the fourth
bending mode sat 3 Hz above its impact-test value), then dwell there, check with our own
accelerometers that the beam really moves at that frequency, record all channels, stop.
The projects for the ECON controller are written from one saved in VCS; VCS runs them.

The table level is taken from VCS's own control read-out. Our lowest sensor sits on the beam,
not on the table, and reads anything from half to four times the table level near a resonance.

The check and the recording use VibraStudio's running acquisition. Without it the shaker is
still driven, but nothing is verified or saved, and the run says so.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from . import ucn
from .vcs import ABORTED, ENDED, IDLE, RUNNING, Vcs, VcsError, vcs_window_state


@dataclass
class Step:
    label: str
    freq: float                  # Hz
    level_g: float               # base acceleration, g peak
    zeta: float = 0.0            # damping ratio from the impact test (for the resonance estimate)


@dataclass
class Plan:
    template: str
    out_dir: str
    steps: list[Step]
    settle_s: float = 10.0       # wait at full level before recording
    record_s: float = 30.0
    search: bool = True          # find the resonance with a narrow sweep before the dwell
    search_width: float = 0.03   # sweep from f (1 - width) to f (1 + width)
    limit_g: float = 30.0        # stop if any accelerometer exceeds this
    base: int = -1               # channel index of the base (table) accelerometer, -1 = none
    responses: list[int] = field(default_factory=list)
    start_timeout_s: float = 240.0


def tone(data: np.ndarray, fs: float, f: float) -> np.ndarray:
    """Complex amplitude (peak) of every row at frequency f, Hann-weighted."""
    n = data.shape[1]
    w = np.hanning(n)
    t = np.arange(n) / fs
    return (data - data.mean(axis=1, keepdims=True)) @ (w * np.exp(-2j * np.pi * f * t)) * 2.0 / w.sum()


def peak_frequency(x: np.ndarray, fs: float, f_guess: float, span: float = 5.0) -> float:
    """Frequency of the largest line of x near f_guess (parabolic interpolation)."""
    n = x.size
    sp = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n)))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    m = np.flatnonzero((fr > f_guess - span) & (fr < f_guess + span))
    if m.size < 3:
        return float("nan")
    k = m[np.argmax(sp[m])]
    if 0 < k < sp.size - 1:
        a, b, c = np.log(sp[k - 1] + 1e-30), np.log(sp[k] + 1e-30), np.log(sp[k + 1] + 1e-30)
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return float(fr[k] + d * (fr[1] - fr[0]))
    return float(fr[k])


def sweep_peak(data: np.ndarray, fs: float, lo: float, hi: float, win_s: float = 1.0, hop_s: float = 0.1):
    """(frequency of the largest response, its amplitude, row index, half-power band) of a recorded sweep.

    data holds the response channels only. Per frame: the frequency of the summed spectrum inside
    lo..hi and every channel's amplitude there.
    """
    win, hop = int(win_s * fs), int(hop_s * fs)
    w = np.hanning(win)
    fr = np.fft.rfftfreq(win, 1.0 / fs)
    m = np.flatnonzero((fr >= lo - 1.5 / win_s) & (fr <= hi + 1.5 / win_s))
    F, A = [], []
    for s0 in range(0, data.shape[1] - win, hop):
        seg = data[:, s0:s0 + win]
        sp = np.abs(np.fft.rfft((seg - seg.mean(axis=1, keepdims=True)) * w, axis=1))[:, m]
        tot = np.sqrt((sp ** 2).sum(axis=0))
        k = int(np.argmax(tot))
        if not 0 < k < len(m) - 1:
            continue
        a, b, c = np.log(tot[k - 1] + 1e-30), np.log(tot[k] + 1e-30), np.log(tot[k + 1] + 1e-30)
        den = a - 2 * b + c
        f = fr[m[k]] + (0.5 * (a - c) / den if den else 0.0) * (fr[1] - fr[0])
        if lo <= f <= hi:
            F.append(f)
            A.append(np.abs(tone(seg, fs, f)))
    if len(F) < 5:
        return float("nan"), 0.0, -1, (float("nan"), float("nan"))
    F, A = np.array(F), np.array(A)
    j = int(np.argmax(A.max(axis=1)))
    k = int(np.argmax(A[j]))
    half = np.flatnonzero(A[:, k] >= A[j, k] / np.sqrt(2.0))
    lo_i = hi_i = j
    while lo_i - 1 in half:
        lo_i -= 1
    while hi_i + 1 in half:
        hi_i += 1
    return float(F[j]), float(A[j, k]), k, (float(F[lo_i]), float(F[hi_i]))


def resonance_estimate(f: float, zeta: float, base: complex, resp: complex) -> tuple[float, float]:
    """(estimated natural frequency, phase of the relative motion in degrees) from one dwell.

    With base acceleration a_b the acceleration relative to the base is
    c w^2 a_b / (wn^2 - w^2 + 2j zeta wn w), c real. At resonance its phase is -90 or +90 degrees.
    """
    r = resp / base - 1.0
    if r.imag > 0:
        r = -r
    phase = float(np.degrees(np.angle(r)))
    if zeta <= 0 or abs(r.imag) < 1e-12:
        return float("nan"), phase
    return float(f * (1.0 - zeta * r.real / r.imag)), phase


class ResonanceRun(threading.Thread):
    """Runs a Plan. ``log(text)`` and ``done(ok, results)`` are called from this thread."""

    def __init__(self, vcs: Vcs, plan: Plan, get_engine: Callable[[], object | None], labels: list[str],
                 log: Callable[[str], None], done: Callable[[bool, list], None] | None = None) -> None:
        super().__init__(daemon=True, name="resonance-run")
        self.vcs, self.plan, self.get_engine, self.labels = vcs, plan, get_engine, list(labels)
        self._log, self._done = log, done
        self._halt = threading.Event()
        self.results: list[dict] = []
        self.state = "idle"

    def request_stop(self) -> None:
        self._halt.set()

    def log(self, text: str) -> None:
        self._log(f"{datetime.now():%H:%M:%S}  {text}")

    # -- pieces --------------------------------------------------------------
    def _latest(self, seconds: float):
        eng = self.get_engine()
        if eng is None or getattr(eng, "error", None):
            return None, 0.0
        fs = float(eng.fs)
        n = min(int(seconds * fs), int(eng.ring.capacity) - int(0.5 * fs))     # the ring holds about 30 s
        if eng.ring.total < n:
            return None, fs
        return np.asarray(eng.ring.latest(n), float), fs

    def _over_limit(self) -> str:
        data, fs = self._latest(0.5)
        if data is None:
            return ""
        x = np.arange(data.shape[1]) - 0.5 * (data.shape[1] - 1)             # remove offset and slow drift (IEPE settling)
        ac = data - data.mean(axis=1, keepdims=True)
        ac = ac - np.outer(ac @ x / (x @ x), x)
        pk = np.max(np.abs(ac), axis=1)
        k = int(np.argmax(pk))
        if pk[k] > self.plan.limit_g:
            name = self.labels[k] if k < len(self.labels) else f"ch{k}"
            return f"{name} at {pk[k]:.1f} g exceeds the limit of {self.plan.limit_g:g} g"
        return ""

    def _healthy(self, what: str) -> None:
        hung, message = vcs_window_state()
        if message:
            raise VcsError(f"VCS shows an error while {what}: {message}. Close that box in VCS.")
        if hung:
            raise VcsError(f"VCS stopped responding while {what}")

    def _wait(self, seconds: float, what: str) -> None:
        """Sleep while watching VCS, the sensors and the stop button."""
        t_end = time.time() + seconds
        while time.time() < t_end:
            if self._halt.is_set():
                raise VcsError("stopped by the user")
            s = self.vcs.status()
            if s.run in (ABORTED, ENDED, IDLE):
                raise VcsError(f"VCS left the test during {what}: {s.line()}")
            over = self._over_limit()
            if over:
                raise VcsError(over)
            time.sleep(0.25)

    def _stop_vcs(self) -> None:
        try:
            self.vcs.stop()
            t_end = time.time() + 60
            while time.time() < t_end:
                s = self.vcs.status()
                if s.run in (IDLE, ENDED, ABORTED) or not s.connected:
                    return
                time.sleep(0.5)
            self.log("VCS did not report idle within 60 s after stop")
        except VcsError as exc:
            self.log(f"stop failed: {exc}")

    def _launch(self, proj: Path, level_g: float) -> None:
        """Open a project in VCS, start it and wait until it runs at the level asked for."""
        p = self.plan
        self._healthy("before opening the project")
        self.vcs.open_project(proj)
        for _ in range(8):                                   # give VCS time to read it, and watch it do so
            time.sleep(0.5)
            self._healthy("opening the project")
        s = self.vcs.status()
        if not s.connected:
            raise VcsError("VCS does not answer. Start Vibration Control and open the Sine test first.")
        if s.run not in (IDLE, ENDED, ABORTED):
            raise VcsError(f"VCS is busy: {s.line()}")
        self.vcs.start()
        self.state = "starting"
        t0, last = time.time(), ""
        while True:
            if self._halt.is_set():
                raise VcsError("stopped by the user")
            s = self.vcs.status()
            if s.run_text != last:
                last = s.run_text
                self.log(f"   VCS: {s.line()}")
            if s.run == RUNNING:
                break
            if s.run == ABORTED:
                raise VcsError(f"VCS aborted: {s.abort_text or 'no reason given'}")
            if time.time() - t0 > p.start_timeout_s:
                raise VcsError("VCS did not reach the running state (a dialog may be waiting in VCS)")
            self._healthy("starting")
            over = self._over_limit()
            if over:
                raise VcsError(over)
            time.sleep(0.4)
        if abs(s.demand - level_g) > 0.15 * level_g:
            raise VcsError(f"VCS runs {s.demand:.4g} g, asked for {level_g:.4g} g: the project was not read as written")

    def _search(self, step: Step, out: Path, tag: str) -> dict:
        """Narrow sweep around the impact frequency; where is the response largest?"""
        p = self.plan
        lo, hi = step.freq * (1 - p.search_width), step.freq * (1 + p.search_width)
        proj = out / f"{tag}_search.ucn"
        ucn.make_sweep(p.template, proj, lo, hi, step.level_g, 1.0, 1)
        self.log(f"{step.label}: search sweep {lo:.2f}-{hi:.2f} Hz at {step.level_g:g} g")
        self._launch(proj, step.level_g)
        self.state = "searching"
        t0, limit = time.time(), 28.0                        # the ring holds about 30 s
        while time.time() - t0 < limit:
            if self._halt.is_set():
                raise VcsError("stopped by the user")
            s = self.vcs.status()
            if s.run in (ENDED, IDLE, ABORTED):
                break
            over = self._over_limit()
            if over:
                raise VcsError(over)
            time.sleep(0.25)
        took = time.time() - t0
        data, fs = self._latest(took + 1.0)
        self._stop_vcs()
        if data is None or not p.responses:
            self.log("   no live sensor data: the search gives nothing, dwelling at the impact frequency")
            return {}
        f_pk, a_pk, k, band = sweep_peak(data[p.responses], fs, lo, hi)
        if not np.isfinite(f_pk):
            self.log("   no sweep seen by the sensors: dwelling at the impact frequency")
            return {}
        edge = min(f_pk - lo, hi - f_pk) < 0.1 * (hi - lo)
        res = dict(search_lo=lo, search_hi=hi, search_seconds=took, peak_hz=f_pk, peak_g=a_pk,
                   peak_sensor=self.labels[p.responses[k]], half_power_hz=list(band), peak_at_edge=bool(edge),
                   gain_over_table=a_pk / step.level_g)
        self.log(f"   largest response {a_pk:.3g} g on {res['peak_sensor']} at {f_pk:.2f} Hz "
                 f"(impact test {step.freq:.2f} Hz, {f_pk - step.freq:+.2f}); half-power {band[0]:.2f}-{band[1]:.2f} Hz"
                 + ("; AT THE EDGE of the sweep: widen the search" if edge else ""))
        return res

    def _dwell(self, step: Step, freq: float, out: Path, tag: str) -> dict:
        p = self.plan
        seconds = int(p.settle_s + p.record_s + 30)
        proj = out / f"{tag}.ucn"
        made = ucn.make_dwell(p.template, proj, freq, step.level_g, seconds)
        self.log(f"{step.label}: dwell project {proj.name} ({made.describe()})")
        self._launch(proj, step.level_g)
        self.state = "settling"
        self._wait(p.settle_s, "settling")
        s = self.vcs.status()
        res: dict = dict(label=step.label, tag=tag, freq_set=freq, level_set_g=step.level_g, project=str(proj),
                         vcs_demand_g=s.demand, vcs_control_g=s.control, verified=False)
        if abs(s.control - s.demand) > 0.25 * s.demand:
            raise VcsError(f"VCS holds {s.control:.4g} g against a demand of {s.demand:.4g} g")
        data, fs = self._latest(min(4.0, p.settle_s))
        rows = p.responses or ([p.base] if p.base >= 0 else [])
        if data is not None and rows:
            amp0 = np.abs(tone(data, fs, freq))
            k = max(rows, key=lambda i: amp0[i])
            f_meas = peak_frequency(data[k], fs, freq)
            amp = np.abs(tone(data, fs, f_meas if np.isfinite(f_meas) else freq))
            res.update(freq_measured=f_meas, strongest=self.labels[k], response_g=float(amp[k]),
                       gain_over_table=float(amp[k] / max(s.control, 1e-9)))
            self.log(f"   sensors: {f_meas:.2f} Hz (asked {freq:.2f}); {self.labels[k]} {amp[k]:.3g} g = x{res['gain_over_table']:.1f} "
                     f"of the table ({s.control:.4g} g by VCS)")
            if not abs(f_meas - freq) < max(0.3, 0.003 * freq):
                raise VcsError(f"the beam moves at {f_meas:.2f} Hz, not {freq:.2f} Hz: the project was not read as written")
            res["verified"] = True
        else:
            self.log("   no live sensor data: the frequency is not verified, nothing is recorded")
        return res

    def _record(self, res: dict, out: Path) -> None:
        p = self.plan
        self.state = "recording"
        self.log(f"   recording {p.record_s:g} s  <-- start the camera now")
        self._wait(p.record_s, "recording")
        s = self.vcs.status()
        res.update(vcs_demand_g=s.demand, vcs_control_g=s.control, vcs_drive_v=s.drive)
        data, fs = self._latest(p.record_s)
        if data is None:
            return
        path = out / f"{res['tag']}.npz"
        np.savez_compressed(path, data=data.astype(np.float32), fs=fs, channels=np.array(self.labels[: data.shape[0]]))
        amp = tone(data, fs, res.get("freq_measured") or res["freq_set"])
        res.update(recording=str(path), duration_s=data.shape[1] / fs,
                   amplitude_g={self.labels[i]: float(abs(a)) for i, a in enumerate(amp) if i < len(self.labels)})
        self.log(f"   saved {path.name} ({data.shape[1] / fs:.1f} s, {data.shape[0]} ch); VCS control {s.control:.4g} g")

    # -- the run ---------------------------------------------------------------
    def run(self) -> None:
        p = self.plan
        out = Path(p.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ok = True
        try:
            tpl = ucn.read(p.template)
            self.log(f"template: {Path(p.template).name} ({tpl.describe()})")
            can_search = p.search and tpl.entries[0].kind == ucn.SWEEP
            if p.search and not can_search:
                self.log("the template is a dwell project: no search sweep, dwelling at the frequencies given")
            for n, step in enumerate(p.steps, start=1):
                if self._halt.is_set():
                    raise VcsError("stopped by the user")
                tag = f"{n:02d}_{step.label}_{step.level_g:g}g".replace(" ", "")
                found = self._search(step, out, tag) if can_search else {}
                freq = round(found["peak_hz"], 2) if found and not found["peak_at_edge"] else step.freq
                time.sleep(1.0)
                res = self._dwell(step, freq, out, f"{tag}_{freq:.2f}Hz")
                res.update(impact_hz=step.freq, search=found)
                self._record(res, out)
                self._stop_vcs()
                self.results.append(res)
                self.state = "between"
                time.sleep(2.0)
            self.log("all modes done")
        except (VcsError, ucn.UcnError, OSError) as exc:
            ok = False
            self.log(f"STOPPED: {exc}")
            self._stop_vcs()
        finally:
            self.state = "idle"
            try:
                (out / "resonance.json").write_text(json.dumps(
                    dict(finished=datetime.now().isoformat(timespec="seconds"), ok=ok, plan=asdict(p),
                         channels=self.labels, results=self.results), indent=1), encoding="utf-8")
            except OSError:
                pass
            if self._done is not None:
                self._done(ok, self.results)
