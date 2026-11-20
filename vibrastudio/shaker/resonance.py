"""Resonance test on the shaker, driven from the modes found by an impact test.

For every chosen mode: write a sine-dwell project for the ECON controller, have VCS open and
start it, check with our own accelerometers that the table really moves at the wanted
frequency and level, save a recording of all channels, stop, next mode.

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
    tune: bool = True            # move once to the resonance estimated from the phase, if it is off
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
        self._stop = threading.Event()
        self.results: list[dict] = []
        self.state = "idle"

    def request_stop(self) -> None:
        self._stop.set()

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
            if self._stop.is_set():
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

    def _dwell(self, step: Step, freq: float, out: Path, tag: str) -> dict:
        p = self.plan
        seconds = int(p.settle_s + p.record_s + 30)
        proj = out / f"{tag}.ucn"
        made = ucn.make_dwell(p.template, proj, freq, step.level_g, seconds)
        self.log(f"{step.label}: project {proj.name} ({made.describe()})")
        self._healthy("before opening the project")
        self.vcs.open_project(proj)
        for _ in range(8):                                   # give VCS time to read it, and watch it do so
            time.sleep(0.5)
            self._healthy("opening the project")
        s = self.vcs.status()
        if s.connected and s.run not in (IDLE, ENDED, ABORTED):
            raise VcsError(f"VCS is busy: {s.line()}")
        self.vcs.start()
        self.state = "starting"
        t0, last = time.time(), ""
        while True:
            if self._stop.is_set():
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
            if not s.connected and time.time() - t0 > 20:
                raise VcsError("VCS did not react to the start command")
            self._healthy("starting")
            over = self._over_limit()
            if over:
                raise VcsError(over)
            time.sleep(0.4)
        if s.demand > 0 and abs(s.demand - step.level_g) > 0.15 * step.level_g:
            raise VcsError(f"VCS runs {s.demand:.4g} g, asked for {step.level_g:.4g} g: the project was not read as written")
        self.state = "settling"
        self._wait(p.settle_s, "settling")

        res: dict = dict(label=step.label, tag=tag, freq_set=freq, level_set_g=step.level_g, project=str(proj),
                         vcs_demand_g=None, vcs_control_g=None, verified=False)
        data, fs = self._latest(min(4.0, p.settle_s))
        if data is not None and 0 <= p.base < data.shape[0]:
            f_meas = peak_frequency(data[p.base], fs, freq)
            amp = tone(data, fs, f_meas if np.isfinite(f_meas) else freq)
            base_g = float(abs(amp[p.base]))
            res.update(freq_measured=f_meas, base_measured_g=base_g)
            self.log(f"   table: {f_meas:.2f} Hz, {base_g:.4g} g (asked {freq:.2f} Hz, {step.level_g:.4g} g)")
            if not abs(f_meas - freq) < max(0.3, 0.003 * freq):
                raise VcsError(f"the table moves at {f_meas:.2f} Hz, not {freq:.2f} Hz: the project was not read as written")
            if base_g > 2.0 * step.level_g + 0.01:
                raise VcsError(f"the table moves with {base_g:.3g} g, more than twice the {step.level_g:.3g} g asked")
            res["verified"] = True
            if p.responses:
                k = max(p.responses, key=lambda i: abs(amp[i]))
                fn, ph = resonance_estimate(freq, step.zeta, complex(amp[p.base]), complex(amp[k]))
                res.update(strongest=self.labels[k], response_g=float(abs(amp[k])),
                           transmissibility=float(abs(amp[k]) / max(base_g, 1e-12)), phase_deg=ph, fn_estimate=fn)
                self.log(f"   response: {self.labels[k]} {abs(amp[k]):.3g} g (x{res['transmissibility']:.1f}), "
                         f"phase {ph:.0f} deg" + (f", resonance estimated at {fn:.2f} Hz" if np.isfinite(fn) else ""))
        else:
            self.log("   no live sensor data: frequency and level are not verified, nothing is recorded")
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
            for n, step in enumerate(p.steps, start=1):
                if self._stop.is_set():
                    raise VcsError("stopped by the user")
                tag = f"{n:02d}_{step.label}_{step.freq:.1f}Hz_{step.level_g:g}g".replace(" ", "")
                res = self._dwell(step, step.freq, out, tag)
                fn = res.get("fn_estimate", float("nan"))
                half_band = max(step.zeta * step.freq, 0.05)
                if (p.tune and np.isfinite(fn) and 0.25 * half_band < abs(fn - step.freq) < 5 * half_band
                        and abs(fn - step.freq) < 0.05 * step.freq):
                    self.log(f"   off resonance by {fn - step.freq:+.2f} Hz: moving to {fn:.2f} Hz")
                    self._stop_vcs()
                    res["retuned_from"] = step.freq
                    first = res
                    res = self._dwell(step, round(fn, 2), out, tag + "_tuned")
                    res["first_pass"] = {k: first.get(k) for k in ("freq_set", "phase_deg", "transmissibility", "fn_estimate")}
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
