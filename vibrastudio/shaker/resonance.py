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

Every project the controller runs is also written down (runlog.py): its profile in plain numbers,
a timeline of the controller's read-out and of what the sensors did, the recording with the
acquisition's sample counter, a spectrum, and one figure. A row of run_index.csv names them all,
so a spectrum can later be matched with the profile that produced it.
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

from . import runlog, ucn
from .cl3000 import Cl3000, Cl3000Error, Recorder as DispRecorder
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
    # KEYENCE CL-3000 displacement sensor, recorded during every dwell: "auto" = use it when it answers,
    # "on" = required (the run stops before any drive if it does not answer), "off" = never.
    cl3000: str = "auto"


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
        self.projects: list[dict] = []          # one entry per project VCS ran (search sweeps and dwells)
        self._tl: runlog.Timeline | None = None
        self._cur: dict | None = None
        self._log_failed = False
        self._cl: Cl3000 | None = None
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

    def _grab(self, seconds: float):
        """(samples, fs, counter of the first sample, counter after the last one, clock time of the read) or None."""
        eng = self.get_engine()
        if eng is None or getattr(eng, "error", None):
            return None
        fs = float(eng.fs)
        n = min(int(seconds * fs), int(eng.ring.capacity) - int(0.5 * fs))
        total = int(eng.ring.total)
        if total < n or n <= 0:
            return None
        data, start, end = eng.ring.read_range(total - n)
        return np.asarray(data, float), fs, int(start), int(end), time.time()

    # -- the written record of what ran ---------------------------------------
    def _begin(self, step_no: int, kind: str, label: str, proj: Path, lo: float, hi: float, level_g: float) -> None:
        try:
            prof = runlog.profile_record(proj)
            proj.with_suffix(".profile.json").write_text(json.dumps(prof, indent=1), encoding="utf-8")
            self._tl = runlog.Timeline(self.labels)
            self._cur = dict(step=step_no, kind=kind, label=label, project=proj.name, profile=proj.with_suffix(".profile.json").name,
                             opened=datetime.now().isoformat(timespec="seconds"), freq_lo_hz=round(lo, 4), freq_hi_hz=round(hi, 4),
                             level_g=level_g, seconds=prof["schedule"]["time_s"] if kind == "dwell" else None,
                             _prof=prof, _path=proj, _spec=None)
        except Exception as exc:  # noqa: BLE001  the record must never stop a run
            self._tl, self._cur = None, None
            self._warn_log(exc)

    def _warn_log(self, exc: Exception) -> None:
        if not self._log_failed:
            self._log_failed = True
            self.log(f"   (run record not written: {exc})")

    def _tick(self, phase: str, s=None) -> None:
        """One timeline row: the controller's read-out and what the sensors do right now."""
        if self._tl is None:
            return
        try:
            s = s or self.vcs.status()
            g = self._grab(1.0)
            if g is None:
                eng = self.get_engine()
                self._tl.add(phase, s, time.time(), int(eng.ring.total) if eng is not None else -1, float("nan"), "", None)
                return
            data, fs, _i0, i1, t = g
            f, ch, amp = runlog.dominant(data, fs)
            self._tl.add(phase, s, t, i1, f, self.labels[ch] if 0 <= ch < len(self.labels) else "", amp)
        except Exception as exc:  # noqa: BLE001
            self._warn_log(exc)

    def _end(self, result: str) -> None:
        """Close the record of the project that just ran: timeline, figure, index entry."""
        cur, tl, self._cur, self._tl = self._cur, self._tl, None, None
        if cur is None or tl is None:
            return
        try:
            proj: Path = cur["_path"]
            tl.save(proj.with_suffix(".timeline.csv"))
            cur.update(timeline=proj.with_suffix(".timeline.csv").name, closed=datetime.now().isoformat(timespec="seconds"), result=result)
            spec = cur["_spec"]
            if spec is not None:
                f, amp, x_label = spec
                rec = dict(sample_start=cur["sample_start"], sample_end=cur["sample_end"]) if "sample_start" in cur else None
                title = f"{cur['label']}: {'search sweep' if cur['kind'] == 'search' else 'dwell'}  ({cur['opened']})"
                if runlog.overview(proj.with_suffix(".png"), title, cur["_prof"], tl, f, amp, self.labels, rec, x_label):
                    cur["figure"] = proj.with_suffix(".png").name
            entry = {k: v for k, v in cur.items() if not k.startswith("_")}
            entry["profile_values"] = cur["_prof"]
            self.projects.append(entry)
        except Exception as exc:  # noqa: BLE001
            self._warn_log(exc)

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

    def _wait(self, seconds: float, what: str, each: Callable[[], None] | None = None) -> None:
        """Sleep while watching VCS, the sensors and the stop button; ``each`` runs on every pass."""
        t_end = time.time() + seconds
        while time.time() < t_end:
            if each is not None:
                each()
            if self._halt.is_set():
                raise VcsError("stopped by the user")
            s = self.vcs.status()
            if s.run in (ABORTED, ENDED, IDLE):
                raise VcsError(f"VCS left the test during {what}: {s.line()}")
            over = self._over_limit()
            if over:
                raise VcsError(over)
            self._tick(what, s)
            time.sleep(0.25)

    def _stop_vcs(self) -> None:
        try:
            self.vcs.stop()
            t_end = time.time() + 60
            while time.time() < t_end:
                s = self.vcs.status()
                self._tick("stopping", s)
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
            self._tick("starting", s)
            time.sleep(0.4)
        if abs(s.demand - level_g) > 0.15 * level_g:
            raise VcsError(f"VCS runs {s.demand:.4g} g, asked for {level_g:.4g} g: the project was not read as written")

    def _search(self, step: Step, out: Path, tag: str, step_no: int = 0) -> dict:
        """Narrow sweep around the impact frequency; where is the response largest?"""
        p = self.plan
        lo, hi = step.freq * (1 - p.search_width), step.freq * (1 + p.search_width)
        proj = out / f"{tag}_search.ucn"
        ucn.make_sweep(p.template, proj, lo, hi, step.level_g, 1.0, 1)
        self.log(f"{step.label}: search sweep {lo:.2f}-{hi:.2f} Hz at {step.level_g:g} g")
        self._begin(step_no, "search", step.label, proj, lo, hi, step.level_g)
        result = "no sensor data"
        try:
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
                self._tick("sweep", s)
                time.sleep(0.25)
            took = time.time() - t0
            g = self._grab(took + 1.0)
            self._stop_vcs()
            if g is None or not p.responses:
                self.log("   no live sensor data: the search gives nothing, dwelling at the impact frequency")
                return {}
            data, fs, i0, _i1, t_read = g
            self._save_search(proj, data, fs, i0, t_read, lo, hi)
            f_pk, a_pk, k, band = sweep_peak(data[p.responses], fs, lo, hi)
            if not np.isfinite(f_pk):
                self.log("   no sweep seen by the sensors: dwelling at the impact frequency")
                result = "no sweep seen"
                return {}
            edge = min(f_pk - lo, hi - f_pk) < 0.1 * (hi - lo)
            res = dict(search_lo=lo, search_hi=hi, search_seconds=took, peak_hz=f_pk, peak_g=a_pk,
                       peak_sensor=self.labels[p.responses[k]], half_power_hz=list(band), peak_at_edge=bool(edge),
                       gain_over_table=a_pk / step.level_g)
            self.log(f"   largest response {a_pk:.3g} g on {res['peak_sensor']} at {f_pk:.2f} Hz "
                     f"(impact test {step.freq:.2f} Hz, {f_pk - step.freq:+.2f}); half-power {band[0]:.2f}-{band[1]:.2f} Hz"
                     + ("; AT THE EDGE of the sweep: widen the search" if edge else ""))
            result = f"peak {f_pk:.2f} Hz, {a_pk:.3g} g on {res['peak_sensor']}"
            return res
        except Exception as exc:
            result = f"stopped: {exc}"
            raise
        finally:
            self._end(result)

    def _save_search(self, proj: Path, data: np.ndarray, fs: float, i0: int, t_read: float, lo: float, hi: float) -> None:
        """The sweep as recorded, and every channel's amplitude against the drive frequency."""
        if self._cur is None:
            return
        try:
            prof = self._cur["_prof"]
            self._cur.update(runlog.save_recording(proj.with_suffix(".npz"), data, fs, self.labels, i0, t_read, prof))
            T, F, A = runlog.sweep_response(data, fs, lo, hi)
            if len(F):
                runlog.save_spectrum(proj.with_suffix(".spectrum.csv"), F, A.T, self.labels, prof, extra={"time_s": T})
                self._cur["spectrum"] = proj.with_suffix(".spectrum.csv").name
                order = np.argsort(F)
                self._cur["_spec"] = (F[order], A.T[:, order], "drive frequency during the sweep (Hz)")
        except Exception as exc:  # noqa: BLE001
            self._warn_log(exc)

    def _dwell(self, step: Step, freq: float, out: Path, tag: str, step_no: int = 0) -> dict:
        p = self.plan
        seconds = int(p.settle_s + p.record_s + 30)
        proj = out / f"{tag}.ucn"
        made = ucn.make_dwell(p.template, proj, freq, step.level_g, seconds)
        self.log(f"{step.label}: dwell project {proj.name} ({made.describe()})")
        self._begin(step_no, "dwell", step.label, proj, freq, freq, step.level_g)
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

    # -- the displacement sensor (optional) ----------------------------------------
    def _disp_begin(self, eng) -> DispRecorder | None:
        if self._cl is None:
            return None
        try:
            rec = DispRecorder(self._cl, (lambda: int(eng.ring.total)) if eng is not None else None)
            rec.begin()
            return rec
        except Cl3000Error as exc:
            self.log(f"   CL-3000: not recorded ({exc})")
            return None

    def _disp_poll(self, rec: DispRecorder | None) -> None:
        if rec is None or getattr(rec, "failed", False):
            return
        try:
            rec.poll()
        except Cl3000Error as exc:
            rec.failed = True
            self.log(f"   CL-3000: reading stopped ({exc}); what was read so far is kept")

    def _disp_save(self, rec: DispRecorder | None, res: dict, out: Path, daq_fs: float) -> None:
        if rec is None:
            return
        try:
            r = rec.result(daq_fs)
            x, fs = r["disp_mm"].astype(float), float(r["fs"])
            if x.size == 0:
                self.log("   CL-3000: no points read")
                return
            path = out / f"{res['tag']}.cl3000.npz"
            np.savez_compressed(path, **r)
            ok = np.isfinite(x)
            info = dict(file=path.name, points=int(x.size), fs=fs, no_value=int((~ok).sum()), lost=int(r["samples_lost"]))
            f = res.get("freq_measured") or res["freq_set"]
            if ok.all() and fs > 2.5 * f:
                info["amplitude_um"] = float(abs(tone(x[None, :], fs, f)[0]) * 1000.0)
                info["mean_mm"] = float(x.mean())
            res["cl3000"] = info
            if self._cur is not None:
                self._cur["cl3000"] = path.name
            amp = f", {info['amplitude_um']:.3f} um peak at {f:.2f} Hz" if "amplitude_um" in info else ""
            bad = f", {info['no_value']} points without a value" if info["no_value"] else ""
            lost = f", {info['lost']} points LOST" if info["lost"] else ""
            self.log(f"   saved {path.name} ({x.size} points, {fs:.1f} points/s{amp}{bad}{lost})")
        except (Cl3000Error, OSError, ValueError) as exc:
            self.log(f"   CL-3000: not saved ({exc})")

    def _record(self, res: dict, out: Path) -> None:
        p = self.plan
        self.state = "recording"
        self.log(f"   recording {p.record_s:g} s  <-- start the camera now")
        # The ring holds about 30 s, so a longer record is collected piece by piece while it runs.
        eng = self.get_engine()
        parts: list[np.ndarray] = []
        mark = {"first": -1, "next": int(eng.ring.total) if eng is not None else 0, "lost": 0}

        def collect() -> None:
            e = self.get_engine()
            if e is None or getattr(e, "error", None):
                return
            block, a, b = e.ring.read_range(mark["next"])
            if b <= a:
                return
            if mark["first"] < 0:
                mark["first"] = a
            mark["lost"] += a - mark["next"]            # > 0 only if the ring wrapped between two passes
            if a > mark["next"] and parts:
                parts.append(np.full((block.shape[0], a - mark["next"]), np.nan, np.float32))
            parts.append(block.astype(np.float32))
            mark["next"] = b

        disp = self._disp_begin(eng)

        def collect_all() -> None:
            collect()
            self._disp_poll(disp)

        self._wait(p.record_s, "recording", collect_all)
        collect_all()
        s = self.vcs.status()
        res.update(vcs_demand_g=s.demand, vcs_control_g=s.control, vcs_drive_v=s.drive)
        self._disp_save(disp, res, out, float(eng.fs) if eng is not None else 0.0)
        if not parts:
            return
        t_read = time.time()
        data, fs, i0 = np.concatenate(parts, axis=1).astype(float), float(eng.fs), mark["first"]
        if mark["lost"]:
            res["samples_lost"] = int(mark["lost"])
            self.log(f"   WARNING: {mark['lost']} samples were lost while recording (filled with NaN)")
        path = out / f"{res['tag']}.npz"
        if self._cur is not None:
            try:
                prof = self._cur["_prof"]
                self._cur.update(runlog.save_recording(path, data, fs, self.labels, i0, t_read, prof))
                f, sp = runlog.spectrum(data, fs, f_max=1000.0)
                runlog.save_spectrum(path.with_suffix(".spectrum.csv"), f, sp, self.labels, prof)
                self._cur["spectrum"] = path.with_suffix(".spectrum.csv").name
                self._cur["_spec"] = (f[1:], sp[:, 1:], "frequency (Hz), spectrum of the recording")
            except Exception as exc:  # noqa: BLE001
                self._warn_log(exc)
        if not path.exists():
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
            mode = {True: "on", False: "off"}.get(p.cl3000, str(p.cl3000).lower())
            if mode in ("auto", "on"):
                try:
                    self._cl = Cl3000()
                    self._cl.open()
                    first, count, value = self._cl.status()
                    self.log(f"CL-3000 connected: now {value:.4f} mm (unit {self._cl.unit})"
                             + ("" if np.isfinite(value) else "  <-- no value: the target is out of range"))
                except Cl3000Error as exc:
                    if self._cl is not None:
                        self._cl.close()
                    self._cl = None
                    if mode == "on":
                        raise VcsError(f"the CL-3000 displacement sensor is required but did not answer: {exc}") from exc
                    self.log(f"CL-3000 displacement sensor not found: recording without it ({exc})")
            tpl = ucn.read(p.template)
            self.log(f"template: {Path(p.template).name} ({tpl.describe()})")
            can_search = p.search and tpl.entries[0].kind == ucn.SWEEP
            if p.search and not can_search:
                self.log("the template is a dwell project: no search sweep, dwelling at the frequencies given")
            for n, step in enumerate(p.steps, start=1):
                if self._halt.is_set():
                    raise VcsError("stopped by the user")
                tag = f"{n:02d}_{step.label}_{step.level_g:g}g".replace(" ", "")
                found = self._search(step, out, tag, n) if can_search else {}
                freq = round(found["peak_hz"], 2) if found and not found["peak_at_edge"] else step.freq
                time.sleep(1.0)
                res = self._dwell(step, freq, out, f"{tag}_{freq:.2f}Hz", n)
                res.update(impact_hz=step.freq, search=found)
                self._record(res, out)
                self._stop_vcs()
                self._end(f"{res.get('freq_measured') or freq:.2f} Hz, VCS control {res.get('vcs_control_g', float('nan')):.4g} g")
                self.results.append(res)
                self.state = "between"
                time.sleep(2.0)
            self.log("all modes done")
        except (VcsError, ucn.UcnError, OSError) as exc:
            ok = False
            self.log(f"STOPPED: {exc}")
            self._stop_vcs()
            self._end(f"stopped: {exc}")
        finally:
            self.state = "idle"
            try:
                (out / "resonance.json").write_text(json.dumps(
                    dict(finished=datetime.now().isoformat(timespec="seconds"), ok=ok, plan=asdict(p),
                         channels=self.labels, results=self.results, log_version=runlog.VERSION, projects=self.projects),
                    indent=1), encoding="utf-8")
                runlog.write_index(out, self.projects)
                if self.projects:
                    self.log(f"run record: run_index.csv lists {len(self.projects)} projects with profile, timeline, recording and spectrum")
            except OSError:
                pass
            if self._cl is not None:
                self._cl.close()
                self._cl = None
            if self._done is not None:
                self._done(ok, self.results)
