"""Sine dwell / sweep projects for the ECON vibration controller (VCS 5).

VCS can be told from outside to open a saved project (*.ucn) and start it, but
not to change a profile. So a project is made here from one the user saved in
VCS (the template): the same file, with only the numbers of the profile and of
the schedule entry replaced. Channel table, sensitivities, limits and control
settings stay exactly as the user set them in VCS.

Layout (found by comparing saved projects with VCS's own profile/schedule
exports; little-endian, MFC archive, strings with a one-byte length):

  "Schedule"  u32 n_entries, then per entry 15 words that matter
      [0] type  15 = sweep, 16 = dwell
      [4] low Hz  [5] high Hz  [6] start / dwell Hz  [7] sweep rate
      [9] time s  [11] cycles  [13] level (ratio)  [14] sweeps
    The entry is stored twice in the section; both copies are changed.
  "Profile"   u8 0, u32 lines, f32, f64 (high/low)^(1/lines), 16 words, then
      [10] peak acceleration m/s^2  [11] peak velocity m/s  [12] peak displacement m
      [15] n breakpoints, then per breakpoint 12 words
      [0] Hz  [3] acceleration m/s^2 (peak)  [8..11] alarm and abort limits dB
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

G = 9.80665
MAGIC = bytes.fromhex("d40ccf1d")
SWEEP, DWELL = 15, 16
MAX_LEVEL_G = 1.0              # nothing above this is ever written
F_MIN, F_MAX = 2.0, 2000.0


# A dwell entry as VCS writes it (49 words: 18.9 Hz, 50 s), used when the template's entry is a sweep.
# The record has the same size for both kinds, so it can take the place of a sweep entry.
ENTRY_BYTES = 196
DWELL_RECORD = bytes.fromhex(
    "1000000000000000000000000000000000000000000000003333974100000000000000003200000000000000b0030000"
    "000000000000803f04000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000070420000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000048e17a3fcdcccc3d6f12833a00000000ef3b353f08ceb43fce4d003fc164ff3f0000000000000000"
    "00000000")


class UcnError(ValueError):
    pass


@dataclass
class Entry:
    kind: int
    low: float
    high: float
    freq: float
    rate: float
    time_s: int
    cycles: int
    level: float
    sweeps: int
    offsets: tuple[int, ...]      # where the copies of this entry start


@dataclass
class Project:
    lines: int
    peak_ms2: float
    points: list[tuple[float, float]]      # (Hz, g peak)
    entries: list[Entry]

    def describe(self) -> str:
        pts = ", ".join(f"{f:g} Hz {a:.4g} g" for f, a in self.points)
        out = [f"profile: {pts}"]
        for e in self.entries:
            if e.kind == DWELL:
                out.append(f"dwell {e.freq:g} Hz, {e.time_s} s, level x{e.level:g}")
            elif e.kind == SWEEP:
                out.append(f"sweep {e.low:g}-{e.high:g} Hz from {e.freq:g} Hz, rate {e.rate:g}, "
                           f"{e.sweeps} sweeps, level x{e.level:g}")
            else:
                out.append(f"entry type {e.kind}")
        return "; ".join(out)


def _section(b: bytes, name: str) -> int:
    """Offset of the first byte after the section name."""
    key = MAGIC + bytes([len(name)]) + name.encode("ascii")
    k = b.find(key)
    if k < 0 or b.find(key, k + 1) >= 0:
        raise UcnError(f"'{name}' section not found exactly once: not a VCS sine project?")
    return k + len(key)


def _u(b, o):
    return struct.unpack_from("<I", b, o)[0]


def _f(b, o):
    return struct.unpack_from("<f", b, o)[0]


def _layout(b: bytes) -> dict:
    s, p = _section(b, "Schedule"), _section(b, "Profile")
    if not s < p:
        raise UcnError("unexpected section order")
    if b[p] != 0:
        raise UcnError("profile header not as expected")
    w = p + 17                                    # word 0 of the profile block
    n = _u(b, w + 60)
    if not 2 <= n <= 64:
        raise UcnError(f"profile has {n} breakpoints")
    return dict(sched=s, prof=p, words=w, n_points=n, points=w + 64)


def read(path: str | Path) -> Project:
    b = Path(path).read_bytes()
    if b[:4] != MAGIC:
        raise UcnError("not a VCS project file")
    L = _layout(b)
    pts = []
    for i in range(L["n_points"]):
        o = L["points"] + 48 * i
        lim = [_f(b, o + 32 + 4 * k) for k in range(4)]
        if not (lim[0] < 0 < lim[1] and lim[2] < 0 < lim[3]):
            raise UcnError("breakpoint record not as expected")
        pts.append((_f(b, o), _f(b, o + 12) / G))
    n_ent = _u(b, L["sched"])
    if n_ent != 1:
        raise UcnError(f"the template must have exactly one schedule entry (it has {n_ent})")
    o = L["sched"] + 4
    head = b[o:o + 60]
    offs, k = [], b.find(head, o, L["prof"])
    while k >= 0:
        offs.append(k)
        k = b.find(head, k + 1, L["prof"])
    if len(offs) != 2:
        raise UcnError(f"schedule entry found {len(offs)} times, expected 2")
    e = Entry(_u(b, o), _f(b, o + 16), _f(b, o + 20), _f(b, o + 24), _f(b, o + 28), _u(b, o + 36),
              _u(b, o + 44), _f(b, o + 52), _u(b, o + 56), tuple(offs))
    if e.kind not in (SWEEP, DWELL):
        raise UcnError(f"schedule entry type {e.kind} is not a sweep or a dwell")
    return Project(_u(b, L["prof"] + 1), _f(b, L["words"] + 40), pts, [e])


def _check(freq: float, level_g: float) -> None:
    if not F_MIN <= freq <= F_MAX:
        raise UcnError(f"frequency {freq} Hz outside {F_MIN}-{F_MAX} Hz")
    if not 0 < level_g <= MAX_LEVEL_G:
        raise UcnError(f"level {level_g} g outside 0-{MAX_LEVEL_G} g")


def _scale_curves(buf: bytearray, a_old: float, a_new: float, limits_db: list[float]) -> int:
    """Rescale the stored profile and limit curves (long runs of one value) to the new level.

    VCS draws these curves when a project is opened. They are redrawn from the profile table when
    a test starts, but a project whose curves and table disagree is not something VCS ever writes.
    """
    import numpy as np
    ratios = [1.0] + [10.0 ** (d / 20.0) for d in limits_db]
    n_runs = 0
    for shift in range(4):
        n = (len(buf) - shift) // 4
        v = np.frombuffer(bytes(buf[shift:shift + 4 * n]), dtype="<f4")
        same = np.flatnonzero(v[1:] != v[:-1])                      # ends of constant runs
        starts = np.r_[0, same + 1]
        ends = np.r_[same, n - 1]
        for s0, e0 in zip(starts, ends):
            if e0 - s0 + 1 < 1024 or not np.isfinite(v[s0]) or v[s0] <= 0:
                continue
            if any(abs(float(v[s0]) / (a_old * r) - 1.0) < 2e-3 for r in ratios):
                new = np.full(e0 - s0 + 1, float(v[s0]) * a_new / a_old, dtype="<f4").tobytes()
                buf[shift + 4 * s0: shift + 4 * (e0 + 1)] = new
                n_runs += 1
    return n_runs


def _write_profile(buf: bytearray, L: dict, f_lo: float, f_hi: float, level_g: float) -> None:
    if L["n_points"] != 2:
        raise UcnError("the template profile must have two breakpoints (flat level)")
    a = level_g * G
    a_old = _f(buf, L["points"] + 12)
    if abs(_f(buf, L["points"] + 48 + 12) - a_old) > 1e-4 * a_old:
        raise UcnError("the template profile is not flat")
    _scale_curves(buf, a_old, a, [_f(buf, L["points"] + 32 + 4 * k) for k in range(4)])
    for i, f in enumerate((f_lo, f_hi)):
        o = L["points"] + 48 * i
        struct.pack_into("<f", buf, o, f)
        struct.pack_into("<f", buf, o + 12, a)
        struct.pack_into("<f", buf, o + 28, 0.0)                       # slope dB/oct of a flat profile
    w = L["words"]
    v = a / (2 * math.pi * f_lo)
    struct.pack_into("<fff", buf, w + 40, a, v, v / (2 * math.pi * f_lo))
    lines = _u(buf, L["prof"] + 1)
    struct.pack_into("<d", buf, L["prof"] + 9, (f_hi / f_lo) ** (1.0 / lines))


def make_dwell(template: str | Path, out: str | Path, freq: float, level_g: float, seconds: float,
               band_hz: float = 0.2) -> Project:
    """Copy of the template that dwells at ``freq`` with ``level_g`` (peak) for ``seconds``."""
    _check(freq, level_g)
    if not 1 <= seconds <= 3600:
        raise UcnError("dwell time outside 1-3600 s")
    src = Path(template).read_bytes()
    tpl = read(template)
    L = _layout(src)
    buf = bytearray(src)
    if tpl.entries[0].kind == SWEEP:                    # a sweep project: its entry becomes a dwell
        assert len(DWELL_RECORD) == ENTRY_BYTES
        for o in tpl.entries[0].offsets:
            buf[o:o + ENTRY_BYTES] = DWELL_RECORD
    _write_profile(buf, L, freq, freq + band_hz, level_g)
    f32 = struct.unpack("<f", struct.pack("<f", freq))[0]
    for o in tpl.entries[0].offsets:
        struct.pack_into("<f", buf, o + 24, freq)
        struct.pack_into("<I", buf, o + 36, int(round(seconds)))
        struct.pack_into("<I", buf, o + 44, int(f32 * round(seconds)))
        struct.pack_into("<f", buf, o + 52, 1.0)
    Path(out).write_bytes(bytes(buf))
    got = read(out)
    e = got.entries[0]
    ok = (e.kind == DWELL and abs(e.freq - freq) < 1e-3 and e.time_s == int(round(seconds)) and len(got.points) == 2
          and all(abs(a - level_g) < 1e-5 for _, a in got.points) and abs(got.points[0][0] - freq) < 1e-3)
    if not ok or len(buf) != len(src):
        Path(out).unlink(missing_ok=True)
        raise UcnError("the written project does not read back as intended")
    return got


def make_sweep(template: str | Path, out: str | Path, f_lo: float, f_hi: float, level_g: float,
               rate: float, sweeps: int = 1) -> Project:
    """Copy of a sweep template: one sweep f_lo -> f_hi at ``rate`` (the template's unit, Oct/Min by default)."""
    _check(f_lo, level_g)
    _check(f_hi, level_g)
    if not f_lo < f_hi or not 0 < rate <= 10 or not 1 <= sweeps <= 100:
        raise UcnError("sweep range, rate or count out of range")
    src = Path(template).read_bytes()
    tpl = read(template)
    if tpl.entries[0].kind != SWEEP:
        raise UcnError("the template's schedule entry is not a sweep")
    L = _layout(src)
    buf = bytearray(src)
    _write_profile(buf, L, f_lo, f_hi, level_g)
    for o in tpl.entries[0].offsets:
        struct.pack_into("<fff", buf, o + 16, f_lo, f_hi, f_lo)
        struct.pack_into("<f", buf, o + 28, rate)
        struct.pack_into("<f", buf, o + 52, 1.0)
        struct.pack_into("<I", buf, o + 56, sweeps)
    Path(out).write_bytes(bytes(buf))
    return read(out)
