r"""KEYENCE CL-3000 confocal displacement sensor, recorded next to the accelerometers.

The controller keeps a running buffer of its OUT 1 values (30 000 points, every point numbered). A small
bridge in 32-bit PowerShell (cl3000_bridge.ps1) reads it over USB through the communication modules that
come with CL-NavigatorN; nothing is written to the controller. CL-NavigatorN must be closed while the
bridge is connected (one USB client at a time).

``Recorder`` collects the buffer piece by piece while a recording runs and notes, at every pass, the
controller's point number together with the DAQ sample counter and the PC clock. Those pairs place the
displacement on the DAQ time axis to within the USB round trip and the DAQ block length (tens of ms).
A finer alignment has to come from the signals themselves (an accelerometer next to the measured spot).

The two instruments have separate sample clocks: ``fs`` in the saved file is the rate measured against
the PC clock during the recording, not the nominal one.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

NAVIGATOR_DIR = Path(r"C:\Program Files (x86)\KEYENCE\CL-NavigatorN")
BUFFER_POINTS = 30000
INVALID = 2_000_000_000          # |counts| above this are the controller's "no value" codes
# Counts per millimetre by the controller's minimum display unit. Mm4 (0.0001 mm) is the one seen; the
# others are taken to follow the same rule and have not been checked against the display.
MM_PER_COUNT = {"Mm2": 1e-2, "Mm3": 1e-3, "Mm4": 1e-4, "Mm5": 1e-5, "Um1": 1e-4, "Um2": 1e-5, "Um3": 1e-6}


class Cl3000Error(RuntimeError):
    pass


def _bridge_script() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    for p in (base / "vibrastudio" / "shaker" / "cl3000_bridge.ps1", Path(__file__).with_name("cl3000_bridge.ps1")):
        if p.exists():
            return p
    raise Cl3000Error("cl3000_bridge.ps1 not found")


class Cl3000:
    """One USB connection to the controller. Thread-safe; every call is one round trip."""

    def __init__(self) -> None:
        self._p: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.unit = ""
        self.mm_per_count = 1e-4

    def open(self) -> None:
        if self._p is not None and self._p.poll() is None:
            return
        ps = Path(os.environ.get("WINDIR", r"C:\Windows")) / "SysWOW64" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not ps.exists():
            raise Cl3000Error("32-bit Windows PowerShell not found")
        if not (NAVIGATOR_DIR / "Command.dll").exists():
            raise Cl3000Error(f"CL-NavigatorN is not installed ({NAVIGATOR_DIR})")
        self._p = subprocess.Popen(
            [str(ps), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(_bridge_script()),
             "-Dir", str(NAVIGATOR_DIR)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        first = self._read()
        if not first.get("ok"):
            self.close()
            raise Cl3000Error(first.get("error", "bridge did not start"))
        self.unit = str(first.get("unit", ""))
        self.mm_per_count = MM_PER_COUNT.get(self.unit, 1e-4)

    def _read(self) -> dict:
        assert self._p is not None and self._p.stdout is not None
        while True:
            line = self._p.stdout.readline()
            if not line:
                raise Cl3000Error("the CL-3000 bridge stopped")
            line = line.strip().lstrip("\ufeff")
            if line.startswith("{"):
                return json.loads(line)

    def _call(self, **cmd) -> dict:
        with self._lock:
            self.open()
            assert self._p is not None and self._p.stdin is not None
            self._p.stdin.write(json.dumps(cmd) + "\n")
            self._p.stdin.flush()
            r = self._read()
        if not r.get("ok"):
            raise Cl3000Error(r.get("error", "command failed"))
        return r

    def status(self) -> tuple[int, int, float]:
        """(number of the oldest point in the buffer, points in the buffer, current value in mm or nan)."""
        r = self._call(cmd="status")
        v = int(r["value"])
        return int(r["first"]), int(r["count"]), (v * self.mm_per_count if abs(v) < INVALID else float("nan"))

    def read(self, start: int, stop: int = 0) -> tuple[int, np.ndarray, int]:
        """(number of the first point returned, counts, number after the newest point in the buffer)."""
        r = self._call(cmd="read", **{"from": int(start), "to": int(stop)})
        return int(r["first"]), np.frombuffer(base64.b64decode(r["b64"]), dtype="<i4").copy(), int(r["end"])

    def close(self) -> None:
        p, self._p = self._p, None
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin is not None:
                p.stdin.write('{"cmd":"quit"}\n')
                p.stdin.flush()
                p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        finally:
            if p.poll() is None:
                p.kill()


class Recorder:
    """Collects the controller's buffer while a recording runs. Call ``poll`` a few times a second."""

    def __init__(self, cl: Cl3000, daq_total: Callable[[], int] | None = None) -> None:
        self.cl, self.daq_total = cl, daq_total
        self.parts: list[np.ndarray] = []
        self.first = -1
        self.next = -1
        self.lost = 0
        self.sync: list[tuple[float, int, int]] = []     # PC clock, point number after the newest point, DAQ samples so far

    def begin(self) -> None:
        first, count, _ = self.cl.status()
        self.next = first + count
        self._mark()

    def _mark(self, end: int | None = None) -> None:
        t0 = time.time()
        if end is None:
            first, count, _ = self.cl.status()
            end = first + count
        t1 = time.time()
        self.sync.append((0.5 * (t0 + t1), int(end), int(self.daq_total()) if self.daq_total else -1))

    def poll(self) -> None:
        t0 = time.time()
        a, block, end = self.cl.read(self.next)
        t1 = time.time()
        self.sync.append((0.5 * (t0 + t1), int(end), int(self.daq_total()) if self.daq_total else -1))
        if block.size == 0:
            return
        if self.first < 0:
            self.first = a
        if a > self.next:                        # the buffer wrapped between two passes
            self.lost += a - self.next
            if self.parts:
                self.parts.append(np.full(a - self.next, np.iinfo(np.int32).min, np.int32))
        self.parts.append(block)
        self.next = a + block.size

    def result(self, daq_fs: float = 0.0) -> dict:
        """Arrays for np.savez: displacement in mm (nan where the sensor had no value) and what places it in time."""
        counts = np.concatenate(self.parts) if self.parts else np.zeros(0, np.int32)
        mm = counts.astype(np.float64) * self.cl.mm_per_count
        mm[np.abs(counts.astype(np.int64)) >= INVALID] = np.nan
        s = np.array(self.sync, dtype=np.float64).reshape(-1, 3)
        fs = float("nan")
        t_first = float("nan")
        if len(s) >= 3 and s[-1, 0] > s[0, 0]:
            k, c = np.polyfit(s[:, 0] - s[0, 0], s[:, 1], 1)      # points per second of PC clock
            fs = float(k)
            if self.first >= 0 and k > 0:
                t_first = float(s[0, 0] + (self.first - c) / k)
        return dict(disp_mm=mm.astype(np.float32), counts=counts, mm_per_count=np.float64(self.cl.mm_per_count),
                    unit=np.array(self.cl.unit), index_start=np.int64(self.first), fs=np.float64(fs),
                    t_start_epoch=np.float64(t_first), samples_lost=np.int64(self.lost),
                    sync_t_epoch=s[:, 0], sync_index=s[:, 1].astype(np.int64), sync_daq_sample=s[:, 2].astype(np.int64),
                    daq_fs=np.float64(daq_fs))
