"""Remote control of the ECON vibration controller software (VCS 5).

VCS offers start / stop / pause / continue / open-project and a status read-out through an
in-process 32-bit COM server that talks to the running VCS over shared memory. VibraStudio is
64-bit, so a small 32-bit PowerShell script (vcs_bridge.ps1) holds the COM object and answers
JSON commands on its standard input. Nothing is registered in Windows: the COM class is found
through a manifest beside a private copy of VCSCtrlSrv.dll.

VCS itself has to be started by the user (it asks for administrator rights) with the Sine
function open.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

VCS_EXE_DIR = Path(r"C:\Program Files (x86)\Econ\VCS\Exe")
COM_FILES = ("VCSCtrlSrv.dll", "atl100.dll", "mfc100.dll", "msvcr100.dll", "msvcp100.dll")
MANIFEST = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity type="win32" name="VCSCtrlSrv.RegFree" version="1.0.0.0"/>
  <file name="VCSCtrlSrv.dll">
    <comClass clsid="{22022bb8-6cc7-410d-973c-236d4251444e}" threadingModel="Apartment" progid="VCSCtrlSrv.VCSCtrlSrv_V5" tlbid="{2780b232-4717-41a1-bb36-2df1e634cfcc}"/>
    <typelib tlbid="{2780b232-4717-41a1-bb36-2df1e634cfcc}" version="1.0" helpdir=""/>
  </file>
</assembly>
"""

TEST_TYPES = {1: "Random", 2: "RoR", 3: "SoR", 4: "SRoR", 5: "Sine", 6: "RSTD", 7: "Shock", 8: "SRS", 9: "TTH",
              10: "Road simulation", 16: "Sine oscillator", 17: "Vibro-shock"}
RUN_STATUS = {0: "idle", 1: "initialising", 2: "measuring noise", 3: "pre-test", 4: "pre-test paused",
              5: "pre-test ended", 6: "running", 7: "paused", 8: "sweep hold", 9: "test ended", 10: "ramping down",
              11: "aborted", 12: "waiting for data", 13: "low level"}
IDLE, RUNNING, ENDED, ABORTED = 0, 6, 9, 11
ABORTS = {0x1: "input channel open", 0x2: "control loop open", 0x4: "RMS high", 0x8: "RMS low", 0x10: "line high",
          0x20: "line low", 0x40: "sigma clip", 0x80: "notching", 0x100: "drive at maximum", 0x200: "stopped by user",
          0x400: "input channel abort", 0x800: "narrowband alarm", 0x1000: "loop-check gain too high"}


class VcsError(RuntimeError):
    pass


@dataclass
class Status:
    test_type: int
    run: int
    abort: int
    level: float
    demand: float          # g peak in a sine test
    control: float
    drive: float
    total_time: int
    test_time: int
    raw: dict

    @property
    def connected(self) -> bool:
        """VCS answers (every value is -1 while VCS is not running or no function is open)."""
        return self.run >= 0 and self.test_type >= 0

    @property
    def run_text(self) -> str:
        return RUN_STATUS.get(self.run, f"status {self.run}")

    @property
    def abort_text(self) -> str:
        if self.abort <= 0:
            return ""
        return ", ".join(t for bit, t in ABORTS.items() if self.abort & bit) or hex(self.abort)

    def line(self) -> str:
        if not self.connected:
            if vcs_process_running():
                return ("VCS is running but does not answer: open the Sine test in VCS; if it is open, "
                        "start VibraStudio as administrator too (VCS runs as administrator)")
            return "VCS not running: start Vibration Control and open the Sine test"
        s = f"{TEST_TYPES.get(self.test_type, self.test_type)}: {self.run_text}"
        if self.run not in (IDLE,):
            s += f", control {self.control:.4g} / demand {self.demand:.4g} g, drive {self.drive:.3g} V"
        if self.abort_text:
            s += f" [{self.abort_text}]"
        return s


def vcs_process_running() -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq VCSTest.exe", "/NH"], capture_output=True, text=True,
                             timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return "VCSTest.exe" in out
    except (OSError, subprocess.SubprocessError):
        return False


def vcs_window_state() -> tuple[bool, str]:
    """(VCS main window hung?, text of a message box VCS is showing or holding, '' if none).

    A project VCS cannot read leaves it with an error box (sometimes not even shown) or busy forever;
    the remote interface reports nothing of that, so the windows are looked at directly.
    """
    import ctypes
    from ctypes import wintypes
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq VCSTest.exe", "/NH", "/FO", "CSV"], capture_output=True,
                             text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        pids = {int(line.split(",")[1].strip('"')) for line in out.splitlines() if line.startswith('"VCSTest.exe"')}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False, ""
    if not pids:
        return False, ""
    u = ctypes.WinDLL("user32")
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def text(h) -> str:
        buf = ctypes.create_unicode_buffer(512)
        u.GetWindowTextW(h, buf, 512)
        return buf.value

    def cls(h) -> str:
        buf = ctypes.create_unicode_buffer(128)
        u.GetClassNameW(h, buf, 128)
        return buf.value

    tops: list[int] = []

    def on_top(h, _l):
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value in pids:
            tops.append(h)
        return True

    u.EnumWindows(proc(on_top), 0)
    hung, message, main_disabled = False, "", False
    for h in tops:
        c = cls(h)
        if c.startswith("Afx:") and u.IsWindowVisible(h):
            hung = hung or bool(u.IsHungAppWindow(h))
            main_disabled = main_disabled or not u.IsWindowEnabled(h)
        if c == "#32770":
            kids: list[int] = []

            def on_kid(k, _l):
                kids.append(k)
                return True

            u.EnumChildWindows(h, proc(on_kid), 0)
            words = [text(k) for k in kids if cls(k) == "Static" and text(k).strip()]
            if words and (u.IsWindowVisible(h) or True):
                message = " / ".join(words)[:200]
    if message and not (main_disabled or hung):
        message = ""                      # a message box kept from earlier, nothing is waiting
    return hung, message


def _com_dir() -> Path:
    """Private folder with VCSCtrlSrv.dll and the manifest (made on first use)."""
    d = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "VibraStudio" / "vcs_com"
    src = VCS_EXE_DIR
    if not (src / "VCSCtrlSrv.dll").exists():
        raise VcsError(f"ECON VCS is not installed ({src}\\VCSCtrlSrv.dll not found)")
    d.mkdir(parents=True, exist_ok=True)
    for name in COM_FILES:
        s, t = src / name, d / name
        if s.exists() and (not t.exists() or t.stat().st_size != s.stat().st_size):
            shutil.copy2(s, t)
    (d / "vcsctrl.manifest").write_text(MANIFEST, encoding="utf-8")
    return d


def _bridge_script() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    for p in (base / "vibrastudio" / "shaker" / "vcs_bridge.ps1", Path(__file__).with_name("vcs_bridge.ps1")):
        if p.exists():
            return p
    raise VcsError("vcs_bridge.ps1 not found")


class Vcs:
    """One connection to the running VCS. Thread-safe; every call is one round trip (well under a second)."""

    def __init__(self) -> None:
        self._p: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def open(self) -> None:
        if self._p is not None and self._p.poll() is None:
            return
        ps = Path(os.environ.get("WINDIR", r"C:\Windows")) / "SysWOW64" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not ps.exists():
            raise VcsError("32-bit Windows PowerShell not found")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._p = subprocess.Popen(
            [str(ps), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(_bridge_script()),
             "-ComDir", str(_com_dir())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            bufsize=1, creationflags=flags)
        first = self._read()
        if not first.get("ok"):
            self.close()
            raise VcsError(first.get("error", "bridge did not start"))

    def _read(self) -> dict:
        assert self._p is not None and self._p.stdout is not None
        while True:
            line = self._p.stdout.readline()
            if not line:
                raise VcsError("the VCS bridge stopped")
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
            raise VcsError(r.get("error", "command failed"))
        return r

    def status(self) -> Status:
        s = self._call(cmd="status")["status"]

        def num(k, kind=float):
            v = s.get(k)
            return kind(v) if v is not None else kind(-1)
        return Status(num("TestType", int), num("RunStatus", int), num("AbortReason", int), num("TestLevel"),
                      num("DemandVal"), num("CtrlVal"), num("DriveVal"), num("TotalTime", int), num("TestTime", int), s)

    def open_project(self, path: str | Path) -> None:
        p = Path(path).resolve()
        if not p.exists():
            raise VcsError(f"project not found: {p}")
        self._call(cmd="open", path=str(p))

    def start(self) -> int:
        return int(self._call(cmd="start").get("ret") or 0)

    def stop(self) -> int:
        return int(self._call(cmd="stop").get("ret") or 0)

    def pause(self) -> int:
        return int(self._call(cmd="pause").get("ret") or 0)

    def resume(self) -> int:
        return int(self._call(cmd="continue").get("ret") or 0)

    def close(self) -> None:
        p, self._p = self._p, None
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin is not None:
                p.stdin.write('{"cmd":"quit"}\n')
                p.stdin.flush()
                p.wait(timeout=3)
        except Exception:
            pass
        finally:
            if p.poll() is None:
                p.kill()
