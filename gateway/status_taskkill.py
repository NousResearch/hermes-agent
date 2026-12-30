"""Windows force-kill for :func:`gateway.status.terminate_pid`: ``taskkill /PID <pid> /T /F``.

taskkill walks the tree from one snapshot and exits non-zero when any member is already gone by the
time it reaches it. A venv ``Scripts\\python.exe`` is a launcher whose real interpreter runs as its
child inside a kill-on-close job: terminating the launcher closes the job, the kernel reaps the child
while taskkill is still on its way to it, and taskkill reports "The process with PID <child> (child
process of PID <pid>) could not be terminated. Reason: There is no running instance of the task."

A handle to the target is opened BEFORE taskkill and held across it, so after a non-zero exit
"did the target die?" is asked of that same process object (a recycled PID is a different object).
It signals within the bound -> the kill landed. No handle up front -> a non-zero exit raises.
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
from collections.abc import Callable

# TerminateProcess is asynchronous: bound the wait for the held handle to signal.
_TARGET_EXIT_WAIT_MS = 5000
_SYNCHRONIZE, _PROCESS_QUERY_LIMITED_INFORMATION, _WAIT_OBJECT_0 = 0x100000, 0x1000, 0


def taskkill_tree(pid: int, *, still_owned: Callable[[], bool] | None = None) -> None:
    """Force-kill *pid* and its descendants; raise ``OSError`` unless the held target signals."""
    # Hide flags: a bare taskkill spawn from windowless pythonw.exe would flash a conhost window.
    from hermes_cli._subprocess_compat import windows_hide_flags
    from hermes_platform.resolver.windows_system import system_tool

    kernel32 = ctypes.windll.kernel32  # ty: ignore[missing-attribute] -- Windows-only caller
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.restype = ctypes.c_uint
    handle = kernel32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    try:
        try:
            if still_owned is not None and not still_owned():
                return
            result = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"], executable=system_tool("taskkill"), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=10, creationflags=windows_hide_flags(),
                check=False,
            )
        except FileNotFoundError:
            if still_owned is None or still_owned():
                os.kill(pid, signal.SIGTERM)
            return
        if result.returncode == 0 or (handle and kernel32.WaitForSingleObject(
                ctypes.c_void_p(handle), _TARGET_EXIT_WAIT_MS) == _WAIT_OBJECT_0):
            return
        details = (result.stderr or result.stdout or "").strip()
        raise OSError(details or f"taskkill failed for PID {pid}")
    finally:
        if handle:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
