"""Windows force-kill for :func:`gateway.status.terminate_pid`: ``taskkill /PID <pid> /T /F``.

taskkill walks the tree from one snapshot and exits non-zero when any member is already gone by the
time it reaches it. A venv ``Scripts\\python.exe`` is a launcher whose real interpreter runs as its
child inside a kill-on-close job: terminating the launcher closes the job, the kernel reaps the child
while taskkill is still on its way to it, and taskkill reports "The process with PID <child> (child
process of PID <pid>) could not be terminated. Reason: There is no running instance of the task."
The process the caller asked to kill is dead, so that exit code is not a failure; the error stands
only while the target itself is still running.
"""
from __future__ import annotations

import os
import signal
import subprocess

# TerminateProcess is asynchronous: bound the wait for the target's handle to signal.
_TARGET_EXIT_WAIT_MS = 5000


def taskkill_tree(pid: int) -> None:
    """Force-kill *pid* and its descendants; raise ``OSError`` only if *pid* survives."""
    # Hide flags: a bare taskkill spawn from windowless pythonw.exe would flash a conhost window.
    from hermes_cli._subprocess_compat import windows_hide_flags

    try:
        result = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10, creationflags=windows_hide_flags(),
            check=False,
        )
    except FileNotFoundError:
        os.kill(pid, signal.SIGTERM)
        return
    if result.returncode != 0 and not _target_exited(pid):
        details = (result.stderr or result.stdout or "").strip()
        raise OSError(details or f"taskkill failed for PID {pid}")


def _target_exited(pid: int) -> bool:
    """Whether *pid* is gone: no such process, or its handle signals within the bound. A PID that is
    alive, inaccessible or unreadable counts as NOT exited, so taskkill's error is kept."""
    import ctypes

    kernel32 = ctypes.windll.kernel32  # ty: ignore[missing-attribute] -- Windows-only caller
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.restype = ctypes.c_uint
    kernel32.GetLastError.restype = ctypes.c_uint
    SYNCHRONIZE, WAIT_OBJECT_0, ERROR_INVALID_PARAMETER = 0x100000, 0, 87
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        return kernel32.GetLastError() == ERROR_INVALID_PARAMETER
    try:
        return kernel32.WaitForSingleObject(handle, _TARGET_EXIT_WAIT_MS) == WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)
