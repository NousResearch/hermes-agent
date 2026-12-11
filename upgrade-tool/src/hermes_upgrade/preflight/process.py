"""Read a local process incarnation; no Hermes imports, argv guesses or process termination.

Gateway fingerprints are Linux clock ticks or Darwin/Windows centiseconds
(v2026.8.3:gateway/status.py:288-323; v1.0.2:gateway/status.py:462-492).
"""

import ctypes
import errno
import os
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Birth:
    """Independent clocks used by the writers; boot-relative seconds are Linux-specific."""

    fingerprint: int
    epoch: float
    boot_seconds: float | None = None


def _linux(pid: int) -> Birth | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except FileNotFoundError as exc:
        try:
            os.kill(pid, 0)  # Distinguish a hidden procfs entry from a nonexistent pid.
        except ProcessLookupError:
            return None
        raise OSError("process birth is hidden by procfs") from exc
    if fields[0] in {b"Z", b"X"}:
        return None
    ticks = int(fields[19])
    seconds = ticks / os.sysconf("SC_CLK_TCK")
    for line in Path("/proc/stat").read_bytes().splitlines():
        if line.startswith(b"btime "):
            return Birth(ticks, int(line.split()[1]) + seconds, seconds)
    raise OSError("kernel did not report boot time")


def _windows(pid: int) -> Birth | None:
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel.WaitForSingleObject.restype = w.DWORD
    kernel.GetProcessTimes.argtypes = [w.HANDLE, *([ctypes.POINTER(w.FILETIME)] * 4)]
    handle = kernel.OpenProcess(0x101000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not handle:
        if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER: PID no longer exists.
            return None
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        wait = kernel.WaitForSingleObject(handle, 0)
        if wait == 0:
            return None
        if wait != 258:
            raise ctypes.WinError(ctypes.get_last_error())
        times = [w.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
        epoch = (ticks - 116444736000000000) / 10000000
        return Birth(round(epoch * 100), epoch)
    finally:
        kernel.CloseHandle(handle)


def _darwin(pid: int) -> Birth | None:
    # <sys/proc_info.h>, struct proc_bsdinfo (PROC_PIDTBSDINFO): avoid ps's whole-second rounding.
    class Info(ctypes.Structure):
        _fields_ = [
            ("flags", ctypes.c_uint32),
            ("status", ctypes.c_uint32),
            ("ids", ctypes.c_uint32 * 10),
            ("comm", ctypes.c_char * 16),
            ("name", ctypes.c_char * 32),
            ("misc", ctypes.c_uint32 * 6),
            ("sec", ctypes.c_uint64),
            ("usec", ctypes.c_uint64),
        ]

    fn = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    info = Info()
    count = fn(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info))
    if count != ctypes.sizeof(info):
        if ctypes.get_errno() == errno.ESRCH:
            return None
        raise OSError("libproc did not return process birth")
    if info.status == 5:  # SZOMB
        return None
    epoch = info.sec + info.usec / 1000000
    return Birth(round(epoch * 100), epoch)


def inspect(
    pid: int, *, namespace: object = None, boot_epoch: object = None, boot_id: object = None
) -> Birth | None:
    """Return birth evidence, None for a dead or earlier-boot owner, or raise on inconclusive inspection."""
    if namespace is not None and namespace != str(Path("/proc/self/ns/pid").stat().st_ino):
        raise ValueError("PID namespace is not local")
    if boot_epoch or boot_id:
        if boot_epoch and (not isinstance(boot_epoch, str) or boot_epoch.count(":") != 1):
            raise ValueError("invalid boot epoch")
        recorded = boot_epoch.split(":") if isinstance(boot_epoch, str) else (boot_id, "")
        pairs = tuple(zip(recorded, _epoch_parts(), strict=True))
        if any(saved and not live for saved, live in pairs):
            raise ValueError("recorded boot identity is unreadable locally")
        if any(saved and saved != live for saved, live in pairs):
            return None
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        raise ValueError("invalid process id")
    if sys.platform in {"linux", "android"}:
        return _linux(pid)
    if sys.platform == "darwin":
        return _darwin(pid)
    if sys.platform == "win32":
        return _windows(pid)
    raise OSError("unsupported process inspection platform")


def _epoch_parts() -> tuple[str, str]:
    # Copied from hermes-agent v1.0.2 gateway/drain_control.py:132-139; changes: keep components separate.
    boot = first = ""
    with suppress(OSError):
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    with suppress(OSError, IndexError):
        first = Path("/proc/1/stat").read_bytes().rsplit(b")", 1)[1].split()[19].decode("ascii")
    return boot, first
