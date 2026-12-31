"""Conservative path selection and identity checks for Windows text pages."""

import ntpath
import os
import re
import stat
import sys
from functools import cache
from typing import BinaryIO

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

from terminal_backends.hosted_scope import hosted_scope
from terminal_backends.local import LocalEnvironment, msys_drive_to_windows

_DRIVE_PATH = re.compile(r"[A-Za-z]:\\")
_BASH_DRIVE = re.compile(r"/[A-Za-z](?:/|$)")
_UNSAFE_NAME = re.compile(r'[\x00-\x1f<>:"|?*]')
_DOS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.IGNORECASE)


def _absolute_drive(path: str) -> str:
    # /cygdrive and /mnt are supported by the higher-level local workspace
    # resolver. A raw Git Bash path here may refer to a different shell mount.
    if _BASH_DRIVE.match(path):
        path = msys_drive_to_windows(path)
    path = path.replace("/", "\\")
    return path if _DRIVE_PATH.match(path) else ""


def _ordinary_name(part: str) -> bool:
    return (not part.endswith((".", " ")) and not _UNSAFE_NAME.search(part)
            and not _DOS_DEVICE.fullmatch(part.split(".", 1)[0].rstrip(" ")))


def _local_regular_stat(path: str) -> os.stat_result | None:
    """Leave reparse points, inaccessible entries and non-files to the shell."""
    current = path[:3]
    result = None
    try:
        for part in path[3:].split("\\"):
            current = ntpath.join(current, part)
            result = os.lstat(current)
            if getattr(result, "st_file_attributes", stat.FILE_ATTRIBUTE_REPARSE_POINT) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return None
    except OSError:
        return None
    return result if result is not None and stat.S_ISREG(result.st_mode) else None


def local_page_target(env: object, cwd: str, path: str) -> tuple[str, os.stat_result] | None:
    """Select only an ordinary drive file on the unrestricted local backend."""
    if type(env) is not LocalEnvironment or hosted_scope() is not None:
        return None
    cwd = _absolute_drive(cwd)
    if not cwd:
        return None
    full = _absolute_drive(path)
    if not full:
        drive, rest = ntpath.splitdrive(path)
        if drive or not rest or rest.startswith(("/", "\\", "~")):
            return None
        full = ntpath.join(cwd, rest.replace("/", "\\"))
    parts = full[3:].split("\\")
    # A trailing separator or /. demands a directory in Bash; never turn
    # it into an eligible spelling for a regular file.
    if not parts[-1] or parts[-1] == ".":
        return None
    parts = [part for part in parts if part and part != "."]
    if not all(_ordinary_name(part) for part in parts) or not os.path.isdir(cwd):
        return None
    full = full[:3] + "\\".join(parts)
    # Leave long-path/manifest-dependent resolution with the existing transport.
    if len(full.encode("utf-16-le", "surrogatepass")) >= 520:
        return None
    info = _local_regular_stat(full)
    return (full, info) if info is not None and info.st_ino else None


@cache
def _read_api():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


def _shared_read_fd(path: str, flags: int) -> int:
    kernel = _read_api()
    # GENERIC_READ / SHARE_{READ,WRITE,DELETE} / OPEN_EXISTING /
    # OPEN_REPARSE_POINT. Do not follow a last-component link swapped in after lstat.
    handle = kernel.CreateFileW(path, 0x80000000, 0x7, None, 3, 0x00200000, None)
    if handle in (None, 0, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, flags | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(handle)
        raise


def open_page(path: str) -> BinaryIO:
    """Allow concurrent writers to unlink or replace an open Windows read target."""
    return open(path, "rb", opener=_shared_read_fd)


def page_fingerprint(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """Compare only stats from the same API: Windows ctime can differ by API."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def same_open_file(entry: os.stat_result, handle: os.stat_result) -> bool:
    return bool(entry.st_ino and os.path.samestat(entry, handle)
                and (entry.st_size, entry.st_mtime_ns) == (handle.st_size, handle.st_mtime_ns))


def page_is_stable(path: str, entry: os.stat_result, handle: os.stat_result,
                   handle_after: os.stat_result) -> bool:
    if page_fingerprint(handle) != page_fingerprint(handle_after):
        return False
    current = _local_regular_stat(path)
    return current is not None and page_fingerprint(current) == page_fingerprint(entry)
