"""Windows delete-sharing binary reader so native file reads never block concurrent renames/deletes."""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    _KERNEL32.CreateFileW.restype = wintypes.HANDLE
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
    _INVALID_HANDLE = ctypes.c_void_p(-1).value


def open_native_read(path: str):
    """Open *path* for binary reading with Windows read/write/delete sharing enabled."""
    if sys.platform != "win32":
        return open(path, "rb")
    handle = _KERNEL32.CreateFileW(path, 0x80000000, 0x7, None, 3, 0x80, None)
    if handle in (None, 0, _INVALID_HANDLE):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY)
    except OSError:
        _KERNEL32.CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "rb")
    except OSError:
        os.close(fd)
        raise
