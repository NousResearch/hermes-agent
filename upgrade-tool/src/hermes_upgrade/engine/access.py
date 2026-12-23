"""Would an original filesystem operation be allowed to this process? (Read-only; no probe writes.)

A pass that reproduces a release which catches a failed rename, mkdir, rmdir or in-place write needs
to know, before anything is journaled, whether the release's own operation on the ORIGINAL entry
would succeed. The tool's private stage is never evidence: it is always writable.

POSIX: ``os.access`` with the effective ids (it consults ACLs and the superuser), plus the sticky
directory rule. Windows: the entry is opened with exactly the access the operation needs
(``CreateFileW``) under a copy of the token without the backup/restore privileges, so the DACL, the
read-only attribute and the integrity level decide as they decide for the release. A sharing
violation or any other failure is unknown (``None``).
"""

import ctypes
import errno
import os
import stat
from pathlib import Path
from typing import Literal

type Need = Literal['write', 'attach', 'detach']

_DELETE = 0x00010000
_FILE_WRITE_DATA = 0x0002
_FILE_ADD_FILE = 0x0002
_FILE_ADD_SUBDIRECTORY = 0x0004
_SHARE_ALL = 0x7
_OPEN_EXISTING = 3
_BACKUP_SEMANTICS = 0x02000000
_OPEN_REPARSE_POINT = 0x00200000
_ACCESS_DENIED = (5, 19)  # ERROR_ACCESS_DENIED, ERROR_WRITE_PROTECT


class _Luid(ctypes.Structure):
    _fields_ = (('low', ctypes.c_uint32), ('high', ctypes.c_int32))


def _without_backup_privileges(kernel, advapi):
    """An impersonation copy of the process token with SeBackup/SeRestore disabled: with them
    enabled (an elevated session), an open with backup semantics bypasses the DACL and the read-only
    attribute, which the release's own rename/mkdir/write never do. None when not established."""
    from ctypes import wintypes as w

    class Privileges(ctypes.Structure):
        _fields_ = (('count', w.DWORD), ('luid', _Luid), ('attributes', w.DWORD))

    token, dup = w.HANDLE(), w.HANDLE()
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), 0x0002 | 0x0008, ctypes.byref(token)):
        return None
    try:
        # TOKEN_QUERY | TOKEN_IMPERSONATE | TOKEN_ADJUST_PRIVILEGES; SecurityImpersonation, TokenImpersonation
        if not advapi.DuplicateTokenEx(token, 0x0008 | 0x0004 | 0x0020, None, 2, 2, ctypes.byref(dup)):
            return None
    finally:
        kernel.CloseHandle(token)
    for name in ('SeBackupPrivilege', 'SeRestorePrivilege'):
        tp = Privileges(1, _Luid(), 0)  # attributes 0: disabled
        if advapi.LookupPrivilegeValueW(None, name, ctypes.byref(tp.luid)):
            advapi.AdjustTokenPrivileges(dup, False, ctypes.byref(tp), 0, None, None)
    return dup


def _windows(path: Path, need: Need) -> bool | None:
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    advapi = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel.CreateFileW.restype = w.HANDLE
    kernel.CreateFileW.argtypes = (w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE)
    kernel.CloseHandle.argtypes = (w.HANDLE,)
    kernel.GetCurrentProcess.restype = w.HANDLE
    advapi.OpenProcessToken.argtypes = (w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE))
    advapi.DuplicateTokenEx.argtypes = (w.HANDLE, w.DWORD, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(w.HANDLE))
    advapi.LookupPrivilegeValueW.argtypes = (w.LPCWSTR, w.LPCWSTR, ctypes.POINTER(_Luid))
    advapi.AdjustTokenPrivileges.argtypes = (w.HANDLE, w.BOOL, ctypes.c_void_p, w.DWORD, ctypes.c_void_p,
                                             ctypes.c_void_p)
    advapi.SetThreadToken.argtypes = (ctypes.c_void_p, w.HANDLE)
    masks = {'write': _FILE_WRITE_DATA, 'attach': _FILE_ADD_FILE | _FILE_ADD_SUBDIRECTORY, 'detach': _DELETE}
    mask = masks[need]
    flags = _BACKUP_SEMANTICS | (_OPEN_REPARSE_POINT if need == 'detach' else 0)
    token = _without_backup_privileges(kernel, advapi)
    if token is None or not advapi.SetThreadToken(None, token):
        if token is not None:
            kernel.CloseHandle(token)
        return None
    try:
        handle = kernel.CreateFileW(str(path), mask, _SHARE_ALL, None, _OPEN_EXISTING, flags, None)
        error = ctypes.get_last_error()
    finally:
        advapi.RevertToSelf()
        kernel.CloseHandle(token)
    if handle in (None, w.HANDLE(-1).value):
        return False if error in _ACCESS_DENIED else None
    kernel.CloseHandle(handle)
    return True


def _posix(path: Path, mode: int) -> bool:
    return os.access(path, mode, effective_ids=os.access in os.supports_effective_ids)


def allowed(path: Path, need: Need, *, windows: bool | None = None) -> bool | None:
    """``write``: open the existing file for writing in place (no replacement). ``attach``: add an
    entry to the existing directory ``path``. ``detach``: unlink or rename the entry ``path`` itself
    out of its parent (a moved directory that changes parent also needs write on itself on POSIX;
    the caller asks ``attach`` on it for that). ``None``: not established."""
    windows = os.name == 'nt' if windows is None else windows
    try:
        if windows:
            return _windows(path, need)
        if need == 'write':
            return path.is_file() and _posix(path, os.W_OK)
        if need == 'attach':
            return path.is_dir() and _posix(path, os.W_OK | os.X_OK)
        parent = path.parent
        st, parent_st = path.lstat(), parent.stat()
        if not _posix(parent, os.W_OK | os.X_OK):
            return False
        # A sticky directory: only the owner of the entry or of the directory (or root).
        return not (parent_st.st_mode & stat.S_ISVTX and os.geteuid() not in (0, st.st_uid, parent_st.st_uid))
    except FileNotFoundError:
        return None
    except OSError as exc:
        return False if exc.errno in (errno.EACCES, errno.EPERM) else None
