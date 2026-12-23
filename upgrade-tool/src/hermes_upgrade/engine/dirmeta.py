"""The metadata of an empty directory ``HomeView.rmdir`` removes, captured so rollback recreates it.

Coordinator ruling DP1b (third desktop fix round): rollback recreates a removed directory with the
metadata the engine can capture - mode, access and modification times, owner and group where this
process may set them, extended attributes (``os.listxattr``/``os.getxattr`` where supported) and on
Windows the DACL (``winacl``) and the settable file attributes. A directory carrying metadata the
engine cannot capture losslessly is not removed (``capture`` returns the reason; the view records a
notice before the commit intent, the publication leaves it in place).

Bound (DESIGN.md section 4.6): the inode number, the change time and the creation (birth) time of a
recreated directory are new; no process can set them. Not captured, hence a refusal: on POSIX an
owner or group this process cannot give back, an extended attribute outside ``user.*`` and the POSIX
ACLs (``system.posix_acl_*``) unless the process is root, BSD/macOS system flags unless root, and on
macOS any extended attribute or extended ACL (``os.listxattr`` does not exist there; both are only
detected). On Windows an owner other than the one a new directory gets, a named data stream, and a
file attribute other than read-only, hidden, system, archive and not-content-indexed. Linux inode
flags (``chattr``) are neither captured nor detected.
"""

import errno
import os
import stat
import sys
from pathlib import Path
from typing import Any

from hermes_upgrade.engine import winacl

type Record = dict[str, Any]

# Namespaces the owner of a directory may set (Linux xattr(7)); root may set any it can read.
_OWNER_XATTRS = ('user.',)
_OWNER_ACLS = ('system.posix_acl_access', 'system.posix_acl_default')
_UNSUPPORTED = {errno.ENOTSUP, errno.EOPNOTSUPP, getattr(errno, 'ENODATA', errno.ENOENT)}
# BSD/macOS st_flags: the low half is the owner's (UF_*), the high half needs root (SF_*).
_SF_SETTABLE = 0xFFFF0000
# Windows file attributes (winnt.h).
_READONLY, _HIDDEN, _SYSTEM, _DIRECTORY, _ARCHIVE, _NORMAL, _NOT_INDEXED = (
    0x1, 0x2, 0x4, 0x10, 0x20, 0x80, 0x2000)
_SETTABLE = _READONLY | _HIDDEN | _SYSTEM | _ARCHIVE | _NOT_INDEXED


def _ids() -> tuple[int, set[int]]:
    """This process's effective user and every group it may give a directory it owns."""
    return os.geteuid(), {os.getegid(), *os.getgroups()}


def _root() -> bool:
    return os.name != 'nt' and _ids()[0] == 0


def _settable_xattr(name: str) -> bool:
    return _root() or name.startswith(_OWNER_XATTRS) or name in _OWNER_ACLS


def _xattrs(path: Path) -> tuple[dict[str, str] | None, str | None]:
    """Every extended attribute as hex, or the reason it cannot be captured."""
    if not hasattr(os, 'listxattr'):
        if sys.platform == 'darwin' and _darwin_has_xattrs_or_acl(path) is not False:
            return None, 'extended attributes or ACL'
        return {}, None
    try:
        names = os.listxattr(path, follow_symlinks=False)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED:
            return {}, None
        return None, 'extended attributes'
    values = {}
    for name in sorted(names):
        if not _settable_xattr(name):
            return None, f'extended attribute namespace {name.split(".", 1)[0]!r}'
        try:
            values[name] = os.getxattr(path, name, follow_symlinks=False).hex()
        except OSError:
            return None, 'extended attributes'
    return values, None


def _darwin_has_xattrs_or_acl(path: Path) -> bool | None:  # pragma: no cover - macOS only
    """macOS: whether ``path`` has any extended attribute or an extended ACL (None: unknown)."""
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.listxattr.restype = ctypes.c_ssize_t
        libc.listxattr.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        size = libc.listxattr(os.fsencode(path), None, 0, 0x0001)  # XATTR_NOFOLLOW
        if size != 0:
            return None if size < 0 else True
        libc.acl_get_link_np.restype = ctypes.c_void_p
        libc.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
        acl = libc.acl_get_link_np(os.fsencode(path), 0x00000100)  # ACL_TYPE_EXTENDED
        if acl:
            libc.acl_free(ctypes.c_void_p(acl))
            return True
        return False if ctypes.get_errno() == errno.ENOENT else None
    except (OSError, AttributeError):
        return None


def capture(path: Path) -> tuple[Record | None, str | None]:
    """``(record, None)`` for an empty real directory, or ``(None, reason)`` when its metadata
    cannot be captured losslessly. Read-only."""
    st = path.lstat()
    record: Record = {'mode': stat.S_IMODE(st.st_mode), 'atime_ns': st.st_atime_ns,
                      'mtime_ns': st.st_mtime_ns}
    if os.name == 'nt':
        return _capture_windows(path, st, record)
    if not _root():
        uid, groups = _ids()
        if st.st_uid != uid:
            return None, 'owner'
        if st.st_gid not in groups:
            return None, 'group'
    record['uid'], record['gid'] = st.st_uid, st.st_gid
    flags = getattr(st, 'st_flags', 0)
    if flags:
        if not hasattr(os, 'chflags') or (flags & _SF_SETTABLE and not _root()):
            return None, 'file flags'
        record['flags'] = flags
    xattrs, reason = _xattrs(path)
    if xattrs is None:
        return None, reason
    if xattrs:
        record['xattrs'] = xattrs
    return record, None


def _capture_windows(path: Path, st: os.stat_result, record: Record) -> tuple[Record | None, str | None]:
    attributes = getattr(st, 'st_file_attributes', 0)
    if attributes & ~(_SETTABLE | _DIRECTORY):
        return None, 'file attributes'
    record['attributes'] = attributes & _SETTABLE
    native = windows()
    try:
        if native.owner(str(path)) != native.default_owner():
            return None, 'owner'
    except OSError:
        return None, 'owner'
    try:
        if native.has_streams(str(path)):
            return None, 'named data streams'
    except OSError:
        return None, 'named data streams'
    try:
        record['dacl'] = winacl.backend().read(str(path))
    except OSError:
        return None, 'access control list'
    return record, None


def restore(path: Path, record: Record) -> None:
    """Give the (re)created empty directory ``path`` the recorded metadata. Idempotent; a record of
    the previous round (mode and times only) restores those."""
    if os.name == 'nt':
        native = windows()
        if 'attributes' in record:
            native.set_attributes(str(path), record['attributes'])
        elif stat.S_IMODE(path.lstat().st_mode) != record['mode']:
            path.chmod(record['mode'])  # a record of the previous round: the read-only attribute
        os.utime(path, ns=(record['atime_ns'], record['mtime_ns']))
        if 'dacl' in record:
            acl = winacl.backend()
            if acl.read(str(path)) != record['dacl']:
                acl.write(str(path), record['dacl'])  # last: it may take this process's own access
        return
    st = path.lstat()
    if 'uid' in record and (st.st_uid, st.st_gid) != (record['uid'], record['gid']):
        os.chown(path, record['uid'] if st.st_uid != record['uid'] else -1, record['gid'],
                 follow_symlinks=False)
    if 'xattrs' in record or hasattr(os, 'listxattr'):
        wanted = {name: bytes.fromhex(value) for name, value in record.get('xattrs', {}).items()}
        _set_xattrs(path, wanted)
    if stat.S_IMODE(path.lstat().st_mode) != record['mode']:
        path.chmod(record['mode'])
    os.utime(path, ns=(record['atime_ns'], record['mtime_ns']), follow_symlinks=False)
    flags = record.get('flags', 0)
    if hasattr(os, 'chflags') and getattr(path.lstat(), 'st_flags', 0) != flags:
        os.chflags(path, flags, follow_symlinks=False)  # last: an immutable flag stops the rest


def _set_xattrs(path: Path, wanted: dict[str, bytes]) -> None:
    """Exactly the recorded attributes: set what differs, drop what a new directory inherited (a
    parent's default ACL) where the record has none and this process may drop it."""
    try:
        current = set(os.listxattr(path, follow_symlinks=False))
    except OSError as exc:
        if exc.errno in _UNSUPPORTED and not wanted:
            return
        raise
    for name in sorted(current - set(wanted)):
        if _settable_xattr(name):
            os.removexattr(path, name, follow_symlinks=False)
    for name, value in sorted(wanted.items()):
        if name not in current or os.getxattr(path, name, follow_symlinks=False) != value:
            os.setxattr(path, name, value, follow_symlinks=False)


class Native:
    """The Windows side the capture needs beyond the DACL; the base answers for other platforms."""

    def owner(self, path: str) -> str | None:
        return None

    def default_owner(self) -> str | None:
        return None

    def has_streams(self, path: str) -> bool:
        return False

    def set_attributes(self, path: str, attributes: int) -> None:
        raise OSError('Windows file attributes are not available on this platform')


class WindowsNative(Native):  # pragma: no cover - Windows only
    OWNER_SECURITY_INFORMATION = 0x1
    TOKEN_QUERY = 0x8
    TOKEN_OWNER = 4
    ERROR_HANDLE_EOF = 38
    # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED, ERROR_INVALID_PARAMETER: no streams on this volume.
    NO_STREAMS = frozenset({1, 50, 87})

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self.ctypes, self.wintypes = ctypes, wintypes
        w, p = wintypes, ctypes.POINTER
        a = self.advapi = ctypes.WinDLL('advapi32', use_last_error=True)
        k = self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        a.GetFileSecurityW.argtypes = [w.LPCWSTR, w.DWORD, w.LPVOID, w.DWORD, p(w.DWORD)]
        a.GetFileSecurityW.restype = w.BOOL
        a.GetSecurityDescriptorOwner.argtypes = [w.LPVOID, p(w.LPVOID), p(w.BOOL)]
        a.GetSecurityDescriptorOwner.restype = w.BOOL
        a.ConvertSidToStringSidW.argtypes = [w.LPVOID, p(w.LPWSTR)]
        a.ConvertSidToStringSidW.restype = w.BOOL
        a.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, p(w.HANDLE)]
        a.OpenProcessToken.restype = w.BOOL
        a.GetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD, p(w.DWORD)]
        a.GetTokenInformation.restype = w.BOOL
        k.GetCurrentProcess.restype = w.HANDLE
        k.CloseHandle.argtypes = [w.HANDLE]
        k.LocalFree.argtypes = [w.HLOCAL]
        k.LocalFree.restype = w.HLOCAL
        k.SetFileAttributesW.argtypes = [w.LPCWSTR, w.DWORD]
        k.SetFileAttributesW.restype = w.BOOL

        class StreamData(ctypes.Structure):
            _fields_ = [('size', ctypes.c_longlong), ('name', ctypes.c_wchar * (260 + 36))]

        self.StreamData = StreamData
        k.FindFirstStreamW.argtypes = [w.LPCWSTR, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k.FindFirstStreamW.restype = w.HANDLE
        k.FindClose.argtypes = [w.HANDLE]
        self._default: str | None = None

    def _fail(self, what: str, path: str = '') -> OSError:
        return OSError(self.ctypes.get_last_error(), f'{what} failed', path)

    def _sid(self, sid: object) -> str:
        c, w = self.ctypes, self.wintypes
        text = w.LPWSTR()
        if not self.advapi.ConvertSidToStringSidW(sid, c.byref(text)):
            raise self._fail('ConvertSidToStringSidW')
        try:
            return (text.value or '').upper()
        finally:
            self.kernel.LocalFree(c.cast(text, w.HLOCAL))

    def owner(self, path: str) -> str | None:
        c, w = self.ctypes, self.wintypes
        needed = w.DWORD(0)
        info = self.OWNER_SECURITY_INFORMATION
        self.advapi.GetFileSecurityW(path, info, None, 0, c.byref(needed))
        if not needed.value:
            raise self._fail('GetFileSecurityW', path)
        buffer = c.create_string_buffer(needed.value)
        if not self.advapi.GetFileSecurityW(path, info, buffer, needed, c.byref(needed)):
            raise self._fail('GetFileSecurityW', path)
        sid, defaulted = w.LPVOID(), w.BOOL()
        if not self.advapi.GetSecurityDescriptorOwner(buffer, c.byref(sid), c.byref(defaulted)):
            raise self._fail('GetSecurityDescriptorOwner', path)
        return self._sid(sid) if sid.value else None

    def default_owner(self) -> str | None:
        """The owner a directory this process creates gets: the token's default owner."""
        if self._default is None:
            c, w = self.ctypes, self.wintypes
            token = w.HANDLE()
            if not self.advapi.OpenProcessToken(self.kernel.GetCurrentProcess(), self.TOKEN_QUERY,
                                                c.byref(token)):
                raise self._fail('OpenProcessToken')
            try:
                needed = w.DWORD(0)
                self.advapi.GetTokenInformation(token, self.TOKEN_OWNER, None, 0, c.byref(needed))
                buffer = c.create_string_buffer(needed.value)
                if not self.advapi.GetTokenInformation(token, self.TOKEN_OWNER, buffer, needed,
                                                       c.byref(needed)):
                    raise self._fail('GetTokenInformation')
                self._default = self._sid(c.cast(buffer, c.POINTER(w.LPVOID)).contents)
            finally:
                self.kernel.CloseHandle(token)
        return self._default

    def has_streams(self, path: str) -> bool:
        """A directory has no unnamed data stream: any stream listed is a named one."""
        c = self.ctypes
        data = self.StreamData()
        handle = self.kernel.FindFirstStreamW(path, 0, c.byref(data), 0)  # FindStreamInfoStandard
        if handle in (None, -1, 2 ** (8 * c.sizeof(c.c_void_p)) - 1):
            code = c.get_last_error()
            if code == self.ERROR_HANDLE_EOF or code in self.NO_STREAMS:
                return False
            raise OSError(code, 'FindFirstStreamW failed', path)
        self.kernel.FindClose(handle)
        return True

    def set_attributes(self, path: str, attributes: int) -> None:
        current = os.lstat(path).st_file_attributes
        if current & _SETTABLE == attributes:
            return
        value = (current & ~_SETTABLE & ~_DIRECTORY) | attributes
        if not self.kernel.SetFileAttributesW(path, value or _NORMAL):
            raise self._fail('SetFileAttributesW', path)


_native: Native | None = None


def windows() -> Native:
    """The process's Windows helper; tests replace it with ``use``."""
    global _native
    if _native is None:
        _native = WindowsNative() if os.name == 'nt' else Native()
    return _native


def use(replacement: Native | None) -> None:
    global _native
    _native = replacement
