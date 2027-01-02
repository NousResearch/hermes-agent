"""Stdlib-only filesystem primitives PM needs before it can replace the caller's interpreter.

Boot-time dependency selection (``hermes_cli.runtime_state``) imports these, so nothing here
may import a dependency or another PM module.
"""
from __future__ import annotations

from contextlib import contextmanager, suppress
import errno
import hashlib
import ntpath
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
import random

_LOCK_POLL_SECONDS = 0.05
_CONTENDED_REPLACE_WINERRORS = frozenset({5, 32, 33})
_REPLACE_RETRY_DELAYS_S = (0.02, 0.04, 0.08, 0.1)


def is_junction(path: Path) -> bool:
    """Keep junctions opaque even before Python 3.12's Path.is_junction exists.

    A path that cannot be stat'ed is not a junction, matching ``os.path.isjunction``: callers
    probe slots that do not exist yet (a first plugin install) and must get False, not a crash.
    POSIX stat results carry no reparse tag, which lands in the same False.
    """
    if os.name != "nt":
        return False
    try:
        return path.lstat().st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
    except (OSError, AttributeError):
        return False


_VERBATIM = "\\\\?\\"
_VERBATIM_UNC = "\\\\?\\UNC\\"


def _long_form(text: str) -> str:
    if text.startswith(_VERBATIM):
        return text
    # Windows stops normalising a verbatim path, so it must already be absolute,
    # backslashed and free of `..` before the prefix goes on.
    text = ntpath.abspath(text)
    if text.startswith("\\\\"):
        return _VERBATIM_UNC + text[2:]
    return _VERBATIM + text


def long_root(path: Path) -> Path:
    """Spell a PM-owned root so Windows file calls beneath it are not cut at
    MAX_PATH when LongPathsEnabled is 0 (the default). Every path joined onto the
    result inherits the spelling; relative paths and digests are unchanged."""
    return Path(_long_form(os.fspath(path))) if os.name == "nt" else path


def native(path: str | os.PathLike[str]) -> str:
    """The ordinary spelling, for text that leaves PM's own file calls: argv, cwd,
    environment values, hashed identities, records and messages."""
    text = os.fspath(path)
    if text.startswith(_VERBATIM_UNC):
        return "\\\\" + text[len(_VERBATIM_UNC):]
    return text.removeprefix(_VERBATIM)


def lock_fd(fd: int, *, wait: bool, timeout: float | None = None) -> bool:
    """Take the byte lock; ``timeout`` bounds the retry loop (None waits forever, 0 tries once)."""
    deadline = None if timeout is None else time.monotonic() + timeout
    if os.name == "nt":
        import msvcrt
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return True
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
            if not wait or (deadline is not None and time.monotonic() >= deadline):
                return False
            time.sleep(_LOCK_POLL_SECONDS)
    else:
        import fcntl
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                pass
            if not wait or (deadline is not None and time.monotonic() >= deadline):
                return False
            time.sleep(_LOCK_POLL_SECONDS)


def unlock_fd(fd: int) -> None:
    """Release :func:`lock_fd`'s byte lock; best effort, since closing the descriptor releases it too."""
    with suppress(OSError):
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)


def lock_path(path: Path, *, timeout: float | None, create_dir: bool = False,
              read_only: bool = False) -> int | None:
    """Open *path* (created if missing), wait up to ``timeout`` for its byte lock and return the
    held descriptor; None when the wait expired. The caller closes the descriptor to release.

    A holder that removes the lock file unlinks it while still holding it (the install-state
    collector), so a waiter that opened the old file gets a lock on an inode no one else can
    reach while the next opener creates a fresh file: both would hold "the" lock. Once held,
    the descriptor must still be the file at *path*, else retry on the current one. Windows
    cannot unlink an open file, so the check is POSIX-only. ``create_dir`` re-creates the
    parent the remover may have taken with it. ``read_only`` locks an existing file this
    process may not write.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    flags = os.O_RDONLY if read_only else os.O_CREAT | os.O_RDWR
    while True:
        if create_dir:
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, flags, 0o600)
        except FileNotFoundError:
            # Only a parent removed between mkdir and open is worth another try; anything else
            # (a dangling symlink at *path*) fails the same way every time.
            if not create_dir or path.parent.is_dir():
                raise
            if deadline is not None and time.monotonic() >= deadline:
                return None
            continue
        try:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not lock_fd(fd, wait=True, timeout=remaining):
                os.close(fd)
                return None
            if lock_matches_path(fd, path):
                return fd
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        if deadline is not None and time.monotonic() >= deadline:
            return None


def lock_matches_path(fd: int, path: Path) -> bool:
    """Does a new opener still see our locked file? Windows prevents unlinking an open lock."""
    if os.name == "nt":
        return True
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except FileNotFoundError:
        return False


#: Opening a lock for writing fails this way where this process may only read it: a read-only
#: mount, or a sandbox that grants write access to the new lock directory alone.
_READ_ONLY_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _lock_old_path(path: Path, timeout: float | None) -> int | None:
    """:func:`lock_path` on a lock's old location; -1 when this process cannot open it at all.

    A file it may only read is still locked through a read-only descriptor: an older process
    outside a sandbox that mounts the install read-only locks that same file. Only opening it
    may fail quietly; an error while taking its lock reaches the caller.
    """
    try:
        return lock_path(path, timeout=timeout, create_dir=True)
    except OSError as exc:
        if exc.errno not in _READ_ONLY_ERRNOS:
            raise
    try:
        os.close(os.open(path, os.O_RDONLY))
    except OSError:
        return -1
    try:
        return lock_path(path, timeout=timeout, read_only=True)
    except FileNotFoundError:  # an older collector removed it since: nothing left to hold
        return -1


@contextmanager
def moved_lock(old: Path, new: Path, *, timeout: float | None):
    """Hold the lock at *new*, and first the one at *old* it moved from; yields whether both are
    held (False when the wait expired, and then neither is).

    Processes started on a release from before the move lock only *old*. Taking it too keeps
    them and this process on one mutex, and taking it first keeps the order fixed.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    held: list[int] = []
    try:
        fd = _lock_old_path(old, timeout)
        if fd is not None:
            if fd >= 0:
                held.append(fd)
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            fd = lock_path(new, timeout=remaining, create_dir=True)
            if fd is not None:
                held.append(fd)
            else:
                while held:
                    os.close(held.pop())
        yield fd is not None
    finally:
        for fd in reversed(held):
            os.close(fd)


def read_bytes_or_none(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def file_digest(path: Path) -> str | None:
    data = read_bytes_or_none(path)
    return hashlib.sha256(data).hexdigest() if data is not None else None


def _is_contended_replace(exc: OSError) -> bool:
    return os.name == "nt" and getattr(exc, "winerror", None) in _CONTENDED_REPLACE_WINERRORS


def _publish_bytes(temporary: str, path: Path, data: bytes) -> None:
    for delay in (0.0, *_REPLACE_RETRY_DELAYS_S):
        if delay:
            time.sleep(delay * (0.5 + random.random()))
        try:
            os.replace(temporary, path)
            return
        except OSError as exc:
            if not _is_contended_replace(exc):
                raise

    # Windows readers commonly deny replacement. Preserve the target inode as a
    # last resort so readers can release it without losing the update.
    fd = os.open(path, os.O_WRONLY | getattr(os, "O_BINARY", 0))
    try:
        written = 0
        while written < len(data):
            written += os.write(fd, data[written:])
        os.ftruncate(fd, len(data))
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_write_bytes(path: Path, data: bytes) -> None:
    """Replace ``path`` atomically and fsync file and directory so a crash keeps old or new bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".publish-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_bytes(temporary, path, data)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def keep_side_copy(path: Path, opened: os.stat_result, text: str, *, suffix: str) -> None:
    """Keep *text*, read from *path* when its file was *opened*, beside it under *suffix*.

    The copy belongs in the caller's own store, so a directory of another account, or a *path*
    that is another account's link, gets none. Every step is relative to one directory descriptor:
    the directory whose owner was checked is the one written to, and *path* must still be the
    opened file there. The copy is a new file with at most the original's permissions, renamed
    into place, so a link at its name is replaced and the link's target stays as it was.
    """
    target = path.with_suffix(suffix)
    if not hasattr(os, "geteuid"):  # Windows: no numeric owners or directory descriptors
        target.write_text(text, encoding="utf-8")
        return
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        caller = os.geteuid()
        entry = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        if (os.fstat(directory).st_uid != caller
                or (stat.S_ISLNK(entry.st_mode) and entry.st_uid != caller)
                or not os.path.samestat(opened, os.stat(path.name, dir_fd=directory))):
            return
        temporary = f".publish-{os.urandom(4).hex()}"  # the scratch name pm/uninstall.py recognizes
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     opened.st_mode & 0o666, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(text)
            os.replace(temporary, target.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=directory)
    finally:
        os.close(directory)


def inherit_parent_acl(path: Path, *, staging: bool = False) -> bool:
    """Windows: give a tree just moved into place the access rules of its new parent.

    ``tempfile`` folders on Python >= 3.13 carry a private, protected DACL (SYSTEM, Administrators,
    OWNER RIGHTS) and ``os.replace`` moves a staged tree with the DACL it had, so a plugin staged
    that way keeps none of ``plugins/``'s entries: not the user's own, not the sandbox groups'. A
    gateway running elevated (a Windows service) then writes ``__pycache__`` owned by Administrators
    that the same user's non-elevated processes can neither read nor delete. An empty, unprotected
    DACL makes the root inherit from its parent, and Windows propagates that down the tree in place
    of the entries the children inherited from the staging folder. Explicit entries are kept.

    What the parent passes down may still leave the user without a usable tree: a grant of the
    parent folder only, or one that reaches subfolders but no file. So the kernel decides, without
    writing into the tree: the descriptor a file two levels down would get (where every staged
    executable sits; ``CreatePrivateObjectSecurityEx`` with this process as creator) is
    access-checked for read+execute with this user's token stripped of Administrators, as the
    user's non-elevated processes run. A ``staging`` folder must also let this process create
    entries in it and in a folder inside it. Only when either is denied does the root get one explicit inheritable entry for
    the user, with the access that token has on the parent folder itself: never more than the
    parent gave the user, and no other account's access changes.

    Best effort, never raises: a volume without ACLs (FAT, some shares) keeps what it had. Returns
    whether the DACL was applied; always False off Windows.
    """
    if os.name != "nt":
        return False
    api = _AclApi()
    if not api.set_dacl(path, []):
        return False
    user = api.token_user_sid()
    mask = api.access_owed(Path(path), staging=staging) if user is not None else None
    return api.set_dacl(path, [_allow_ace(user, mask)]) if mask else True


def denies_standard_user(path: Path) -> bool:
    """Windows: whether *path*'s own access rules stop this user's non-elevated processes from reading
    and running the file, or listing and entering the folder. False off Windows and whenever the
    kernel cannot be asked."""
    if os.name != "nt":
        return False
    api = _AclApi()
    token = api.standard_user_token()
    if token is None:
        return False
    try:
        descriptor = api._descriptor(path)
        needed = _FOLDER_LIST_ENTER if path.is_dir() else _FILE_READ_EXECUTE
        granted = None if descriptor is None else api._check(descriptor, token, needed)
        return granted is not None and granted & needed != needed
    finally:
        api.kernel32.CloseHandle(token)


def let_user_run(path: Path, folder: Path) -> bool:
    """Windows: let this user's non-elevated processes read and run the file *path*.

    For a file still in its private staging folder, about to be moved into *folder*: there this
    process may always change its rules, which *folder*'s own entries need not allow. Adds one entry
    for the user, never with write access; it includes delete when they have that on *folder*, so
    that a later non-elevated update can replace the file. Adds none when *folder* shuts them out.
    Never raises; returns whether the entry was added, always False off Windows.
    """
    if os.name != "nt":
        return False
    api = _AclApi()
    user, token = api.token_user_sid(), api.standard_user_token()
    if token is None:
        return False
    try:
        descriptor = api._descriptor(folder)
        mask = None if descriptor is None else api._check(descriptor, token, _MAXIMUM_ALLOWED)
    finally:
        api.kernel32.CloseHandle(token)
    if user is None or mask is None or mask & _FOLDER_LIST_ENTER != _FOLDER_LIST_ENTER:
        return False
    return api.set_dacl(path, [_allow_ace(user, _FILE_READ_EXECUTE | mask & _DELETE)])


_ACCESS_ALLOWED = 0
_OBJECT_INHERIT, _CONTAINER_INHERIT = 0x01, 0x02
_FILE_READ_EXECUTE = 0x001200A9  # FILE_GENERIC_READ | FILE_GENERIC_EXECUTE
_FOLDER_LIST_ENTER = 0x00000021  # FILE_LIST_DIRECTORY | FILE_TRAVERSE
_DELETE = 0x00010000
_MAXIMUM_ALLOWED = 0x02000000
_FILE_ADD_ENTRIES = 0x00000006  # FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY
_FILE_GENERIC_MAPPING = (0x00120089, 0x00120116, 0x001200A0, 0x001F01FF)  # read, write, execute, all


class _AclApi:
    """The advapi32 calls ``inherit_parent_acl`` makes, with their ctypes signatures."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self.ctypes, handle, dword = ctypes, wintypes.HANDLE, wintypes.DWORD
        self.advapi = advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        self.kernel32 = kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi.SetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, dword, ctypes.c_void_p,
                                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        advapi.SetNamedSecurityInfoW.restype = dword
        advapi.OpenProcessToken.argtypes = [handle, dword, ctypes.POINTER(handle)]
        advapi.GetTokenInformation.argtypes = [handle, ctypes.c_int, ctypes.c_void_p, dword, ctypes.POINTER(dword)]
        advapi.GetLengthSid.argtypes = [ctypes.c_void_p]
        advapi.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
        advapi.CreateRestrictedToken.argtypes = [handle, dword, dword, ctypes.c_void_p, dword, ctypes.c_void_p,
                                                 dword, ctypes.c_void_p, ctypes.POINTER(handle)]
        advapi.DuplicateToken.argtypes = [handle, ctypes.c_int, ctypes.POINTER(handle)]
        advapi.GetFileSecurityW.argtypes = [wintypes.LPCWSTR, dword, ctypes.c_void_p, dword, ctypes.POINTER(dword)]
        advapi.AccessCheck.argtypes = [ctypes.c_void_p, handle, dword, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.POINTER(dword), ctypes.POINTER(dword), ctypes.POINTER(wintypes.BOOL)]
        advapi.CreatePrivateObjectSecurityEx.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                                         ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                                         wintypes.BOOL, wintypes.ULONG, handle, ctypes.c_void_p]
        advapi.DestroyPrivateObjectSecurity.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        kernel32.GetCurrentProcess.restype = handle
        kernel32.CloseHandle.argtypes = [handle]
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]

    def set_dacl(self, path: Path, aces: list[bytes]) -> bool:
        """Replace *path*'s DACL with *aces*, unprotected so the parent's inheritable entries apply too."""
        se_file_object, dacl, unprotected_dacl = 1, 0x00000004, 0x20000000
        acl = self.ctypes.create_string_buffer(_acl_bytes(aces))
        return self.advapi.SetNamedSecurityInfoW(os.fspath(path), se_file_object, dacl | unprotected_dacl,
                                                 None, None, acl, None) == 0

    def _process_token(self, access: int):
        from ctypes import wintypes

        token = wintypes.HANDLE()
        if not self.advapi.OpenProcessToken(self.kernel32.GetCurrentProcess(), access, self.ctypes.byref(token)):
            return None
        return token

    def token_user_sid(self) -> bytes | None:
        from ctypes import wintypes

        token = self._process_token(0x0008)  # TOKEN_QUERY
        if token is None:
            return None
        try:
            buffer, needed = self.ctypes.create_string_buffer(256), wintypes.DWORD()  # TOKEN_USER; a SID is <= 68 bytes
            if not self.advapi.GetTokenInformation(token, 1, buffer, 256, self.ctypes.byref(needed)):  # TokenUser
                return None
            sid = self.ctypes.cast(buffer, self.ctypes.POINTER(self.ctypes.c_void_p))[0]
            return self.ctypes.string_at(sid, self.advapi.GetLengthSid(sid))
        finally:
            self.kernel32.CloseHandle(token)

    def standard_user_token(self):
        """An impersonation token of the user as their non-elevated processes run: the one Windows
        linked to this process when it was elevated, else a copy of its own token with
        BUILTIN\\Administrators deny-only and no privilege but SeChangeNotify."""
        from ctypes import wintypes

        ctypes = self.ctypes

        class SidAndAttributes(ctypes.Structure):
            _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

        token = self._process_token(0x0002 | 0x0008)  # TOKEN_DUPLICATE | TOKEN_QUERY
        if token is None:
            return None
        admins, restricted, impersonation = ctypes.c_void_p(), wintypes.HANDLE(), wintypes.HANDLE()
        try:
            # UAC also filters groups such as Domain Admins and Backup Operators; only this token knows which.
            if linked := self._linked_limited_token(token):
                return linked
            if not self.advapi.ConvertStringSidToSidW("S-1-5-32-544", ctypes.byref(admins)):
                return None
            disable = (SidAndAttributes * 1)(SidAndAttributes(admins, 0))
            if not self.advapi.CreateRestrictedToken(token, 0x1, 1, disable, 0, None, 0, None,  # DISABLE_MAX_PRIVILEGE
                                                     ctypes.byref(restricted)):
                return None
            if not self.advapi.DuplicateToken(restricted, 2, ctypes.byref(impersonation)):  # SecurityImpersonation
                return None
            return impersonation
        finally:
            for handle in (token, restricted):
                if handle:
                    self.kernel32.CloseHandle(handle)
            if admins:
                self.kernel32.LocalFree(admins)

    def _linked_limited_token(self, token):
        """The non-elevated half of a UAC-split *token*; None when it is not the elevated half."""
        from ctypes import wintypes

        ctypes, size = self.ctypes, wintypes.DWORD()
        kind, linked, impersonation = wintypes.DWORD(), wintypes.HANDLE(), wintypes.HANDLE()
        if not self.advapi.GetTokenInformation(token, 18, ctypes.byref(kind), 4, ctypes.byref(size)):  # ElevationType
            return None
        if kind.value != 2 or not self.advapi.GetTokenInformation(  # TokenElevationTypeFull; TokenLinkedToken
                token, 19, ctypes.byref(linked), ctypes.sizeof(linked), ctypes.byref(size)):
            return None
        try:
            if not self.advapi.DuplicateToken(linked, 1, ctypes.byref(impersonation)):  # SecurityIdentification
                return None
            return impersonation
        finally:
            self.kernel32.CloseHandle(linked)

    def _descriptor(self, path: Path):
        """*path*'s owner, group and DACL as a self-relative descriptor buffer; None when unreadable."""
        from ctypes import wintypes

        ctypes, info, needed = self.ctypes, 0x1 | 0x2 | 0x4, wintypes.DWORD()  # OWNER | GROUP | DACL
        self.advapi.GetFileSecurityW(os.fspath(path), info, None, 0, ctypes.byref(needed))
        descriptor = ctypes.create_string_buffer(max(needed.value, 1))
        if not self.advapi.GetFileSecurityW(os.fspath(path), info, descriptor, needed, ctypes.byref(needed)):
            return None
        return descriptor

    def _check(self, descriptor, token, desired: int) -> int | None:
        """The access *descriptor* grants *token* for *desired* (0 when denied); None when it cannot tell."""
        from ctypes import wintypes

        ctypes = self.ctypes
        mapping = (wintypes.DWORD * 4)(*_FILE_GENERIC_MAPPING)
        privileges, privileges_size = ctypes.create_string_buffer(1024), wintypes.DWORD(1024)
        mask, status = wintypes.DWORD(), wintypes.BOOL()
        if not self.advapi.AccessCheck(descriptor, token, desired, mapping, privileges, ctypes.byref(privileges_size),
                                       ctypes.byref(mask), ctypes.byref(status)):
            return None
        return mask.value if status.value else 0

    def _tree_usable(self, root_descriptor, creator, standard, *, staging: bool) -> bool | None:
        """Whether *standard* may read and run a file two levels below a folder with *root_descriptor*, and
        (``staging``) *creator* may add entries to it and to a folder inside it. The descriptors below are
        computed as the kernel would for objects *creator* makes there (inheritance, else its default
        DACL), so nothing is written. None when the kernel cannot be asked."""
        from ctypes import wintypes

        ctypes = self.ctypes
        mapping = (wintypes.DWORD * 4)(*_FILE_GENERIC_MAPPING)
        flags = 0x01 | 0x08 | 0x10  # SEF_DACL_AUTO_INHERIT | SEF_AVOID_PRIVILEGE_CHECK | SEF_AVOID_OWNER_CHECK
        folder, file = ctypes.c_void_p(), ctypes.c_void_p()
        try:
            if not self.advapi.CreatePrivateObjectSecurityEx(root_descriptor, None, ctypes.byref(folder), None, True,
                                                             flags, creator, mapping):
                return None
            if not self.advapi.CreatePrivateObjectSecurityEx(folder, None, ctypes.byref(file), None, False,
                                                             flags, creator, mapping):
                return None
            # An entry staged here writes its own files one folder down (``tree/``, ``fetch-*``),
            # where a grant that stops at the first level no longer reaches.
            checks = [(file, standard, _FILE_READ_EXECUTE)]
            if staging:
                checks += [(root_descriptor, creator, _FILE_ADD_ENTRIES), (folder, creator, _FILE_ADD_ENTRIES)]
            for descriptor, token, desired in checks:
                granted = self._check(descriptor, token, desired)
                if granted is None:
                    return None
                if (granted & desired) != desired:
                    return False
            return True
        finally:
            for descriptor in (file, folder):
                if descriptor:
                    self.advapi.DestroyPrivateObjectSecurity(ctypes.byref(descriptor))

    def _own_impersonation_token(self):
        from ctypes import wintypes

        token, impersonation = self._process_token(0x0002 | 0x0008), wintypes.HANDLE()  # DUPLICATE | QUERY
        if token is None:
            return None
        try:
            if not self.advapi.DuplicateToken(token, 2, self.ctypes.byref(impersonation)):  # SecurityImpersonation
                return None
            return impersonation
        finally:
            self.kernel32.CloseHandle(token)

    def access_owed(self, root: Path, *, staging: bool) -> int | None:
        """The access mask *root* must grant its user explicitly, or None when what it inherits suffices
        (or the kernel cannot be asked)."""
        tokens = [self.standard_user_token(), self._own_impersonation_token()]
        try:
            standard, own = tokens
            descriptor = self._descriptor(root)
            if standard is None or own is None or descriptor is None:
                return None
            if self._tree_usable(descriptor, own, standard, staging=staging) is not False:
                return None
            parent = self._descriptor(root.parent)
            on_parent = None if parent is None else self._check(parent, standard, _MAXIMUM_ALLOWED)
            return None if on_parent is None else on_parent | _FILE_READ_EXECUTE
        finally:
            for token in tokens:
                if token:
                    self.kernel32.CloseHandle(token)


def _allow_ace(sid: bytes, mask: int) -> bytes:
    header = bytes((_ACCESS_ALLOWED, _OBJECT_INHERIT | _CONTAINER_INHERIT)) + (8 + len(sid)).to_bytes(2, "little")
    return header + (mask & 0xFFFFFFFF).to_bytes(4, "little") + sid


def _acl_bytes(aces: list[bytes]) -> bytes:
    body = b"".join(aces)
    # ACL header: AclRevision=ACL_REVISION, Sbz1, AclSize, AceCount, Sbz2.
    return bytes((2, 0)) + (8 + len(body)).to_bytes(2, "little") + len(aces).to_bytes(2, "little") + b"\0\0" + body


#: A handle still open inside the tree. Windows reports antivirus and indexer scans of freshly
#: written files this way (WinError 5 and 32 both surface as EACCES) and they clear in moments;
#: a missing source or an occupied destination never does, so those raise at once.
_HELD_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EBUSY})
_HELD_RETRY_DELAYS = (0.1, 0.2, 0.4, 0.8, 1.6)


def retry_held(operation):
    """Run a rename-like mutation, riding out a transient Windows hold (~3s) before raising."""
    for delay in (*_HELD_RETRY_DELAYS, None):
        try:
            return operation()
        except OSError as error:
            if delay is None or error.errno not in _HELD_ERRNOS:
                raise
            time.sleep(delay)


def remove_tree(path: Path) -> None:
    """``shutil.rmtree`` that clears a Windows read-only attribute and retries that one unlink.

    Windows refuses to unlink read-only files (PortableGit ships ``etc/hosts`` read-only), and no
    retry clears that bit. Every other failure, and every POSIX failure, raises as plain rmtree
    would: a POSIX permission error is about the parent directory, and chmodding the path there
    would follow a symlink out of the tree. Lives here, not in ``hermes_cli``: PM installs run
    before the rest of the tree exists (the Docker toolchain stage copies only ``pm/``).
    """
    def _retry_writable(func, failed, error):
        error = error[1] if isinstance(error, tuple) else error
        if os.name != "nt" or func not in (os.unlink, os.rmdir) or not isinstance(error, PermissionError):
            raise error
        # Windows >= 3.13 chmod follows links; the attribute to clear is the link's own.
        os.chmod(failed, stat.S_IWRITE, **({"follow_symlinks": False} if os.chmod in os.supports_follow_symlinks else {}))
        func(failed)

    handler = {"onexc": _retry_writable} if sys.version_info >= (3, 12) else {"onerror": _retry_writable}
    shutil.rmtree(long_root(path), **handler)
