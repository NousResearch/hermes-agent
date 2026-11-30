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

_LOCK_POLL_SECONDS = 0.05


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
            if os.name == "nt" or _same_file(fd, path):
                return fd
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        if deadline is not None and time.monotonic() >= deadline:
            return None


def _same_file(fd: int, path: Path) -> bool:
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


def durable_write_bytes(path: Path, data: bytes) -> None:
    """Replace ``path`` atomically and fsync file and directory so a crash keeps old or new bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".publish-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def inherit_parent_acl(path: Path) -> bool:
    """Windows: give a tree just moved into place the access rules of its new parent.

    ``tempfile`` folders on Python >= 3.13 carry a private, protected DACL (SYSTEM, Administrators,
    OWNER RIGHTS) and ``os.replace`` moves a staged tree with the DACL it had, so a plugin staged
    that way keeps none of ``plugins/``'s entries: not the user's own, not the sandbox groups'. A
    gateway running elevated (a Windows service) then writes ``__pycache__`` owned by Administrators
    that the same user's non-elevated processes can neither read nor delete. An empty, unprotected
    DACL makes the root inherit from its parent, and Windows propagates that down the tree in place
    of the entries the children inherited from the staging folder. Explicit entries are kept.

    A parent that grants the token's user "this folder only" (an explicit entry that no subfolder
    past its children inherits), or that passes nothing down at all (an empty DACL inheriting
    nothing denies everyone, the installer included), would leave that user locked out of the tree
    it just wrote. Only then the root also gets one explicit inheritable full-control entry for the
    token's user; no other account's access is widened.

    Best effort, never raises: a volume without ACLs (FAT, some shares) keeps what it had. Returns
    whether the DACL was applied; always False off Windows.
    """
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p,
                                             ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                             ctypes.POINTER(ctypes.c_void_p)]
    advapi.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi.SetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p,
                                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    advapi.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    se_file_object, dacl, unprotected_dacl = 1, 0x00000004, 0x20000000
    parent_dacl, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
    if advapi.GetNamedSecurityInfoW(os.fspath(Path(path).parent), se_file_object, dacl, None, None,
                                    ctypes.byref(parent_dacl), None, ctypes.byref(descriptor)) != 0:
        return False
    try:
        if not parent_dacl.value:  # a NULL DACL grants everyone and passes nothing down
            return False
        size = int.from_bytes(ctypes.string_at(parent_dacl.value + 2, 2), "little")
        parent = ctypes.string_at(parent_dacl.value, size)
    finally:
        kernel32.LocalFree(descriptor)
    user = _token_user_sid(advapi, kernel32)
    owed = user is not None and _user_entry_owed(parent, user)
    acl = ctypes.create_string_buffer(_acl_bytes([_full_control_ace(user)] if owed else []))
    return advapi.SetNamedSecurityInfoW(os.fspath(path), se_file_object, dacl | unprotected_dacl,
                                        None, None, acl, None) == 0


_ACCESS_ALLOWED = 0
_OBJECT_INHERIT, _CONTAINER_INHERIT, _NO_PROPAGATE, _INHERIT_ONLY = 0x01, 0x02, 0x04, 0x08
_FILE_ALL_ACCESS = 0x001F01FF


def _user_entry_owed(acl: bytes, user: bytes) -> bool:
    """Whether a raw parent ACL passes no allow entry down at all, or grants *user* the folder
    itself without passing *user* any entry its subfolders below the children inherit."""
    passes_down = user_passed = user_folder_only = False
    offset = 8  # sizeof(ACL)
    for _ in range(int.from_bytes(acl[4:6], "little")):
        kind, flags, size = acl[offset], acl[offset + 1], int.from_bytes(acl[offset + 2:offset + 4], "little")
        ace, offset = acl[offset:offset + size], offset + size
        if kind != _ACCESS_ALLOWED:
            continue
        is_user = ace[8:] == user  # ACCESS_ALLOWED_ACE: header, mask, SID
        if flags & _CONTAINER_INHERIT and not flags & _NO_PROPAGATE:
            passes_down, user_passed = True, user_passed or is_user
        elif not flags & _INHERIT_ONLY:
            user_folder_only = user_folder_only or is_user
    return not passes_down or (user_folder_only and not user_passed)


def _token_user_sid(advapi, kernel32) -> bytes | None:
    import ctypes
    from ctypes import wintypes

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD)]
    advapi.GetLengthSid.argtypes = [ctypes.c_void_p]
    token, needed = wintypes.HANDLE(), wintypes.DWORD()
    if not advapi.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
        return None
    try:
        buffer = ctypes.create_string_buffer(256)  # TOKEN_USER: a SID is at most 68 bytes
        if not advapi.GetTokenInformation(token, 1, buffer, ctypes.sizeof(buffer), ctypes.byref(needed)):  # TokenUser
            return None
        sid = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
        return ctypes.string_at(sid, advapi.GetLengthSid(sid))
    finally:
        kernel32.CloseHandle(token)


def _full_control_ace(sid: bytes) -> bytes:
    header = bytes((_ACCESS_ALLOWED, _OBJECT_INHERIT | _CONTAINER_INHERIT)) + (8 + len(sid)).to_bytes(2, "little")
    return header + _FILE_ALL_ACCESS.to_bytes(4, "little") + sid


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
