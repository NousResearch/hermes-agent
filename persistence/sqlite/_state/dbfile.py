"""state.db file-level health helpers.

Header probes (application_id / zeroed-file detection), deleted-WAL-sidecar
holder scans, quarantine of zeroed databases, ``collect_state_db_stats`` and
holder-process classification.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from persistence.sqlite._state.holders import canonical_sqlite_path, read_only_db_uri
from persistence.sqlite._state.common import (
    FTS_REBUILD_DEFERRAL_KEY, path_is_under, stat_db_file_identity as _stat_db_file_identity
)
from persistence.sqlite._state.lockguard import own_descriptors
from sqlite_support import is_zeroed_sqlite_file

# Tests pin the "hermes_state" logger name.
logger = logging.getLogger("hermes_state")


def _prepare_connection_retirement():
    """Bind a non-finalizing reference before opening a writable SQLite handle.

    A Python container is cleared during interpreter shutdown. An unmatched
    CPython C reference keeps the exact connection alive through that cleanup,
    so SQLite cannot checkpoint its lost WAL generation from a finalizer. This
    deliberately retains the connection and its descriptors until process exit;
    it does not make already-unlinked WAL data durable after the last fd closes.
    """
    message = (
        "Writable SessionDB on a Python without sqlite3 setconfig (< 3.12) requires CPython with "
        "ctypes support to retain a quarantined SQLite connection through interpreter shutdown."
    )
    if sys.implementation.name != "cpython":
        raise RuntimeError(message)
    try:
        import ctypes

        # A private function object avoids changing another caller's signature.
        retain = ctypes.pythonapi["Py_IncRef"]
        retain.argtypes = (ctypes.py_object,)
        retain.restype = None
    except (ImportError, AttributeError, OSError) as exc:
        raise RuntimeError(message) from exc
    return retain


# _read_sqlite_application_id runs on EVERY write (_raise_if_db_replaced) against the LIVE
# state.db.  A bare open()/read()/close() there is the howtocorrupt §2.2 bug: close() cancels
# every POSIX advisory lock this process holds on the file, dropping the writer's WAL-mode DMS
# shared lock (see hermes_cli/sqlite_safe_read.py) so another process can treat this writer as
# dead and rerun WAL-index recovery underneath it.  So the probe preads through a per-path fd
# cached for the life of the process (opening never cancels locks).  When the path is re-pointed
# at a new inode (the very replacement this probe detects) the stale fd is RETIRED, never closed
# — closing it would cancel the live connection's locks.  Replacements are rare and halt writes.
# close_all_under (persistence.sqlite._registry) closes a home's probes, but only once no other
# descriptor in the process is open on the inode: the only lock-safe time to close.
_HEADER_PROBE_LOCK = threading.Lock()
# close_header_probe_if_unchanged runs while _live_lock is held (offline_file_access), and a
# collection can finalize an unclosed SessionDB inside _pread_db_range (which holds this lock),
# so the release must never wait unbounded here or the two locks deadlock for good. 100 ms is far
# more than any normal critical section needs (copy a dict / one open+preead) yet still breaks the
# cycle in the rare contend-with-GC case; this path is unserve / delete / restore, never a hot path.
_HEADER_PROBE_LOCK_TIMEOUT = 0.1
_HEADER_PROBE_FDS: dict[str, tuple[int, int, int]] = {}  # key -> (fd, dev, ino)
_RETIRED_HEADER_PROBE_FDS: list[int] = []  # intentionally never closed
_FTS_TABLE_NAMES = ("messages_fts", "messages_fts_trigram")


def _is_operator_store_link(link: Path, link_st: os.stat_result) -> bool:
    """A ``state.db`` symlink this user owns, to an existing file this user owns.

    A dangling link is refused: SQLite would create the store wherever it points, such as an
    unmounted volume's mount point (symlinked home directories follow the same rule). A link or
    target owned by anyone else is refused as planted (#109857).
    """
    try:
        target_st = os.stat(link)
    except OSError:
        return False
    uid = os.geteuid()
    return link_st.st_uid == uid and target_st.st_uid == uid


def refuse_planted_state_db_link(path: Path) -> None:
    """Raise ``ELOOP`` when ``path`` is a symlink other than the operator's own store link.

    For openers that canonicalize the path before ``SessionDB`` sees it (the registry), so the
    link is judged before ``resolve()`` hides it.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode) and not _is_operator_store_link(path, st):
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))


def _chmod_pinned_inode(path: Path, mode: int) -> None:
    """Tighten ``path`` without following a link swapped in after the lstat().

    A bare chmod(2) on the path re-resolves the name, so a replacement symlink
    racing between validation and chmod could change the mode of an unrelated
    target (#109857). On Linux the validated inode is pinned with an O_PATH
    descriptor and reached through ``/proc/self/fd/<fd>``; an O_PATH descriptor
    holds no POSIX locks, so closing it stays lock-neutral for live SQLite
    connections. Platforms without O_PATH (macOS/BSD) use the no-follow chmod,
    which applies to the link itself, never to a swapped-in target.
    """
    if hasattr(os, "O_PATH"):
        # O_PATH|O_NOFOLLOW pins a swapped-in symlink itself instead of failing.
        fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            st_mode = os.fstat(fd).st_mode
            if stat.S_ISLNK(st_mode):
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
            if not stat.S_ISREG(st_mode):
                return
            try:
                os.chmod(f"/proc/self/fd/{fd}", mode)
            except FileNotFoundError:
                # No /proc (minimal chroot/sandbox): leave the mode as is rather
                # than fall back to a pathname chmod that could follow a swap.
                logger.debug("state db: /proc unavailable; not tightening %s", path)
        finally:
            os.close(fd)
    else:
        os.chmod(path, mode, follow_symlinks=False)


def _pread_db_range(db_path: Path, offset: int, length: int) -> Optional[bytes]:
    """Lock-safe raw read of a possibly-live SQLite database: POSIX preads from a cached,
    never-closed fd (rebound when the path names a new inode); Windows reads plainly, since
    advisory-lock cancellation is a POSIX-only hazard."""
    from persistence.sqlite._state.repair import _IS_WINDOWS
    if _IS_WINDOWS:
        with contextlib.suppress(OSError), db_path.open("rb") as handle:
            handle.seek(offset)
            return handle.read(length)
        return None
    key = str(db_path)
    try:
        st = os.stat(db_path)
    except OSError:
        return None
    with _HEADER_PROBE_LOCK:
        cached = _HEADER_PROBE_FDS.get(key)
        if cached is not None and (cached[1], cached[2]) != (st.st_dev, st.st_ino):
            # Path re-pointed at a new file. Retire (never close) the old fd.
            _RETIRED_HEADER_PROBE_FDS.append(_HEADER_PROBE_FDS.pop(key)[0])
            cached = None
        if cached is None:
            try:
                fd = os.open(db_path, os.O_RDONLY)
            except OSError:
                return None
            try:
                fst = os.fstat(fd)
            except OSError:
                _RETIRED_HEADER_PROBE_FDS.append(fd)
                return None
            cached = _HEADER_PROBE_FDS[key] = (fd, fst.st_dev, fst.st_ino)
        with contextlib.suppress(OSError):
            return os.pread(cached[0], length, offset)
    return None


def header_probes_under(root: Path) -> dict[str, tuple[int, int, int]]:
    """Snapshot of the cached probes at or under *root*: key -> (fd, dev, ino)."""
    with _HEADER_PROBE_LOCK:
        entries = dict(_HEADER_PROBE_FDS)
    return {key: entry for key, entry in entries.items() if path_is_under(Path(key), root)}


def inodes_with_other_descriptors(identities: set[tuple[int, int]]) -> Optional[set[tuple[int, int]]]:
    """Which of *identities* (``(st_dev, st_ino)``) have a non-probe descriptor open in this
    process; None when the fd table is unreadable (callers then close nothing). Probes are left
    out: they hold no locks, so two spellings of one path must not pin each other. The probe lock
    is taken only to copy the probe fds, never across the scan, and never unbounded: callers run
    this while ``offline_file_access`` holds ``_live_lock``, and a writer holding the probe lock in
    ``_pread_db_range`` may be waiting on ``_live_lock`` behind a collection that finalizes an
    unclosed ``SessionDB``. On timeout this returns None, so the caller closes nothing."""
    if not _HEADER_PROBE_LOCK.acquire(timeout=_HEADER_PROBE_LOCK_TIMEOUT):
        logger.debug(
            "header-probe scan skipped: probe lock busy for %.2fs, closing nothing",
            _HEADER_PROBE_LOCK_TIMEOUT)
        return None
    try:
        probe_fds = {entry[0] for entry in _HEADER_PROBE_FDS.values()}
        probe_fds.update(_RETIRED_HEADER_PROBE_FDS)  # retired probes hold no locks either
    finally:
        _HEADER_PROBE_LOCK.release()
    descriptors = own_descriptors()
    if descriptors is None:
        return None
    return {ident for fd, ident in descriptors if fd not in probe_fds and ident in identities}


def close_header_probe_if_unchanged(key: str, expected: tuple[int, int, int]) -> bool:
    """False, and the fd stays, when the entry changed since the caller checked it, or when the
    probe lock cannot be taken within ``_HEADER_PROBE_LOCK_TIMEOUT`` seconds.

    This runs while ``offline_file_access`` holds ``_live_lock``; waiting unbounded for the probe
    lock here can deadlock against a collection that finalizes an unclosed ``SessionDB`` inside
    ``_pread_db_range`` (probe lock held, finalizer needs ``_live_lock``). On timeout the entry is
    left alone and the sweep simply keeps the probe for another round."""
    if not _HEADER_PROBE_LOCK.acquire(timeout=_HEADER_PROBE_LOCK_TIMEOUT):
        logger.debug(
            "header probe of %s kept: probe lock busy for %.2fs, the next sweep retries",
            key, _HEADER_PROBE_LOCK_TIMEOUT)
        return False
    try:
        if _HEADER_PROBE_FDS.get(key) != expected:
            return False
        del _HEADER_PROBE_FDS[key]
        with contextlib.suppress(OSError):
            os.close(expected[0])
    finally:
        _HEADER_PROBE_LOCK.release()
    return True


def _pread_db_header(db_path: Path, length: int) -> Optional[bytes]:
    """Lock-safe raw header read of a possibly-live SQLite database (see :func:`_pread_db_range`)."""
    return _pread_db_range(db_path, 0, length)


def _read_sqlite_application_id(db_path: Path) -> Optional[int]:
    """application_id from the SQLite header, via the lock-safe :func:`_pread_db_header`."""
    from persistence.sqlite._state.errors import _STATE_DB_APPLICATION_ID_OFFSET
    end = _STATE_DB_APPLICATION_ID_OFFSET + 4
    header = _pread_db_header(db_path, end)
    if header is None or len(header) < end or header[:16] != b"SQLite format 3\x00":
        return None
    return int(struct.unpack(">I", header[_STATE_DB_APPLICATION_ID_OFFSET:end])[0])


def _stat_sqlite_sidecar_identity(db_path: Path) -> dict[str, tuple]:
    """Snapshot ``(st_dev, st_ino)`` for existing WAL/SHM sidecars."""
    base = os.fspath(db_path)
    idents = {suffix: _stat_db_file_identity(Path(base + suffix)) for suffix in ("-wal", "-shm")}
    return {suffix: ident for suffix, ident in idents.items() if ident is not None}


def _watched_sqlite_sidecar_paths(db_path) -> dict[str, str]:
    """Map each sidecar's canonical (/proc-comparable) form to its literal, still-named path,
    so a canonical match can be re-``stat``'d for identity rather than trusted as text."""
    literal_base = os.path.abspath(os.fspath(db_path))
    literal = (literal_base + "-wal", literal_base + "-shm")
    watched = {canonical_sqlite_path(path): path for path in literal}
    # /proc reports the kernel-resolved dentry, so the watched canonicals must also resolve
    # symlinks -- with abspath alone a symlinked HERMES_HOME makes every deleted sidecar
    # invisible to the scan. Both spellings are watched: the fully resolved path, which is
    # where current SQLite places -wal/-shm when the database file itself is a symlink, and
    # the realpath'd parent with the literal basename, which is where they land when SQLite
    # names the sidecars after the path it was opened through.
    resolved_bases = (
        os.path.join(os.path.realpath(os.path.dirname(literal_base)),
                     os.path.basename(literal_base)),
        os.path.realpath(literal_base),
    )
    for base in resolved_bases:
        for suffix in ("-wal", "-shm"):
            watched.setdefault(canonical_sqlite_path(base + suffix), base + suffix)
    return watched


def _identity_is_truly_unlinked(identity: tuple[int, int], watched_path: str) -> bool:
    """The shared verdict: does ``(st_dev, st_ino)`` name a generation the watched path no longer
    holds?  See :func:`_fd_is_truly_unlinked` for why the test is identity and never link count."""
    try:
        watched_stat = os.stat(watched_path)
    except OSError:
        return True
    return identity != (watched_stat.st_dev, watched_stat.st_ino)


def _fd_is_truly_unlinked(fd_path: str, watched_path: str) -> bool:
    """Confirm a `` (deleted)`` /proc fd target really names an orphaned generation, not the
    CURRENT watched sidecar.

    The suffix alone is not proof: on OpenZFS a live, still-linked file whose dentry was
    unhashed is reported as deleted while it is still the very same inode the watched path
    names. Conversely ``st_nlink == 0`` is not proof of the opposite — a stale generation can
    keep a surviving hard link (a backup, an operator copy) after the watched path itself is
    removed or replaced, leaving ``st_nlink >= 1`` on a truly orphaned inode. So compare
    identity, not link count: only an exact ``(st_dev, st_ino)`` match between the fd and the
    CURRENT watched path proves they are the same live file. A mismatch, or a watched path
    that cannot be stat'd at all, means the fd holds a generation the watched path no longer
    names — the guard keeps failing closed."""
    try:
        fd_stat = os.stat(fd_path)
    except OSError as exc:
        # ENOENT: the descriptor was closed after /proc was read. ESRCH: the whole
        # process exited mid-scan. Neither can keep a retired generation alive, so
        # do not turn this scan race into a refusal (mirrors holders).
        if exc.errno in (errno.ENOENT, errno.ESRCH):
            return False
        return True
    return _identity_is_truly_unlinked((fd_stat.st_dev, fd_stat.st_ino), watched_path)


def _iter_proc_fd_targets():
    """Yield ``(pid, readlink target, fd path)`` for every readable ``/proc/<pid>/fd`` entry."""
    for pid_str in os.listdir("/proc"):
        if not pid_str.isdigit():
            continue
        fd_dir = f"/proc/{pid_str}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue  # process gone or not ours
        for fd in fds:
            with contextlib.suppress(OSError):
                fd_path = f"{fd_dir}/{fd}"
                yield int(pid_str), os.readlink(fd_path), fd_path


# ── macOS fd enumeration (libproc) ──────────────────────────────────────────────────────────────
#
# macOS has no ``/proc`` and never reports a `` (deleted)`` suffix, but libproc can still describe
# ANOTHER process's descriptors: ``proc_listpids`` names the processes, ``proc_pidinfo
# (PROC_PIDLISTFDS)`` lists one process's fds, and ``proc_pidfdinfo(PROC_PIDFDVNODEPATHINFO)``
# returns, for a vnode fd, its ``(st_dev, st_ino)`` together with the vnode's last pathname.  Both
# survive unlink (the path keeps its last name, ``st_nlink`` drops to 0), for same-user processes
# without elevation — which is the darwin counterpart of the Linux readlink leg, and the reason
# ``psutil.Process.open_files()`` cannot stand in for it (it hides unlinked descriptors).  The
# identity judgement is shared (:func:`_identity_is_truly_unlinked`); only its source differs.
_DARWIN_ALL_PIDS = 1
_DARWIN_PIDLISTFDS = 1
_DARWIN_PIDFDVNODEPATHINFO = 2
_DARWIN_PROC_FD_INFO_SIZE = 8  # struct proc_fdinfo { int32 proc_fd; uint32 proc_fdtype; }
_DARWIN_FD_RECORD_SIZE = 1200  # PROC_PIDFDVNODEPATHINFO_SIZE
# Field offsets inside that 1200-byte record.  libproc does not lay the header's structs out
# verbatim (it pads ``vnode_info`` and sizes the record to 1200, not to ``sizeof``'s 1192), so
# these are pinned against live descriptors rather than derived from <libproc.h>.  ``vst_dev`` /
# ``vst_ino`` are the same two fields the Linux leg compares; the path is the vnode's last
# pathname, resolved by the kernel (``/private/var/...`` where the caller opened ``/var/...``).
_DARWIN_FD_DEV_OFFSET = 24
_DARWIN_FD_INO_OFFSET = 32
_DARWIN_FD_PATH_OFFSET = 176
_DARWIN_LIBPROC = None

# Wall-clock budget for one darwin holder-scan pass (#113187). A single
# proc_pidfdinfo call can block uninterruptibly in the kernel (a process stuck
# in uninterruptible I/O on a dead network share), so no per-iteration check
# can bound it: the whole pass runs in a daemon thread and is abandoned on
# expiry, failing open per the guard's contract. A timed-out worker cannot
# be interrupted, so the next caller must not launch another libproc walk.
_DARWIN_FD_SCAN_TIMEOUT_SECONDS = 5.0
_DARWIN_FD_SCAN_LOCK = threading.Lock()
_DARWIN_FD_SCAN_FLIGHT: Optional[_DarwinFdScanFlight] = None
_DARWIN_FD_SCAN_NEXT_RETRY = 0.0
_DARWIN_FD_SCAN_RETRY_DELAY_SECONDS = 1.0
_DARWIN_SIDECAR_SUFFIXES = ("-wal", "-shm")


class _DarwinFdScanFlight:
    """One libproc walk shared by every caller that arrives while it runs."""

    def __init__(self) -> None:
        self.records: list[tuple[int, int, str, tuple[int, int]]] = []
        self.error: Optional[BaseException] = None
        self.done = threading.Event()
        self.expired = False  # a caller's budget ran out while this walk was still going
        self.skip_logged = False  # the first caller skipped because of this walk has warned
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            for pid, fd, target, identity in _iter_darwin_fd_targets():
                if target.casefold().endswith(_DARWIN_SIDECAR_SUFFIXES):
                    self.records.append((pid, fd, target, identity))
        except Exception as exc:  # handed to every waiting caller, which re-raises it
            logger.debug("deleted-WAL holder walk failed", exc_info=True)
            self.error = exc
        except BaseException as exc:  # never hand callers a partial walk as a full verdict
            self.error = exc
            raise
        finally:
            self.done.set()


def _reset_darwin_fd_scan_after_fork() -> None:
    # The walk thread does not exist in a forked child and the lock may have been held at fork.
    global _DARWIN_FD_SCAN_LOCK, _DARWIN_FD_SCAN_FLIGHT, _DARWIN_FD_SCAN_NEXT_RETRY
    _DARWIN_FD_SCAN_LOCK = threading.Lock()
    _DARWIN_FD_SCAN_FLIGHT = None
    _DARWIN_FD_SCAN_NEXT_RETRY = 0.0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_darwin_fd_scan_after_fork)


def _darwin_libproc():
    """libproc's fd-enumeration entry points, loaded once per process.

    macOS exports these from libSystem, so this process's own handle resolves them; a failure
    here propagates to the caller's ``except Exception`` and keeps the guard fail-open."""
    global _DARWIN_LIBPROC
    lib = _DARWIN_LIBPROC
    if lib is not None:
        return lib
    import ctypes

    lib = ctypes.CDLL(None, use_errno=True)
    lib.proc_listpids.restype = ctypes.c_int
    lib.proc_listpids.argtypes = (ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)
    lib.proc_pidinfo.restype = ctypes.c_int
    lib.proc_pidinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
    lib.proc_pidfdinfo.restype = ctypes.c_int
    lib.proc_pidfdinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
    _DARWIN_LIBPROC = lib
    return lib


def _darwin_all_pids(lib) -> list[int]:
    """Every pid ``proc_listpids`` will name (the kernel silently omits ones we may not inspect)."""
    import ctypes

    size = 4096 * 8
    while True:
        buffer = ctypes.create_string_buffer(size)
        used = lib.proc_listpids(_DARWIN_ALL_PIDS, 0, buffer, size)
        if used <= 0:
            return []
        if used < size:
            return [pid for pid in struct.unpack_from(f"<{used // 4}i", buffer.raw) if pid > 0]
        size *= 2


def _iter_darwin_fd_targets():
    """Yield ``(pid, fd, last pathname, (st_dev, st_ino))`` for every vnode fd libproc reports.

    The pathname and the identity both stay readable after the path is unlinked, which is what
    makes an orphaned WAL generation visible at all on macOS.  Processes that cannot be inspected
    (gone, or not ours) and descriptors that are not vnodes are skipped silently."""
    import ctypes

    lib = _darwin_libproc()
    for pid in _darwin_all_pids(lib):
        size = 4096
        while True:
            listing = ctypes.create_string_buffer(size)
            used = lib.proc_pidinfo(pid, _DARWIN_PIDLISTFDS, 0, listing, size)
            if used <= 0:
                break  # process gone, or not ours to inspect
            if used < size:
                break
            size *= 2
        else:
            continue
        for offset in range(0, used - _DARWIN_PROC_FD_INFO_SIZE + 1, _DARWIN_PROC_FD_INFO_SIZE):
            fd = struct.unpack_from("<i", listing.raw, offset)[0]
            vnode = _darwin_fd_vnode(lib, pid, fd)
            if vnode is not None:
                yield pid, fd, vnode[0], vnode[1]


def _darwin_fd_vnode(lib, pid: int, fd: int) -> Optional[tuple[str, tuple[int, int]]]:
    """``(last pathname, (st_dev, st_ino))`` of one vnode descriptor, or ``None`` when it is not one
    (closed, not a vnode, or the process is gone)."""
    import ctypes

    record = ctypes.create_string_buffer(_DARWIN_FD_RECORD_SIZE)
    if lib.proc_pidfdinfo(pid, fd, _DARWIN_PIDFDVNODEPATHINFO, record, _DARWIN_FD_RECORD_SIZE) <= 0:
        return None
    raw = record.raw
    identity = (struct.unpack_from("<I", raw, _DARWIN_FD_DEV_OFFSET)[0],
                struct.unpack_from("<Q", raw, _DARWIN_FD_INO_OFFSET)[0])
    target = raw[_DARWIN_FD_PATH_OFFSET:].split(b"\x00", 1)[0].decode("utf-8", "replace")
    return target, identity


def _iter_darwin_sidecar_holders(db_path) -> list[tuple[int, str]]:
    """The macOS leg of :func:`iter_deleted_sqlite_sidecar_holders`: libproc enumeration matched
    against the watched sidecar paths, judged by identity.

    The watched side is resolved with ``os.path.realpath`` because libproc reports the kernel's
    path for the vnode, while ``os.path.abspath`` does not resolve symlinks -- a textual compare
    of the two silently misses every sidecar under a symlinked prefix (on macOS ``/var`` itself)."""
    base = os.path.realpath(os.path.abspath(os.fspath(db_path)))
    # APFS/HFS+ are case-insensitive by default and libproc reports the pathname as the opener
    # spelled it; ``os.path.normcase`` is the identity on darwin, so fold case here.
    watched = {path.casefold(): path for path in (base + "-wal", base + "-shm")}

    # A kernel-blocked walk cannot be cancelled, so at most one runs per process. A caller that
    # arrives while a walk is in flight waits for that walk (up to its own budget) and judges its
    # own paths from the shared result. It fails open only when the budget runs out, while a walk
    # that already overran is still alive, or inside the short retry window after a timeout.
    global _DARWIN_FD_SCAN_FLIGHT, _DARWIN_FD_SCAN_NEXT_RETRY
    loud = True
    with _DARWIN_FD_SCAN_LOCK:
        flight = _DARWIN_FD_SCAN_FLIGHT
        if flight is not None and not flight.done.is_set():
            skip = "an earlier scan is still running past its budget" if flight.expired else None
        elif time.monotonic() < _DARWIN_FD_SCAN_NEXT_RETRY:
            skip = "a scan timed out moments ago"
        else:
            skip = None
            flight = _DarwinFdScanFlight()
            _DARWIN_FD_SCAN_FLIGHT = flight
            flight.thread.start()
        if skip is not None and flight is not None:
            loud = not flight.skip_logged
            flight.skip_logged = True
    if skip is not None:
        # One warning per walk; a walk stuck in the kernel would otherwise warn on every open.
        log = logger.warning if loud else logger.debug
        log("deleted-WAL holder scan skipped for %s: %s; continuing fail-open", db_path, skip)
        return []
    assert flight is not None  # every non-skip branch above holds a flight
    if not flight.done.wait(_DARWIN_FD_SCAN_TIMEOUT_SECONDS):
        with _DARWIN_FD_SCAN_LOCK:
            finished = flight.done.is_set()  # it may have ended between the wait and the lock
            if not finished:
                flight.expired = True
                _DARWIN_FD_SCAN_NEXT_RETRY = time.monotonic() + _DARWIN_FD_SCAN_RETRY_DELAY_SECONDS
        if not finished:
            logger.warning(
                "deleted-WAL holder scan timed out after %.1fs for %s; continuing fail-open",
                _DARWIN_FD_SCAN_TIMEOUT_SECONDS,
                db_path,
            )
            return []
    if flight.error is not None:
        raise flight.error
    holders: list[tuple[int, str]] = []
    for pid, fd, target, identity in flight.records:
        literal = watched.get(target.casefold())
        # The walk may have read this descriptor a while ago: a holder that has since closed its
        # last connection (SQLite then deletes the sidecars) must not read as a retired generation.
        if (literal is not None and _identity_is_truly_unlinked(identity, literal)
                and _darwin_fd_still_names(pid, fd, identity)):
            holders.append((pid, target))
    return holders


def _darwin_fd_still_names(pid: int, fd: int, identity: tuple[int, int]) -> bool:
    """Does ``pid`` still hold ``fd`` open on the vnode with this identity?"""
    vnode = _darwin_fd_vnode(_darwin_libproc(), pid, fd)
    return vnode is not None and vnode[1] == identity


def iter_deleted_sqlite_sidecar_holders(db_path) -> list[tuple[int, str]]:
    """Return processes holding an unlinked ``state.db-wal`` / ``-shm`` sidecar for *db_path*.

    Linux enumerates ``/proc/<pid>/fd`` (using the `` (deleted)`` suffix as a cheap pre-filter);
    macOS enumerates descriptors through libproc, because a retired generation there keeps its
    last pathname and no suffix marks it.  Either way the verdict is the same identity comparison:
    the fd must name a watched sidecar path while its ``(st_dev, st_ino)`` no longer matches what
    that path holds.  Windows returns ``[]`` -- it cannot unlink a held sidecar, so no retired
    generation can exist; any other platform returns ``[]`` as before.

    Includes this process: on the open/write refuse path the in-process writer holding the orphan
    inode must not mint a replacement WAL (``_foreign_state_db_holders`` skips this PID)."""
    if sys.platform == "win32":
        return []
    holders: list[tuple[int, str]] = []
    try:
        if sys.platform == "darwin":
            holders = _iter_darwin_sidecar_holders(db_path)
        elif sys.platform.startswith("linux"):
            watched = _watched_sqlite_sidecar_paths(db_path)
            for pid, target, fd_path in _iter_proc_fd_targets():
                canonical = canonical_sqlite_path(target)
                if (" (deleted)" in target and canonical in watched
                        and _fd_is_truly_unlinked(fd_path, watched[canonical])):
                    holders.append((pid, target))
    except Exception as exc:
        logger.debug("deleted-WAL holder scan failed for %s: %s", db_path, exc)
    return holders


def refuse_deleted_wal_generation(db_path) -> None:
    """Raise if any process holds a deleted WAL/SHM generation for *db_path*; called
    *before* ``sqlite3.connect`` so a second opener cannot mint a replacement WAL inode."""
    from persistence.sqlite._state.errors import _DELETED_WAL_GENERATION_MSG, DeletedWalGenerationError
    if not iter_deleted_sqlite_sidecar_holders(db_path):
        return
    logger.error(_DELETED_WAL_GENERATION_MSG)
    raise DeletedWalGenerationError(_DELETED_WAL_GENERATION_MSG)


# ── Retired WAL generation capture ──────────────────────────────────────────────────────────────
#
# When a writer's -wal/-shm generation is deleted or replaced underneath it, the frames committed only in
# that WAL survive exactly as long as this process keeps the unlinked inode open. The quarantine (#105670)
# stops them from being checkpointed under wrong page numbers, but the canonical remediation -- "stop the
# writers, then reopen" -- lets the kernel drop the inode with them. So the exact generation is captured
# durably first: located by the recorded (st_dev, st_ino) among this process's OWN descriptors (never by
# pathname, so a sibling's deleted WAL or a newer sidecar minted at the same path cannot be mistaken for
# it), read with pread (no descriptor is closed, moved or truncated) and written with fsync.

RETIRED_GENERATION_DIR_SUFFIX = ".retired-wal-"
RETIRED_GENERATION_MANIFEST = "manifest.json"
RETIRED_GENERATION_MANIFEST_VERSION = 1
# Up to this size the main image is copied whole, so the artifact is a self-contained state.db + -wal
# pair that `hermes sessions recover --source <dir>/state.db` can open. Above it only the 100-byte
# header is kept (the manifest says so): unlike the WAL inode, the main file survives process exit at
# its path, and a multi-GB copy inside a shutdown path is a worse failure than a header-only artifact.
RETIRED_GENERATION_MAIN_IMAGE_MAX_BYTES = 512 * 1024 * 1024
_CAPTURE_CHUNK_BYTES = 8 * 1024 * 1024
_SQLITE_HEADER_BYTES = 100


class RetiredGenerationCaptureError(RuntimeError):
    """The retired WAL generation could not be captured durably; nothing was mutated."""


def _fsync_path(path: Path) -> None:
    """fsync a file or directory we own. Never used on the live database: opening and closing a
    descriptor on a file SQLite has locked would cancel this process's POSIX advisory locks."""
    from persistence.sqlite._state.repair import _IS_WINDOWS
    if _IS_WINDOWS:
        return  # directories cannot be opened; file writes fsync their own handle
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _own_descriptor_for_identity(identity) -> Optional[int]:
    """This process's open descriptor for the inode ``(st_dev, st_ino)``, or None.

    Exact-generation qualified: pathnames are never consulted. The descriptor stays owned by
    SQLite; callers only pread from it."""
    if not identity:
        return None
    wanted = tuple(identity)
    return next((fd for fd, ident in own_descriptors() or () if ident == wanted), None)


def _copy_range(read: Callable[[int, int], Optional[bytes]], dest: Path, *, size: int) -> dict[str, Any]:
    """Stream ``size`` bytes via ``read(offset, length)`` into ``dest`` (temp file, fsync, rename).

    A short read raises ``RetiredGenerationCaptureError``: a truncated copy with a valid-looking
    manifest would let the caller settle the handle while the unlinked inode still dies at exit."""
    digest = hashlib.sha256()
    part = dest.with_name(dest.name + ".part")
    offset = 0
    try:
        with open(part, "wb") as out:
            while offset < size:
                chunk = read(offset, min(_CAPTURE_CHUNK_BYTES, size - offset))
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                offset += len(chunk)
            out.flush()
            os.fsync(out.fileno())
    except Exception:
        part.unlink(missing_ok=True)
        raise
    if offset != size:
        part.unlink(missing_ok=True)
        raise RetiredGenerationCaptureError(
            f"short read copying {dest.name}: {offset} of {size} bytes — the retired generation "
            "is NOT fully captured; the handle stays open for a retry"
        )
    os.replace(part, dest)
    return {"file": dest.name, "bytes": offset, "sha256": digest.hexdigest()}


def _copy_descriptor(fd: int, dest: Path, *, size: int) -> dict[str, Any]:
    """pread ``fd`` (a descriptor SQLite owns; never closed here) into ``dest``."""
    return _copy_range(lambda offset, length: os.pread(fd, length, offset), dest, size=size)


def _copy_main_image(db_path: Path, dest: Path, *, size: int) -> dict[str, Any]:
    """Copy the live main file through the lock-safe cached descriptor (see ``_pread_db_range``)."""
    return _copy_range(lambda offset, length: _pread_db_range(db_path, offset, length), dest, size=size)


def _parse_sqlite_header(header: bytes) -> dict[str, Any]:
    if len(header) < _SQLITE_HEADER_BYTES or header[:16] != b"SQLite format 3\x00":
        return {"valid": False}
    raw_page_size = struct.unpack(">H", header[16:18])[0]
    from persistence.sqlite._state.errors import _STATE_DB_APPLICATION_ID_OFFSET
    fields = {"change_counter": 24, "page_count": 28, "user_version": 60,
              "application_id": _STATE_DB_APPLICATION_ID_OFFSET, "version_valid_for": 92}
    parsed = {name: struct.unpack(">I", header[off:off + 4])[0] for name, off in fields.items()}
    return {"valid": True, "page_size": 65536 if raw_page_size == 1 else raw_page_size, **parsed}


def capture_retired_wal_generation(
    db_path, *, sidecar_identity: dict[str, tuple], trigger: str,
) -> Path:
    """Durably capture the lost WAL generation this process still holds open; return the artifact dir.

    The artifact sits next to the database as ``<name>.retired-wal-<utc ts>-<pid>/`` and holds the
    retired ``<name>-wal`` (and ``-shm`` when still ours), the main image (or its header past the size
    cap) and ``manifest.json`` with identities, sizes, digests and the sidecar generation found at the
    path at capture time. Nothing is merged: whether those frames belong on top of the main file is
    the operator's decision. Raises :class:`RetiredGenerationCaptureError` when the exact generation
    cannot be located or written; no descriptor is ever closed, moved or truncated.
    """
    db_path = Path(db_path)
    wal_identity = tuple(sidecar_identity.get("-wal") or ())
    if not wal_identity:
        raise RetiredGenerationCaptureError(
            f"no recorded WAL generation identity for {db_path}; refusing to guess it by pathname")
    wal_fd = _own_descriptor_for_identity(wal_identity)
    if wal_fd is None:
        raise RetiredGenerationCaptureError(
            f"this process no longer holds the retired WAL inode {wal_identity} of {db_path}")
    try:
        wal_size = os.fstat(wal_fd).st_size
    except OSError as exc:
        raise RetiredGenerationCaptureError(f"cannot stat the retired WAL of {db_path}: {exc}") from exc

    stem = f"{db_path.name}{RETIRED_GENERATION_DIR_SUFFIX}{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.getpid()}"
    final = db_path.with_name(stem)
    n = 0
    while final.exists() or final.with_name(final.name + ".partial").exists():
        n += 1
        final = db_path.with_name(f"{stem}-{n}")
    staging = final.with_name(final.name + ".partial")
    try:
        staging.mkdir(parents=True, exist_ok=False)
        manifest: dict[str, Any] = {
            "version": RETIRED_GENERATION_MANIFEST_VERSION,
            "database": str(db_path),
            "trigger": trigger,
            "pid": os.getpid(),
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "sqlite": sqlite3.sqlite_version,
            "wal": {"identity": list(wal_identity),
                    **_copy_descriptor(wal_fd, staging / (db_path.name + "-wal"), size=wal_size)},
            "shm": None,
            # The generation living at the path when we captured: a newer writer's, if one was minted.
            "path_generation_at_capture": {
                suffix: list(ident) for suffix, ident in _stat_sqlite_sidecar_identity(db_path).items()},
            "note": ("Frames in the captured WAL were committed by the retired generation. Whether they "
                     "belong on top of the main file now at the path is an operator decision; inspect "
                     "the copied image with `hermes sessions recover --inspect-only` first."),
        }
        shm_identity = tuple(sidecar_identity.get("-shm") or ())
        shm_fd = _own_descriptor_for_identity(shm_identity) if shm_identity else None
        if shm_fd is not None:
            with contextlib.suppress(OSError):  # SQLite rebuilds the index; the WAL is what matters
                manifest["shm"] = {"identity": list(shm_identity), **_copy_descriptor(
                    shm_fd, staging / (db_path.name + "-shm"), size=os.fstat(shm_fd).st_size)}
        header = _pread_db_range(db_path, 0, _SQLITE_HEADER_BYTES)
        if header is None:
            raise RetiredGenerationCaptureError(f"cannot read the main image header of {db_path}")
        main_size = os.stat(db_path).st_size
        main: dict[str, Any] = {"identity": list(_stat_db_file_identity(db_path) or ()) or None,
                                "size": main_size, "header": _parse_sqlite_header(header)}
        if main_size <= RETIRED_GENERATION_MAIN_IMAGE_MAX_BYTES:
            main.update(mode="copied", **_copy_main_image(db_path, staging / db_path.name, size=main_size))
        else:
            header_file = staging / (db_path.name + ".header")
            header_file.write_bytes(header)
            _fsync_path(header_file)
            main.update(mode="header_only", file=header_file.name, bytes=len(header))
        manifest["main"] = main
        # Late import: utils pulls agent-side deps; the capture must stay dependency-light.
        from utils import atomic_json_write
        atomic_json_write(staging / RETIRED_GENERATION_MANIFEST, manifest, sort_keys=True)
        _fsync_path(staging)
        os.replace(staging, final)
        _fsync_path(final.parent)
    except RetiredGenerationCaptureError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise RetiredGenerationCaptureError(
            f"could not write the retired WAL generation of {db_path} under {staging}: {exc}") from exc
    return final


def _connect_tracked_db(path, tracking_path=None, **kwargs):
    """``sqlite3.connect`` that registers the open fd so byte-level probes of a live file are
    refused (an ``open()``/``close()`` would cancel every POSIX lock, even a running VACUUM's
    EXCLUSIVE).  The ONLY tolerated fallback is the helper being absent (scaffold/embed installs
    without hermes_cli); a real connection failure must propagate — a silent untracked retry
    would disable the guard for that connection."""
    try:
        from hermes_cli.sqlite_safe_read import connect_tracked
    except ImportError:
        logger.debug("hermes_cli.sqlite_safe_read unavailable; opening %s untracked "
                     "(byte-probe guard inactive in this install)", path)
        return sqlite3.connect(str(path), **kwargs)
    # Open through THIS module's sqlite3.connect so tests patching this module's sqlite3.connect keep control.
    return connect_tracked(path, tracking_path=tracking_path, connect_fn=sqlite3.connect, **kwargs)


def _preopen_header(path: Path, probe_bytes: int, force: bool) -> Optional[bytes]:
    """First ``probe_bytes`` of *path* read WITHOUT opening a SQLite connection, or None when the probe
    must not run: special files (a FIFO would block), unreadable paths, or — unless ``force`` — a path
    this process already has a connection to (``close()`` cancels every POSIX lock, even a running
    VACUUM's EXCLUSIVE; see #97568).  ``force=True`` only for offline files (quarantined copies, snapshots)."""
    try:
        if not path.is_file():
            return None
        path.stat()
        from hermes_cli.sqlite_safe_read import has_live_connection, read_header_bytes_preopen
        if not force and has_live_connection(path):
            return None
        return read_header_bytes_preopen(path, length=max(16, probe_bytes), force=force)
    except Exception:
        return None


def is_zeroed_state_db(path: Path, *, probe_bytes: int = 100, force: bool = False) -> bool:
    """Detect the zeroed state.db signature (0-byte or NUL header).  Prefers
    :func:`is_zeroed_sqlite_file`; the header probe below answers when it raises."""
    with contextlib.suppress(Exception):
        return is_zeroed_sqlite_file(path, probe_bytes=probe_bytes, force=force)
    head = _preopen_header(path, probe_bytes, force)
    # b"" (0-byte file) is zeroed; all() over an empty header is True.
    return head is not None and not head.startswith(b"SQLite format 3") and all(b == 0 for b in head)


def has_invalid_sqlite_header_preopen(path: Path, *, probe_bytes: int = 100, force: bool = False) -> bool:
    """A pre-existing state.db whose first page is not SQLite: 0-byte, NUL, or clobbered page 0
    (#102198).  Zeroed files are the subset :func:`is_zeroed_state_db` names."""
    head = _preopen_header(path, probe_bytes, force)
    return head is not None and not head.startswith(b"SQLite format 3")


@contextlib.contextmanager
def quarantine_cross_process_lock(path: Path, timeout: float = 5.0):
    """Acquire the cross-process lock for path.quarantine.lock."""
    lock_path = path.with_name(path.name + ".quarantine.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    acquired = False
    try:
        if sys.platform == "win32":
            import msvcrt
            def _lock(mode):  # msvcrt locks a byte range from the current position
                handle.seek(0)
                msvcrt.locking(handle.fileno(), mode, 1)

            _try_lock = lambda: _lock(msvcrt.LK_NBLCK)
            _unlock = lambda: _lock(msvcrt.LK_UNLCK)
        else:
            import fcntl
            _try_lock = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            _unlock = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        deadline = time.monotonic() + timeout
        while not acquired:
            try:
                _try_lock()
                acquired = True
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.020)
        yield acquired
    finally:
        try:
            if acquired:
                _unlock()
        except (OSError, AttributeError):
            pass
        finally:
            handle.close()


def quarantine_invalid_state_db(path: Path, *, already_locked: bool = False) -> Optional[Path]:
    """Move a non-SQLite state.db (zeroed or clobbered page 0) aside with its -wal/-shm sidecars,
    preserving bytes; return the quarantine path.  A cross-process lock stops two concurrent
    startups racing: the second re-checks under the lock and finds the file gone (or fresh)."""
    def _do_quarantine():
        if not path.exists():
            logger.info("quarantine_invalid_state_db: %s already moved by another process", path)
            return None
        if not has_invalid_sqlite_header_preopen(path):
            logger.info("quarantine_invalid_state_db: %s is no longer invalid (another "
                        "process quarantined it and a fresh DB was created)", path)
            return None
        kind = "zeroed" if is_zeroed_state_db(path) else "notadb"
        try:
            ts = time.strftime("%Y%m%d-%H%M%S")
        except Exception:
            ts = "unknown"
        stem = f"{path.name}.{kind}-{ts}-{os.getpid()}"
        dest = path.with_name(f"{stem}.bak")
        n = 0
        while dest.exists():
            n += 1
            dest = path.with_name(f"{stem}-{n}.bak")
        try:
            path.rename(dest)
        except OSError as exc:
            logger.error("Failed to quarantine invalid %s: %s", path, exc)
            return None
        for suffix in ("-wal", "-shm"):
            side = Path(str(path) + suffix)
            if side.exists():
                with contextlib.suppress(OSError):
                    side.rename(Path(str(dest) + suffix))
        return dest

    if already_locked:
        return _do_quarantine()
    with quarantine_cross_process_lock(path) as acquired:
        if not acquired:
            logger.error("quarantine lock for %s not acquired within 5s — refusing to "
                         "quarantine without the cross-process lock. The invalid file "
                         "is left in place. If sessions fail to load, run `hermes sessions recover "
                         "--source <state.db> --inspect-only`, or restore a snapshot with "
                         "`/snapshot list` / `/snapshot restore <id>` (terminal `hermes` chat only).",
                         path)
            return None
        return _do_quarantine()


def collect_state_db_stats(db_path: Path) -> dict[str, Any]:
    """Best-effort, strictly read-only stats snapshot of a state.db file: ``mode=ro`` with a short
    timeout so it can run against a *live* database without taking a write lock.  Every field is
    collected independently (a failed pragma/SELECT yields ``None`` for it); never raises.
    Deliberately does NOT open a store holder: its open runs DDL.
    ``wal_size_bytes`` is 0 when the sidecar is absent; ``fts_storage_version`` None means the
    legacy inline layout; ``fts_rebuild_deferral`` is the durable blocked-repair diagnostic."""
    stats: dict[str, Any] = dict.fromkeys((
        "page_count", "page_size", "freelist_count", "logical_size_bytes", "wal_size_bytes", "journal_mode",
        "messages", "sessions", "fts_tables", "fts_storage_version", "fts_storage_upgrade_needed",
        "fts_teardown_pending", "fts_rebuild_pending",
        "fts_rebuild_high_water", "fts_rebuild_progress", "fts_rebuild_deferral"))
    # WAL sidecar size needs no connection at all.
    with contextlib.suppress(OSError):
        wal_path = Path(str(db_path) + "-wal")
        stats["wal_size_bytes"] = wal_path.stat().st_size if wal_path.exists() else 0
    try:
        # A short timeout keeps doctor snappy when a writer holds the lock.  The tracked connect
        # lets byte-probe helpers see this connection and refuse raw opens that would cancel locks.
        conn = _connect_tracked_db(read_only_db_uri(db_path), tracking_path=Path(db_path),
                                   uri=True, timeout=2.0)
    except Exception as exc:
        logger.debug("collect_state_db_stats: cannot open %s read-only: %s", db_path, exc)
        return stats
    def _scalar(sql: str, params=()) -> Any:
        try:
            row = conn.execute(sql, params).fetchone()
            return row[0] if row else None
        except Exception:
            return None
    def _int(sql: str, params=()) -> Optional[int]:
        value = _scalar(sql, params)
        return int(value) if value is not None else None
    def _meta_int(key: str) -> Optional[int]:
        try:  # a non-numeric meta value must yield None, not fail the snapshot
            return _int("SELECT value FROM state_meta WHERE key = ?", (key,))
        except Exception:
            return None

    try:
        stats["page_count"] = _int("PRAGMA page_count")
        stats["page_size"] = _int("PRAGMA page_size")
        if stats["page_count"] is not None and stats["page_size"] is not None:
            stats["logical_size_bytes"] = stats["page_count"] * stats["page_size"]
        stats["freelist_count"] = _int("PRAGMA freelist_count")
        jm = _scalar("PRAGMA journal_mode")
        stats["journal_mode"] = str(jm) if jm is not None else None
        stats["messages"] = _int("SELECT COUNT(*) FROM messages")
        stats["sessions"] = _int("SELECT COUNT(*) FROM sessions")
        # FTS table presence via sqlite_master (never SELECTs from the
        # virtual tables themselves — a corrupt index must not fail stats).
        with contextlib.suppress(Exception):
            names = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
                _FTS_TABLE_NAMES).fetchall()}
            stats["fts_tables"] = {t: (t in names) for t in _FTS_TABLE_NAMES}
        # Raw state_meta reads: cheap, and independent of the store holder.
        stats["fts_storage_version"] = _meta_int("fts_storage_version")
        with contextlib.suppress(Exception):
            from persistence.sqlite._schema_ddl import fts_layout_drift
            stats["fts_storage_upgrade_needed"] = bool(fts_layout_drift(conn.cursor()))
        with contextlib.suppress(Exception):
            # Demoted old-index tables still awaiting teardown: an optimize-storage run stopped after its backfill.
            stats["fts_teardown_pending"] = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name LIKE 'fts\\_v22\\_trash\\_%' ESCAPE '\\' "
                "LIMIT 1").fetchone() is not None
        stats["fts_rebuild_high_water"] = high_water = _meta_int("fts_rebuild_high_water")
        stats["fts_rebuild_progress"] = progress = _meta_int("fts_rebuild_progress")
        stats["fts_rebuild_pending"] = False if high_water is None else (progress or 0) < high_water
        with contextlib.suppress(Exception):
            row = conn.execute("SELECT value FROM state_meta WHERE key = ? LIMIT 1",
                               (FTS_REBUILD_DEFERRAL_KEY,)).fetchone()
            parsed = json.loads(row[0]) if row else None
            if isinstance(parsed, dict):
                stats["fts_rebuild_deferral"] = parsed
    finally:
        with contextlib.suppress(Exception):
            conn.close()
    return stats


def count_db_holders(db_path: Path) -> Optional[int]:
    """Best-effort count of distinct PIDs holding ``db_path`` open (``/proc/*/fd`` on Linux, libproc
    on macOS); ``None`` on any error or other host, never raises.  Uninspectable processes (other
    users' without root) are skipped, so this is a lower bound."""
    try:
        target = os.path.realpath(str(db_path))
        if sys.platform == "darwin":
            # Identity, not pathname: libproc reports the vnode's last name as the opener spelled it
            # (case, symlinked prefix), which is exactly what the sidecar leg had to case-fold around.
            st = os.stat(target)
            identity = (st.st_dev, st.st_ino)
            return len({pid for pid, _fd, _path, ident in _iter_darwin_fd_targets() if ident == identity})
        if not sys.platform.startswith("linux"):
            return None
        return len({pid for pid, link, _fd_path in _iter_proc_fd_targets() if link == target})
    except Exception:
        return None


def _is_inactive_orphan_desktop_holder(*, ppid: int, age_seconds: float, min_age_seconds: float,
                                       ephemeral_backend: bool, connection_statuses: list[str]) -> bool:
    """Pure safety predicate for the narrow Desktop holder reap."""
    return (ppid in (0, 1) and age_seconds >= min_age_seconds and ephemeral_backend
            and "ESTABLISHED" not in connection_statuses)


def _concrete_state_db_holder_pids(db_path: Path, holders: list[tuple[int, str]]) -> list[int]:
    """Return unique PIDs proven to hold this DB or one of its sidecars."""
    canonical_db = os.path.normcase(os.path.abspath(os.fspath(db_path)))
    watched = {canonical_db, canonical_db + "-wal", canonical_db + "-shm"}
    return list(dict.fromkeys(
        pid for pid, path in holders if pid > 0 and canonical_sqlite_path(path) in watched))
