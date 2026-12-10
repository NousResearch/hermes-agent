"""macOS descriptor enumeration (libproc) and the one shared holder-scan walk.

:mod:`persistence.sqlite._state.dbfile` builds the watched sidecar paths and the identity judgement;
this module walks every process's descriptors and hands back the matching holders.
"""

from __future__ import annotations

import logging
import os
import struct
import threading
import time
from typing import Optional

logger = logging.getLogger("hermes_state")

# ── macOS fd enumeration (libproc) ──────────────────────────────────────────────────────────────
#
# macOS has no ``/proc`` and never reports a `` (deleted)`` suffix, but libproc can still describe
# ANOTHER process's descriptors: ``proc_listpids`` names the processes, ``proc_pidinfo
# (PROC_PIDLISTFDS)`` lists one process's fds, and ``proc_pidfdinfo(PROC_PIDFDVNODEPATHINFO)``
# returns, for a vnode fd, its ``(st_dev, st_ino)`` together with the vnode's last pathname.  Both
# survive unlink (the path keeps its last name, ``st_nlink`` drops to 0), for same-user processes
# without elevation — which is the darwin counterpart of the Linux readlink leg, and the reason
# ``psutil.Process.open_files()`` cannot stand in for it (it hides unlinked descriptors).  The
# identity judgement is shared (``dbfile._identity_is_truly_unlinked``); only its source differs.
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



def scan_sidecar_holders(db_path, watched: dict[str, str], judge) -> list[tuple[int, str]]:
    """Holders of the watched sidecar paths (casefolded path -> literal path) from the shared walk;
    ``judge(identity, literal)`` decides whether a recorded descriptor names a retired generation."""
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
        if (literal is not None and judge(identity, literal)
                and _darwin_fd_still_names(pid, fd, identity)):
            holders.append((pid, target))
    return holders


def _darwin_fd_still_names(pid: int, fd: int, identity: tuple[int, int]) -> bool:
    """Does ``pid`` still hold ``fd`` open on the vnode with this identity?"""
    vnode = _darwin_fd_vnode(_darwin_libproc(), pid, fd)
    return vnode is not None and vnode[1] == identity
