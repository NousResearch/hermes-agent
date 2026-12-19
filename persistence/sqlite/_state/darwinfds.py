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
# ``proc_fdtype`` of a file descriptor (PROX_FDTYPE_VNODE). Sockets, pipes, kqueues and the other
# types cannot be a sidecar, so the walk skips them before ``proc_pidfdinfo`` instead of paying a
# failing call for each one.
_DARWIN_PROX_FDTYPE_VNODE = 1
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

# Wall-clock budget for one caller's holder check (#113187). A single proc_pidfdinfo call can block
# uninterruptibly in the kernel (a process stuck in uninterruptible I/O on a dead network share), so
# no per-iteration check can bound it: the walk runs in a daemon thread, the caller stops waiting at
# its budget and fails open per the guard's contract. A walk that overran cannot be interrupted, so
# no second walk starts while it is alive.
_DARWIN_FD_SCAN_TIMEOUT_SECONDS = 5.0
_DARWIN_FD_SCAN_RETRY_DELAY_SECONDS = 1.0


class _ScanRequest:
    """One caller's watched sidecar paths and, once a walk ends for it, the holders found for them."""

    def __init__(self, watched: dict[str, str], judge) -> None:
        self.watched = watched
        self.judge = judge
        self.holders: list[tuple[int, str]] = []
        self.error: Optional[BaseException] = None
        self.done = threading.Event()


class _ScanPass:
    """One libproc walk. It gives a full verdict to the requests registered before it started, and a
    partial one (descriptors read after they arrived) to requests that arrive while it runs.

    Each descriptor is matched and judged as the walk reads it, inside this thread, so a slow or
    blocked judgement stays within the callers' budget."""

    def __init__(self, scan: _DarwinHolderScan, requests: list[_ScanRequest]) -> None:
        self.scan = scan
        self.requests: tuple[_ScanRequest, ...] = tuple(requests)
        self.full = frozenset(requests)
        self.started = 0.0
        self.expired = False  # this walk ran past the budget
        self.skip_logged = False  # the first caller skipped because of this walk has warned
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        error: Optional[BaseException] = None
        try:
            for pid, _fd, target, identity in iter_darwin_fd_targets():
                key = target.casefold()
                for request in self.requests:  # re-read per descriptor: late requests join mid-walk
                    literal = request.watched.get(key)
                    if literal is not None and request.judge(identity, literal):
                        request.holders.append((pid, target))
        except Exception as exc:  # handed to the requests this walk owes a verdict, whose callers re-raise it
            logger.debug("deleted-WAL holder walk failed", exc_info=True)
            error = exc
        except BaseException as exc:  # never hand callers a partial walk as a full verdict
            error = exc
            raise
        finally:
            self.scan._pass_ended(self, error)


class _DarwinHolderScan:
    """The process's one holder-scan walk: the walk in flight, the callers waiting for the next one,
    and the retry window after a walk ran past the budget.

    A caller that arrives while a walk runs is judged from the rest of that walk and queued for the
    next one, which starts when the current walk ends: a holder seen in either refuses the open, and
    a clean verdict needs a walk that started after the caller arrived. Callers fail open, with a
    warning, when their budget runs out without that verdict, while a walk that ran past the budget
    is still alive, or inside the retry window after one did."""

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        # Also run in a forked child: the walk thread does not exist there and the lock may have
        # been held at fork.
        self.lock = threading.Lock()
        self.current: Optional[_ScanPass] = None
        self.queued: list[_ScanRequest] = []
        self.next_retry = 0.0

    def holders(self, db_path, watched: dict[str, str], judge) -> list[tuple[int, str]]:
        _register_fork_reset()
        request = _ScanRequest(watched, judge)
        arrived = time.monotonic()
        deadline = arrived + _DARWIN_FD_SCAN_TIMEOUT_SECONDS
        skip, loud = None, True
        with self.lock:
            running = self.current if self.current is not None and not self.current.done.is_set() else None
            if running is not None and running.expired:
                skip = "an earlier scan is still running past its budget"
            elif time.monotonic() < self.next_retry:
                skip = "a scan timed out moments ago"
            elif running is not None:
                running.requests = running.requests + (request,)
                self.queued.append(request)  # its clean verdict comes from the next walk
            else:
                self._start([request], arrived)
            if skip is not None and self.current is not None:
                loud = not self.current.skip_logged
                self.current.skip_logged = True
        if skip is not None:
            # One warning per walk; a walk stuck in the kernel would otherwise warn on every open.
            log = logger.warning if loud else logger.debug
            log("deleted-WAL holder scan skipped for %s: %s; continuing fail-open", db_path, skip)
            return []
        if not request.done.wait(max(0.0, deadline - time.monotonic())):
            finished = self._give_up(request)
            if not finished:
                found = list(request.holders)  # judged as the walk read them, so real even if it never ends
                if found:
                    return found
                logger.warning(
                    "deleted-WAL holder scan timed out after %.1fs for %s; continuing fail-open",
                    _DARWIN_FD_SCAN_TIMEOUT_SECONDS,
                    db_path,
                )
                return []
        if request.error is not None and not request.holders:
            raise request.error
        return request.holders  # a holder judged before the walk failed is still real

    def _give_up(self, request: _ScanRequest) -> bool:
        """A caller's budget ran out: leave the queue, and back off only if the walk in flight overran.
        Returns whether the request finished after all (its walk ended between the wait and the lock)."""
        with self.lock:
            if request.done.is_set():
                return True
            if request in self.queued:
                self.queued.remove(request)
            walk = self.current
            # Only a walk that has run a whole budget counts as overrun: a caller queued behind a slow
            # walk times out without blaming the fresh walk it was waiting for.
            if (walk is not None and not walk.done.is_set()
                    and time.monotonic() - walk.started >= _DARWIN_FD_SCAN_TIMEOUT_SECONDS):
                walk.expired = True
                self.next_retry = time.monotonic() + _DARWIN_FD_SCAN_RETRY_DELAY_SECONDS
            return False

    def _start(self, requests: list[_ScanRequest], started: Optional[float] = None) -> None:
        # Under the lock. A walk whose thread cannot start owes its requests an error, not a hang. A walk
        # started for one caller is timed from that caller's arrival, so its budget and the caller's match.
        scan_pass = _ScanPass(self, requests)
        scan_pass.started = time.monotonic() if started is None else started
        try:
            scan_pass.thread.start()
        except Exception as exc:
            logger.debug("deleted-WAL holder walk did not start", exc_info=True)
            for request in requests:
                request.error = exc
                request.done.set()
            return
        self.current = scan_pass

    def _pass_ended(self, scan_pass: _ScanPass, error: Optional[BaseException]) -> None:
        # One locked step, so no caller sees the walk ended before the queue has moved on.
        with self.lock:
            for request in scan_pass.requests:
                if request in scan_pass.full:
                    request.error = error
                    request.done.set()
                elif request.holders and request in self.queued:
                    self.queued.remove(request)  # a holder seen mid-walk refuses without the next walk
                    request.done.set()
            scan_pass.done.set()
            if self.current is scan_pass and self.queued:
                batch, self.queued = self.queued, []
                self._start(batch)


_SCAN = _DarwinHolderScan()
_FORK_RESET_REGISTERED = False


def _register_fork_reset() -> None:
    global _FORK_RESET_REGISTERED
    if not _FORK_RESET_REGISTERED and hasattr(os, "register_at_fork"):
        _FORK_RESET_REGISTERED = True
        os.register_at_fork(after_in_child=lambda: _SCAN._reset())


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


def iter_darwin_fd_targets():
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
        # ``.raw`` copies the whole buffer on every access, so read it once per process.
        entries = listing.raw[:used]
        for offset in range(0, used - _DARWIN_PROC_FD_INFO_SIZE + 1, _DARWIN_PROC_FD_INFO_SIZE):
            fd, fdtype = struct.unpack_from("<iI", entries, offset)
            if fdtype != _DARWIN_PROX_FDTYPE_VNODE:
                continue
            record = ctypes.create_string_buffer(_DARWIN_FD_RECORD_SIZE)
            if lib.proc_pidfdinfo(pid, fd, _DARWIN_PIDFDVNODEPATHINFO, record,
                                  _DARWIN_FD_RECORD_SIZE) <= 0:
                continue
            raw = record.raw
            identity = (struct.unpack_from("<I", raw, _DARWIN_FD_DEV_OFFSET)[0],
                        struct.unpack_from("<Q", raw, _DARWIN_FD_INO_OFFSET)[0])
            target = raw[_DARWIN_FD_PATH_OFFSET:].split(b"\x00", 1)[0].decode("utf-8", "replace")
            yield pid, fd, target, identity


def scan_sidecar_holders(db_path, watched: dict[str, str], judge) -> list[tuple[int, str]]:
    """Holders of the watched sidecar paths (casefolded path -> literal path) from the shared walk;
    ``judge(identity, literal)`` decides whether a descriptor names a retired generation."""
    return _SCAN.holders(db_path, watched, judge)
