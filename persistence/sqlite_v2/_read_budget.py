"""The process-wide budget of sqlite-v2's pooled readers: how many may be open at once over every store in this process.

The counterpart of ``persistence/sqlite/_state/readpool.py``, whose rule it copies (the provider never imports that
package): readers hold at most a fixed share of the soft ``RLIMIT_NOFILE``, and none opens into the descriptors kept
spare for the rest of the process. The limit is read at each open because ``runtime.nofile_soft_limit`` raises it after
import. At the budget the store read longest ago gives up an idle reader, and when every reader is lent the read waits.
The current store then reads on its writer connection; here that connection holds one of the three files, so the read
fails with a lock error once its patience ends. So that reads slow down rather than stop, ``READERS_ALWAYS`` readers may
open however few descriptors are spare.

The side readers of long reads are outside the budget, as in the current store: ``long_read`` admits them by its own
limit per store and its own descriptor reserve. So is the health probe's one-shot reader, one at a time in the process,
which must answer while every reader is lent. Every other reader counts, those of read-only holders included.
"""

from __future__ import annotations

import errno
import os
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Generator, Optional

if TYPE_CHECKING:
    from ._holder import StoreHolder

__all__ = ["READER_FDS", "ReaderBudget", "process_read_ceiling", "reader_budget"]

#: Descriptors one WAL reader holds: three database files and their ``-wal`` (the process opens a ``-shm`` once).
READER_FDS = 6

# The current store's numbers, counted in descriptors (its readers hold two each): an eighth of the soft limit, at
# least its 24 readers' worth and at most its 256 readers' worth.
_FD_SHARE = 8
_FDS_MIN = 48
_FDS_CAP = 512

#: Descriptors left for everything else in the process (sockets, pipes, log files).
FD_RESERVE = 64
#: Two, because a block that holds one reader may open another.
READERS_ALWAYS = 2

_FD_COUNT_CACHE_S = 0.25        # counting descriptors may list a directory, so a burst of opens shares one count
_RECHECK_S = 0.25               # a waiting read looks again this often: descriptors freed elsewhere wake nobody

_fd_count_lock = threading.Lock()
_fd_count_cache: tuple[float, Optional[int]] = (0.0, None)
_resource_unavailable = False   # a failed import is not cached by Python, and retrying it walks sys.path


def _fd_soft_limit() -> Optional[int]:
    """The soft ``RLIMIT_NOFILE``, or None when there is no usable one (Windows, unlimited)."""
    global _resource_unavailable
    if _resource_unavailable:
        return None
    try:
        import resource
    except ImportError:
        _resource_unavailable = True
        return None
    try:
        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (AttributeError, OSError, ValueError):
        return None
    return None if soft in (resource.RLIM_INFINITY, -1) else int(soft)


def _open_fd_count() -> Optional[int]:
    """Descriptors open in this process; None when it cannot be told, -1 when none was left to look with. Linux 6.2
    and later report the count as the size of ``/proc/self/fd``; older kernels report 0."""
    try:
        size = os.stat("/proc/self/fd").st_size
    except OSError:
        size = 0
    if size > 0:
        return size
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(directory))
        except OSError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                return -1
    return None


def _fd_headroom_ok(*, fresh: bool = False) -> bool:
    """Whether one more reader leaves ``FD_RESERVE`` descriptors spare; True when that cannot be measured. ``fresh``
    recounts instead of answering from the cache."""
    global _fd_count_cache
    soft = _fd_soft_limit()
    if soft is None:
        return True
    now = time.monotonic()
    with _fd_count_lock:
        stamp, used = _fd_count_cache
    if fresh or used is None or now - stamp >= _FD_COUNT_CACHE_S:
        used = _open_fd_count()
        with _fd_count_lock:
            _fd_count_cache = (now, used)
    return used is None or (used >= 0 and soft - used - READER_FDS >= FD_RESERVE)


def _note_reader_opening() -> None:
    """Add an admitted reader to the cached count, so a burst inside one cache window sees its own opens."""
    global _fd_count_cache
    with _fd_count_lock:
        stamp, used = _fd_count_cache
        if used is not None and used >= 0:
            _fd_count_cache = (stamp, used + READER_FDS)


def process_read_ceiling() -> int:
    """Pooled readers this process may hold open at once over every store."""
    soft = _fd_soft_limit()
    fds = _FDS_CAP if soft is None else max(_FDS_MIN, min(_FDS_CAP, soft // _FD_SHARE))
    return fds // READER_FDS


class ReaderBudget:
    """The readers open now, over every holder, against ``process_read_ceiling()``. A reader counts from ``admit``
    until ``closed``; one dropped without closing stops counting when it is collected."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._open: weakref.WeakSet[sqlite3.Connection] = weakref.WeakSet()
        self._opening = 0
        self._holders: weakref.WeakSet[StoreHolder] = weakref.WeakSet()
        self._waiters = 0
        self._returns = 0

    def admit(self, holder: StoreHolder) -> bool:
        """Count one more reader, for ``holder``, closing idle ones until there is room; False, counting nothing, when
        there still is none. After True the caller calls ``opened``."""
        with self._cond:
            self._holders.add(holder)
        if self._admit():
            return True
        while self._close_an_idle_reader():
            if self._admit(fresh=True):
                return True
        return False

    def _admit(self, *, fresh: bool = False) -> bool:
        ceiling = process_read_ceiling()
        spare = _fd_headroom_ok(fresh=fresh)
        with self._cond:
            held = len(self._open) + self._opening
            if held >= ceiling or (held >= READERS_ALWAYS and not spare):
                return False
            self._opening += 1
        _note_reader_opening()
        return True

    def _close_an_idle_reader(self) -> bool:
        with self._cond:
            holders = list(self._holders)
        holders.sort(key=lambda holder: holder.last_read)
        return any(holder.close_idle_reader() for holder in holders)

    def opened(self, conn: Optional[sqlite3.Connection]) -> None:
        """An admitted open finished with ``conn``, or failed (None)."""
        with self._cond:
            self._opening -= 1
            if conn is not None:
                self._open.add(conn)
        if conn is None:
            self.returned()

    def closed(self, conn: sqlite3.Connection) -> None:
        with self._cond:
            self._open.discard(conn)
        self.returned()

    def returned(self) -> None:
        """A reader went idle or closed: wake the reads waiting for one."""
        if self._waiters:           # read unlocked: a waiter registers before it looks for a reader
            with self._cond:
                self._returns += 1
                self._cond.notify_all()

    @contextmanager
    def waiting(self) -> Generator[None, None, None]:
        """Registers the block as one ``returned`` wakes."""
        with self._cond:
            self._waiters += 1
        try:
            yield
        finally:
            with self._cond:
                self._waiters -= 1

    @property
    def returns(self) -> int:
        return self._returns

    def wait(self, seen: int, deadline: float) -> bool:
        """Wait, inside ``waiting``, until a reader returned since ``returns`` read ``seen`` or it is time to look
        again; False once ``deadline`` has passed."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        with self._cond:
            if self._returns == seen:
                self._cond.wait(min(remaining, _RECHECK_S))
        return True


reader_budget = ReaderBudget()
