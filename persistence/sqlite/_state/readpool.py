"""Read-connection budgeting for the store holder's WAL read path: per-file and
process-wide permit ceilings plus a descriptor-headroom gate, so N handles on
one state.db cannot walk the process into EMFILE. Idle pooled connections keep
their permit and are reclaimable across peers on the same path."""

import errno
import logging
import os
import queue
import sqlite3
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, Optional

if TYPE_CHECKING:  # pragma: no cover
    from persistence.sqlite._holder import StoreHolder

# caplog tests pin the "hermes_state" logger name.
logger = logging.getLogger("hermes_state")

# Ceiling on read-only connections ALIVE at once against one database FILE (idle
# pooled + checked out, over every holder on that file). One constant for both
# the pool maxsize and the permit count: a LifoQueue only caps how many are
# *returned*, and EMFILE is a peak-instant condition, so a connection holds a
# permit for its whole lifetime; once permits are gone reads degrade to the
# locked writer connection — slower, but not a wedge the supervisor can't see.
# Transient SQLITE_IOERR retry budget for READ-ONLY opens (#100436). A WAL database being actively written
# (checkpoint, WAL reset/truncate, frame flush) can surface "disk I/O error" to a concurrent ``mode=ro``
# reader in a millisecond-wide transition window: the read-only connection cannot perform the WAL recovery a
# read through a stale or mid-update -shm file needs, because recovery requires writing the -shm index,
# which mode=ro refuses. The window closes on its own (the writer finishes the transition), so a bounded
# number of short retries makes the open succeed instead of 500-ing the whole /api/sessions poll (or any
# other read-only opener). Deliberately NOT attempted on writable opens: a writer owns the transition, so an
# IOERR there means a real storage/fd problem.
_READ_POOL_MAX = 8

# Bounded wait for an in-flight pooled reader to return a connection before degrading to the
# locked writer connection: short enough not to wedge under NFS/stalled readers, long enough
# that bursty readers get a real WAL read connection in milliseconds instead of hijacking the
# writer mutex and starving turn-lease heartbeats.
_READ_POOL_WAIT_S = 0.5

# Ceiling ALIVE in this PROCESS across every state.db (a multiplexed gateway
# opens one per profile): at least three profiles' worth, then readers degrade likewise.
# _READ_POOL_MAX bounds one file. A multiplexed gateway serves N profiles from one process and each profile
# has its OWN state.db, so a per-file ceiling still lets the descriptor cost grow with the profile count —
# the same shape as the per-instance bug, one level out (#98573). Past it, readers on the (N+1)th file
# degrade to their writer connection instead of opening descriptors, which is the same trade _READ_POOL_MAX
# makes and for the same reason: a slow read path is recoverable, a process-wide EMFILE is not.
_READ_POOL_PROCESS_MIN = 24

# The ceiling grows with the descriptor table: read connections may hold 1/_READ_POOL_FD_SHARE of the soft
# RLIMIT_NOFILE (a WAL reader holds two descriptors, the database and its -wal), never less than
# _READ_POOL_PROCESS_MIN and never more than _READ_POOL_PROCESS_CAP (each idle reader keeps 1-2 MB of pages). A
# fixed 24 sized for the 256 a service manager hands out turned a gateway with more profiles than 24 into a pool
# that closes one profile's idle reader to open another's on nearly every read, re-parsing the schema each time;
# at 256 the floor still applies, so the #98573 bound is unchanged there. No limit at all (Windows, or
# RLIM_INFINITY) leaves only the cap.
_READ_POOL_FD_SHARE = 16
_READ_POOL_PROCESS_CAP = 256

# Warn past this many store holders on one file in one process (diagnostic:
# writer connections cannot be rationed the way read connections can).
_HANDLES_PER_PATH_WARN = 4

# Long-read side readers (``persistence.sqlite.long_read``) allowed open at once on one file. They sit outside the
# pooled permits: a side reader is a whole read-only holder with its own pool, opened so a long read never queues on
# the writer mutex, and it must not starve the shared holder's ordinary readers of their permits.
_LONG_READS_PER_PATH = 4

# Descriptors one WAL side reader opens: the database file and its ``-wal`` (the ``-shm`` mapping is shared with the
# file's other connections in the process).
_LONG_READ_FDS = 2

# Side readers admitted on any file whose open has not finished yet. Their descriptors are not in the fd count yet, so
# each admission keeps room for them too; admissions run one at a time under the lock, each on a fresh count.
_long_read_admission_lock = threading.Lock()
_long_reads_opening = 0

# Descriptors kept in reserve for everything that is NOT this module (httpx
# sockets, terminal pipes, log files): the EMFILE SQLite pushes over surfaces elsewhere.
# The ceilings above bound Hermes's SQLite descriptors, which is only ever part of the fd table. The #98573
# report is exactly that case: ~20 state.db descriptors were not the whole 256, they were the share that
# pushed httpx and terminal pipes over, and the EMFILE surfaced in tools/terminal_tool.py rather than here.
# So the read pool also yields when the PROCESS is close to its limit, whatever is consuming it.
_FD_HEADROOM_RESERVE = 64

# The fd count is a directory listing; cache it briefly so a read burst isn't a
# syscall per query. Opens admitted since the count are added to it (_note_reader_opening).
_FD_USAGE_CACHE_SECONDS = 0.25


# Process-wide generation counter + Condition for overflow readers: incremented whenever ANY
# holder on ANY path returns a pooled read connection, releases a permit, or closes. Coupling
# the pre-check generation to wait_for_slot_since() eliminates lost wakeups and lets cross-path
# process-permit releases wake waiting readers immediately.
_slot_cond = threading.Condition()
_slot_generation = 0


def checkout_preferred(
    pool: queue.LifoQueue[sqlite3.Connection], preferred: sqlite3.Connection | None,
    checkout: Callable[[], sqlite3.Connection | None],
) -> sqlite3.Connection | None:
    """Take an idle observer under the queue's checkout lock, or use the ordinary no-wait path.

    Only one connection leaves the queue. Draining it to find an earlier reader would make idle
    slots unavailable to other callers and could incorrectly push them onto the writer.
    """
    if preferred is not None:
        with pool.not_full:
            if preferred in pool.queue:
                pool.queue.remove(preferred)
                pool.not_full.notify()
                return preferred
    return checkout()


def slot_generation() -> int:
    with _slot_cond:
        return _slot_generation


def notify_slot_returned() -> None:
    """Wake overflow readers waiting for a pooled connection or process permit."""
    global _slot_generation
    with _slot_cond:
        _slot_generation += 1
        _slot_cond.notify_all()


def wait_for_slot_since(seen_generation: int, timeout_s: float) -> bool:
    """Wait up to *timeout_s* for a slot event newer than *seen_generation*; True if one occurred."""
    with _slot_cond:
        if _slot_generation != seen_generation:
            return True
        if timeout_s <= 0:
            return False
        _slot_cond.wait(timeout=timeout_s)
        return _slot_generation != seen_generation

# Read opens refused for low descriptor headroom — the only visible signal the
# guard fires. Guarded by _read_budgets_lock.
_read_open_denied_fd_headroom = 0

_fd_usage_lock = threading.Lock()
_fd_usage_cache: tuple[float, Optional[int]] = (0.0, None)

# Set once `import resource` has failed (Windows): see _fd_soft_limit.
_resource_unavailable = False


def _proc_fd_targets(pid: int) -> Iterator[tuple[str, str]]:
    """Yield ``(readlink target, fd path)`` for every entry in /proc/<pid>/fd (unreadable
    links skipped). Raises OSError when the fd directory itself cannot be listed."""
    fd_dir = f"/proc/{pid}/fd"
    for fd in os.listdir(fd_dir):
        fd_path = f"{fd_dir}/{fd}"
        try:
            yield os.readlink(fd_path), fd_path
        except OSError:
            continue


def _open_fd_count() -> Optional[int]:
    """Open descriptors in THIS process; None when unmeasurable (Windows: no fd
    dir, correctly inert); -1 when the probe itself hit EMFILE/ENFILE (no headroom).
    Linux 6.2+ reports the count as the size of /proc/self/fd, one stat instead of
    listing (and allocating a name for) every descriptor; older kernels report 0 there
    and fall through to the listing."""
    try:
        size = os.stat("/proc/self/fd").st_size
    except OSError:
        size = 0
    if size > 0:
        return size
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(fd_dir))
        except OSError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                return -1
    return None


def _fd_soft_limit() -> Optional[int]:
    """The process's soft RLIMIT_NOFILE, or None when there is no usable one."""
    global _resource_unavailable
    if _resource_unavailable:
        return None
    try:
        import resource
    except ImportError:
        # Python caches a successful import in sys.modules but not a failed one. On Windows
        # `resource` does not exist, so without this flag every read-connection checkout
        # re-walked sys.path under the import lock, from every reader thread at once (#143256).
        _resource_unavailable = True
        return None
    try:
        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (AttributeError, OSError, ValueError):
        return None
    if soft in (resource.RLIM_INFINITY, -1):
        return None
    return int(soft)


def _fd_headroom_ok(*, need: int = 1, fresh: bool = False) -> bool:
    """Can the process open ``need`` more descriptors (one: a new read connection)
    and keep the reserve? Fails OPEN when unmeasurable (refusing every read would
    be a self-inflicted convoy); fails CLOSED only on evidence (measured shortfall
    or a starved probe). ``fresh`` recounts instead of answering from the cache."""
    soft = _fd_soft_limit()
    if soft is None:
        return True
    global _fd_usage_cache
    now = time.monotonic()
    with _fd_usage_lock:
        stamp, cached = _fd_usage_cache
        cache_valid = not fresh and cached is not None and (now - stamp) < _FD_USAGE_CACHE_SECONDS
    if not cache_valid:
        cached = _open_fd_count()
        with _fd_usage_lock:
            _fd_usage_cache = (now, cached)
    if cached is None:
        return True
    return cached >= 0 and soft - cached - need >= _FD_HEADROOM_RESERVE


def _note_reader_opening() -> None:
    """Add an admitted read connection to the cached count, so a burst inside one cache window sees its own opens."""
    global _fd_usage_cache
    with _fd_usage_lock:
        stamp, cached = _fd_usage_cache
        if cached is not None and cached >= 0:
            _fd_usage_cache = (stamp, cached + _LONG_READ_FDS)


def process_read_ceiling() -> int:
    """Read connections this process may hold open at once over every database file."""
    soft = _fd_soft_limit()
    if soft is None:
        return _READ_POOL_PROCESS_CAP
    return max(_READ_POOL_PROCESS_MIN, min(_READ_POOL_PROCESS_CAP, soft // _READ_POOL_FD_SHARE))


class _ProcessReadPermits:
    """Process-wide read-connection permits against ``process_read_ceiling()``, read at each acquire
    because the soft limit is raised after import (``runtime.nofile_soft_limit``). A lowered limit
    takes effect as connections close: nothing already open is revoked."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held = 0

    def acquire(self) -> bool:
        """Take a permit without waiting (a permitless reader degrades to the writer connection)."""
        ceiling = process_read_ceiling()
        with self._lock:
            if self._held >= ceiling:
                return False
            self._held += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._held <= 0:
                raise ValueError("process read permit released too many times")
            self._held -= 1


_process_read_permits = _ProcessReadPermits()


def _reclaim_idle_read_conn_anywhere() -> bool:
    """Close one idle read connection on ANY path: the process ceiling is shared
    across files, so a quiet profile must not hold descriptors a busy one needs.
    The file read longest ago gives one up first, so the chat in use keeps its warm readers."""
    with _read_budgets_lock:
        budgets = sorted(_read_budgets.values(), key=lambda budget: budget.last_read)
    return any(budget.reclaim_idle() for budget in budgets)


class _PathReadBudget:
    """Read-connection permits for ONE database file, shared process-wide
    (per-instance semaphores let N holders peak at N x (1 + MAX)). An idle
    pooled connection keeps its permit, so a permit miss first reclaims an IDLE
    connection from a peer on the same path.

    The permits belong to the *file*, not to each holder: the descriptors are spent on the file, so a
    per-holder allowance would let N holders on one state.db peak at ``N x (1 + _READ_POOL_MAX)``. A
    long-lived gateway holds at least two per profile path and the count grows with the profile count
    (#98573: EMFILE in a healthy process).
    """

    def __init__(self) -> None:
        self.permits = threading.BoundedSemaphore(_READ_POOL_MAX)
        # Reserve reader capacity so long searches do not spill onto the writer.
        self.search_permits = threading.BoundedSemaphore(max(1, _READ_POOL_MAX // 2))
        self._lock = threading.Lock()
        self.path = ""  # canonical key, set by _read_budget_for (stats and their log line name the file)
        # Counters for sizing the pool from data, cumulative since this budget was created. The budget lives while
        # a handle on the file does (see _read_budgets), so they restart when the last handle on the file goes.
        self._in_use = 0
        self.last_read = 0.0  # monotonic, stamped at each borrow (_reclaim_idle_read_conn_anywhere's order)
        self._stats = {"reads": 0, "peak_in_use": 0, "waits": 0, "wait_s_total": 0.0, "wait_s_max": 0.0,
                       "waits_unserved": 0, "writer_reads": 0}
        self._stats_logged_at = time.monotonic()  # the first line comes one window in, never on a file's first read
        # Weak: a holder dropped without close() must not pin peers' budget.
        self._members: weakref.WeakSet[StoreHolder] = weakref.WeakSet()
        self._duplicate_handles_warned = False
        self._long_reads = 0

    def notify_slot_returned(self) -> None:
        notify_slot_returned()

    def register(self, db: "StoreHolder") -> None:
        with self._lock:
            self._members.add(db)
            # Only writable handles carry the cost the warning names (writer connection, write
            # lock, close-time checkpoint). Read-only attaches (dashboard routers, status/lookup
            # one-shots) open per request by design and must not trip it.
            handles = sum(
                1 for member in self._members
                if not member.read_only and member._conn is not None
            )
            warn = (handles > _HANDLES_PER_PATH_WARN and not self._duplicate_handles_warned)
            if warn:
                self._duplicate_handles_warned = True
                # Same population as `handles`: the read-only attaches the count skips
                # must not reappear in the list, or the list no longer explains the number.
                creation_sites = ", ".join(sorted(
                    member._creation_site for member in self._members if not member.read_only
                ))
        if warn:
            # Writer connections cannot be capped; the only bound is not opening
            # redundant handles, so make the duplicate visible before it's an incident.
            logger.warning(
                # The only real bound on writers is not opening redundant handles in the first place (which
                # is what GatewayRunner borrowing SessionStore's handle does, #98573), so the next duplicate
                # should be visible before it becomes an incident rather than inferred from an lsof after
                # one.
                "%d live SessionDB handles on %s in this process; each holds "
                "its own writer connection (read connections are capped at %d "
                "for the file). A long-lived process should share one handle per path. "
                "Created at: %s",
                handles, db.db_path, _READ_POOL_MAX, creation_sites,
            )

    def unregister(self, db: "StoreHolder") -> None:
        """Remove a closed writer from duplicate-handle diagnostics immediately."""
        with self._lock:
            self._members.discard(db)

    def acquire(self, requester: "StoreHolder") -> bool:
        """Take a permit for a new read connection, or refuse (caller degrades to the
        locked writer connection). Gates, broadest first: fd headroom, process
        ceiling, this file's ceiling."""
        if not _fd_headroom_ok():
            global _read_open_denied_fd_headroom
            with _read_budgets_lock:
                _read_open_denied_fd_headroom += 1
            return False
        # Acquire the per-path permit first (both are non-blocking): a path-saturated reader
        # never takes and returns a temporary process permit, preventing missed cross-path wakeups.
        if not self._acquire_path_permit(requester):
            return False
        if self._acquire_process_permit():
            _note_reader_opening()
            return True
        self.permits.release()
        return False

    def release(self) -> None:
        """Return one connection's permits. Pairs with a successful acquire()."""
        self.permits.release()
        _process_read_permits.release()
        self.notify_slot_returned()

    def _acquire_process_permit(self) -> bool:
        # Another thread may take a freed permit first: legitimate loss, no looping.
        return _process_read_permits.acquire() or (
            _reclaim_idle_read_conn_anywhere() and _process_read_permits.acquire()
        )

    def _acquire_path_permit(self, requester: "StoreHolder") -> bool:
        return self.permits.acquire(blocking=False) or (
            self.reclaim_idle(exclude=requester) and self.permits.acquire(blocking=False)
        )

    def note_borrow(self) -> None:
        """A pooled reader was handed to a read."""
        with self._lock:
            self._in_use += 1
            self.last_read = time.monotonic()
            st = self._stats
            st["reads"] += 1
            st["peak_in_use"] = max(st["peak_in_use"], self._in_use)
        self._maybe_log_stats()

    def note_return(self) -> None:
        with self._lock:
            self._in_use -= 1

    def note_wait(self, seconds: float, served: bool) -> None:
        """A read waited ``seconds`` for a returned pooled reader; ``served`` False when the wait ended without one
        (out of time, the handle closed, open backoff, no descriptor headroom)."""
        with self._lock:
            st = self._stats
            st["waits"] += 1
            st["wait_s_total"] += seconds
            st["wait_s_max"] = max(st["wait_s_max"], seconds)
            if not served:
                st["waits_unserved"] += 1

    def note_writer_read(self) -> None:
        """A read ran on a writable handle's writer connection, holding the writer lock for its duration."""
        with self._lock:
            self._stats["writer_reads"] += 1
        self._maybe_log_stats()

    def stats(self) -> dict:
        with self._lock:
            return {**self._stats, "in_use": self._in_use, "cap": _READ_POOL_MAX}

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._stats_logged_at < _POOL_EXHAUSTION_WARN_INTERVAL_S:
                return
            self._stats_logged_at = now
        st = self.stats()
        logger.info(
            "read pool stats for %s: reads=%d peak_in_use=%d/%d waits=%d wait_total=%.3fs wait_max=%.3fs "
            "waits_unserved=%d writer_reads=%d",
            self.path, st["reads"], st["peak_in_use"], st["cap"], st["waits"], st["wait_s_total"],
            st["wait_s_max"], st["waits_unserved"], st["writer_reads"],
        )

    def admit_long_read(self) -> bool:
        """Take one of the file's ``_LONG_READS_PER_PATH`` side-reader slots, counted as opening, when one is free and
        a fresh descriptor count leaves room above the reserve for this reader and every side reader still opening on
        any file (``_LONG_READ_FDS`` each; an idle pooled connection is closed first when it does not). False, holding
        nothing, otherwise. Takes no pooled permit. After True the caller calls ``long_read_opened`` once its open has
        finished or failed, and ``release_long_read`` once the reader is closed."""
        global _long_reads_opening
        with _long_read_admission_lock:
            with self._lock:
                if self._long_reads >= _LONG_READS_PER_PATH:
                    return False
            need = _LONG_READ_FDS * (1 + _long_reads_opening)
            if not (_fd_headroom_ok(need=need, fresh=True) or (
                    _reclaim_idle_read_conn_anywhere() and _fd_headroom_ok(need=need, fresh=True))):
                return False
            with self._lock:
                self._long_reads += 1
            _long_reads_opening += 1
        return True

    def long_read_opened(self) -> None:
        """An admitted side reader's open finished or failed: its descriptors are in the count from now on."""
        global _long_reads_opening
        with _long_read_admission_lock:
            _long_reads_opening -= 1

    def release_long_read(self) -> None:
        with self._lock:
            self._long_reads -= 1

    def long_reads(self) -> int:
        """Side-reader slots held on this file now."""
        with self._lock:
            return self._long_reads

    def reclaim_idle(self, exclude: "Optional[StoreHolder]" = None) -> bool:
        """Close one idle pooled connection held by a member; True if one went.
        Its release() returns both permits, so both ceilings reclaim through here."""
        with self._lock:
            members = [db for db in self._members if db is not exclude]
        return any(member._evict_one_idle_read_conn() for member in members)


# canonical db path -> permits for that file. Weak values: the budget lives only
# while some holder on the path holds it, so tmp_path churn can't grow this.
_read_budgets: weakref.WeakValueDictionary[str, _PathReadBudget] = (weakref.WeakValueDictionary())
_read_budgets_lock = threading.Lock()


def _read_budget_key(db_path) -> str:
    """Canonicalise a db path so two spellings share one budget."""
    try:
        return str(Path(db_path).resolve())
    except OSError:
        return str(db_path)


def _read_budget_for(db_path) -> _PathReadBudget:
    key = _read_budget_key(db_path)
    with _read_budgets_lock:
        budget = _read_budgets.get(key)
        if budget is None:
            budget = _PathReadBudget()
            budget.path = key
            _read_budgets[key] = budget
        return budget


def read_pool_stats() -> dict[str, dict]:
    """Cumulative read-path counters per live database file (canonical path -> counters). One INFO line per file
    per window (the exhaustion warning's) carries the same numbers into the log while reads happen."""
    with _read_budgets_lock:
        budgets = list(_read_budgets.items())
    return {key: budget.stats() for key, budget in budgets}


# A read that finds every permit out is served on the writer connection under SessionDB._lock, so it queues
# behind every writer, including one parked on a slow -shm lock (network filesystems). It used to be DEBUG,
# invisible where it mattered; now one WARNING per database per window, counting the degraded reads between.
_POOL_EXHAUSTION_WARN_INTERVAL_S = 60.0
_pool_exhaustion_lock = threading.Lock()
_pool_exhaustion_warned_at: dict[str, float] = {}
_pool_exhaustion_suppressed: dict[str, int] = {}


def note_read_pool_exhausted(db_path) -> None:
    """Log (rate-limited) that a read degraded to the locked writer connection for ``db_path``."""
    key = str(db_path)
    now = time.monotonic()
    with _pool_exhaustion_lock:
        last = _pool_exhaustion_warned_at.get(key)
        if last is not None and now - last < _POOL_EXHAUSTION_WARN_INTERVAL_S:
            _pool_exhaustion_suppressed[key] = _pool_exhaustion_suppressed.get(key, 0) + 1
            return
        _pool_exhaustion_warned_at[key] = now
        suppressed = _pool_exhaustion_suppressed.pop(key, 0)
    logger.warning(
        "read pool at capacity (%d) for %s; serving this read from the locked writer connection, so it waits "
        "behind every in-flight write%s. Sustained, this means long writes or slow storage (a network "
        "filesystem) are holding readers too. Logged at most once per %.0fs per database.",
        _READ_POOL_MAX, db_path,
        f" ({suppressed} more reads since the last warning)" if last is not None else "",
        _POOL_EXHAUSTION_WARN_INTERVAL_S,
    )
