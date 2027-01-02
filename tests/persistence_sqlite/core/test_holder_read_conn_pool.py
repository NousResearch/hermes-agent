"""The store holder read path must not leak one connection per (holder x thread).

``_get_read_conn`` used to cache a read-only connection in ``threading.local()``
and pin it in a strong set (``_read_conns``) that was only ever drained by
``close()``. Starlette dispatches sync routes on anyio worker threads, so a
store handle that is never closed -- the dashboard's module-global ``_db`` and
the per-session ``session_db`` handles -- gained a connection, and a file
descriptor, for every worker thread that ever served a read. In production
that walked into the 256 soft ``RLIMIT_NOFILE`` a service manager hands the
process, after which every request failed with ``OSError`` EMFILE while the
process stayed alive, so the supervisor's restart-on-exit never fired.

Worse, those connections were opened WITHOUT ``check_same_thread=False`` (both
writer opens pass it), so ``close()`` on them raised ``ProgrammingError`` from
a different thread and the bare ``except Exception: pass`` hid it -- leaving
``hermes_cli.sqlite_safe_read``'s registry permanently over-counted as well.

The contract pinned here: reads borrow from a BOUNDED pool, connections are
returned and reused, surplus connections are closed rather than dropped, and
``close()`` actually closes them from whatever thread it runs on.

Bounded means bounded at PEAK, not merely at rest. Pooling returns behind a
``maxsize`` LifoQueue while opening unconditionally on a miss still lets a
burst of N simultaneous readers on a cold pool open N descriptors before
closing the surplus -- which is the exact shape of the production incident,
since the burst that exhausts the pool is the burst that exhausts the fd
table. Peak is held down by a permit acquired before the open and released
after the close; past the ceiling readers degrade to the locked writer
connection. Tests that join their workers before counting cannot see any of
this, so the peak assertions use a barrier.

These assert on the pool/registry counts, never on ``lsof``: SQLite's unix VFS
parks a closed descriptor on a per-inode reuse list while any connection still
holds POSIX locks on that inode, so raw descriptor counts lag the real
connection count and make such assertions flaky.
"""

from persistence.sqlite._state import readpool as readpool_module
import queue
import sqlite3
import threading

import pytest

from persistence.sqlite import _holder
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session, get_session


def _live_count(path) -> int:
    """Live-connection count the tracking registry holds for *path*."""
    import hermes_cli.sqlite_safe_read as mod

    with mod._live_lock:
        return mod._live_connections.get(mod._key(path), 0)


@pytest.fixture()
def db(tmp_path):
    d = StoreHolder(tmp_path / "state.db")
    create_session(d, "s1", "cli", model="m")
    append_message(d, "s1", role="user", content="hello graphiti world")
    append_message(d, "s1", role="assistant", content="the neo4j daemon is healthy")
    yield d
    d.close()


def _read(db):
    get_session(db, "s1")
    search_messages(db, "graphiti", limit=5)
    get_messages(db, "s1")


@pytest.mark.requires_wal
def test_read_pool_is_bounded_across_many_threads(db):
    """150 short-lived reader threads must not pin 150 connections.

    NOTE: this measures the pool AT REST -- every worker is joined before the
    count is taken, so by construction it cannot observe how many connections
    were open simultaneously. It is a real assertion about accumulation and a
    non-assertion about peak. See
    test_peak_live_connections_bounded_under_simultaneous_burst for the peak.
    """
    maxsize = db._read_pool.maxsize
    assert maxsize > 0, "read pool must be bounded"

    for _ in range(6):
        threads = [threading.Thread(target=_read, args=(db,)) for _ in range(25)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert db._read_pool.qsize() <= maxsize

    # The pre-fix code held 151 connections here (150 readers + main thread).
    assert db._read_pool.qsize() <= maxsize
    # +1 for the writer connection the store holder always holds.
    assert _live_count(db.db_path) <= maxsize + 1


@pytest.mark.requires_wal
def test_read_conn_returned_to_pool_and_reused(db):
    """Sequential reads on one thread reuse a pooled connection, not a new one."""
    with db._read_ctx() as conn:
        first = conn
    assert db._read_pool.qsize() >= 1, "connection was not returned to the pool"
    with db._read_ctx() as conn:
        assert conn is first, "pooled connection was not reused"


@pytest.mark.requires_wal
def test_close_drains_pool_from_a_foreign_thread(tmp_path):
    """close() must actually close pooled connections, including ones opened
    on threads that have since exited -- the swallowed ProgrammingError."""
    d = StoreHolder(tmp_path / "state2.db")
    create_session(d, "s1", "cli", model="m")

    # Populate the pool from a worker thread, then let that thread die.
    t = threading.Thread(target=lambda: get_session(d, "s1"))
    t.start()
    t.join()
    assert d._read_pool.qsize() >= 1

    d.close()
    assert d._read_pool.qsize() == 0
    # Registry back to zero proves the closes succeeded rather than raising
    # ProgrammingError into a bare except.
    assert _live_count(d.db_path) == 0


@pytest.mark.requires_wal
def test_reader_after_close_does_not_repopulate_pool(db):
    """A read racing close() must close its connection, not refill the pool."""
    db.close()
    assert db._read_pool.qsize() == 0
    # A read arriving after the drain must not open-and-requeue a connection
    # that nothing will ever close again.
    with db._read_ctx():
        pass
    assert db._read_pool.qsize() == 0


def test_reads_are_still_correct_under_concurrency(db):
    """Pooling must not corrupt results when threads share connections."""
    results = []
    errors = []

    def reader():
        try:
            results.append(get_session(db, "s1")["id"])
            results.append(len(get_messages(db, "s1")))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"concurrent reads failed: {errors}"
    assert results.count("s1") == 12
    assert results.count(2) == 12


@pytest.mark.requires_wal
def test_read_open_failure_backs_off_but_recovers(db):
    """A failed read-only open must not permanently demote the read path.

    The first version of this fix used a sticky instance-wide boolean
    (``_read_open_failed``). Its likeliest trigger is transient fd pressure --
    EMFILE, the very condition this pool exists to prevent -- and because the
    gateway shares ONE store holder across every agent, a single blip would have
    convoyed every subsequent reader behind the writer lock for the life of
    the process. The stamp must expire.
    """
    import time as _time

    from persistence.sqlite._holder import _READ_OPEN_RETRY_SECONDS

    baseline = db._get_read_conn()
    assert baseline is not None, "baseline read open should succeed"
    db._close_read_conn(baseline)

    db._read_open_failed_at = _time.monotonic()
    assert db._get_read_conn() is None, "should back off immediately after a failure"

    db._read_open_failed_at = _time.monotonic() - (_READ_OPEN_RETRY_SECONDS + 1)
    recovered = db._get_read_conn()
    assert recovered is not None, "read path must self-heal once the window expires"
    db._close_read_conn(recovered)




@pytest.mark.requires_wal
def test_peak_live_connections_bounded_under_simultaneous_burst(db):
    """N readers checked out AT THE SAME INSTANT must not open N connections.

    This is the assertion the join-then-count test above cannot make. A
    LifoQueue with a maxsize bounds how many connections are RETURNED, not how
    many are OPEN: with an open-on-miss checkout, 64 readers arriving on a cold
    pool opened 64 descriptors and only then closed 56 of them on release.
    Bounded at rest, unbounded at peak -- and EMFILE is a peak-instant
    condition, so the process could still wedge exactly as it did in
    production.

    The barrier is the whole point: every worker holds its connection until all
    of them have checked out, so the count below IS the simultaneous peak
    rather than a sample of it.
    """
    from persistence.sqlite._state.readpool import _READ_POOL_MAX

    n = 64
    assert n > _READ_POOL_MAX, "burst must exceed the ceiling to test anything"

    ready = threading.Barrier(n + 1)
    release = threading.Event()
    checked_out = []
    fell_back = []
    lock = threading.Lock()

    def worker():
        conn = db._checkout_read_conn()
        with lock:
            (checked_out if conn is not None else fell_back).append(conn)
        ready.wait(timeout=30)      # everyone is now holding whatever they got
        release.wait(timeout=30)
        if conn is not None:
            db._close_read_conn(conn)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()

    ready.wait(timeout=30)
    # ---- the instant every worker is simultaneously checked out ----
    peak_live = _live_count(db.db_path)
    peak_checked_out = len(checked_out)
    release.set()
    for t in threads:
        t.join(timeout=30)

    assert peak_checked_out <= _READ_POOL_MAX, (
        f"{peak_checked_out} connections checked out at once; the ceiling is "
        f"{_READ_POOL_MAX}. Peak is unbounded -- the pool bounds returns, not opens."
    )
    # +1 for the writer connection the store holder always holds.
    assert peak_live <= _READ_POOL_MAX + 1, (
        f"{peak_live} live connections at peak, ceiling is {_READ_POOL_MAX} (+1 writer)"
    )
    assert fell_back, "with n > ceiling some readers must degrade to the writer path"
    assert len(checked_out) + len(fell_back) == n, "every worker must be accounted for"


@pytest.mark.requires_wal
def test_exhausted_permits_fall_back_to_the_writer_connection(db):
    """Past the ceiling the read path degrades, it does not fail or block.

    A reader that cannot get a permit must serve from the locked writer
    connection. Blocking instead would convert descriptor exhaustion into a
    stall -- the same outage with a different stack trace.
    """
    from persistence.sqlite._state.readpool import _READ_POOL_MAX

    held = [db._checkout_read_conn() for _ in range(_READ_POOL_MAX)]
    assert all(c is not None for c in held), "the first _READ_POOL_MAX must succeed"
    try:
        assert db._checkout_read_conn() is None, "ceiling must refuse the next open"
        with db._read_ctx() as conn:
            assert conn is db._conn, "must fall back to the shared writer connection"
            assert conn.execute("SELECT 1").fetchone()[0] == 1, "fallback must work"
    finally:
        for c in held:
            db._close_read_conn(c)

    # Permits come back: the read path recovers once the burst drains.
    recovered = db._checkout_read_conn()
    assert recovered is not None, "permits must be released back after close"
    db._close_read_conn(recovered)


@pytest.mark.requires_wal
def test_permits_are_not_stranded_by_a_failed_open(db, monkeypatch):
    """A failed open must return its permit, or the ceiling ratchets to zero.

    A permit leaked per failure is not a transient error: it permanently
    shrinks the read path, so a burst of transient open failures would silently
    demote every later read to the writer lock for the life of the process.
    """
    import sqlite3 as _sqlite3

    from persistence.sqlite._state.readpool import _READ_POOL_MAX

    def boom(*a, **kw):
        raise _sqlite3.OperationalError("simulated open failure")

    monkeypatch.setattr(_holder, "_connect_tracked_db", boom)
    for _ in range(_READ_POOL_MAX * 3):
        assert db._get_read_conn() is None
        db._read_open_failed_at = 0.0    # defeat the backoff so every call opens
    monkeypatch.undo()

    db._read_open_failed_at = 0.0
    held = [db._checkout_read_conn() for _ in range(_READ_POOL_MAX)]
    try:
        assert all(c is not None for c in held), (
            "permits were stranded by failed opens -- the ceiling ratcheted down"
        )
    finally:
        for c in held:
            if c is not None:
                db._close_read_conn(c)


@pytest.mark.requires_wal
def test_close_returns_every_permit(db):
    """close() must release the permits its drained connections held."""
    from persistence.sqlite._state.readpool import _READ_POOL_MAX

    held = [db._checkout_read_conn() for _ in range(_READ_POOL_MAX)]
    for c in held:
        db._read_pool.put_nowait(c)
    assert db._read_pool.qsize() == _READ_POOL_MAX

    db.close()
    assert db._read_pool.qsize() == 0
    assert _live_count(db.db_path) == 0
    # BoundedSemaphore raises on over-release, so draining exactly
    # _READ_POOL_MAX permits proves close() released neither too few nor too
    # many.
    for _ in range(_READ_POOL_MAX):
        assert db._read_permits.acquire(blocking=False), "close() stranded a permit"
    assert not db._read_permits.acquire(blocking=False), "close() over-released"


# ── The ceiling belongs to the FILE, not to the store holder object (#98573) ──
#
# Every test above uses ONE store holder, which is exactly why the permit lived on
# the instance for a month without anyone noticing: a per-object cap looks
# bounded in every single-instance test and scales with deployment shape in
# production. A gateway holds at least two handles on one state.db --
# SessionStore and GatewayRunner opened independent ones per profile path --
# so peak descriptors were `instances x (1 + _READ_POOL_MAX)` and grew with the
# profile count until the process hit RLIMIT_NOFILE while staying alive.


@pytest.mark.requires_wal
def test_peak_is_bounded_across_two_holders_on_one_path(db):
    """Two handles on one file must share one read-connection ceiling."""
    from persistence.sqlite._state.readpool import _READ_POOL_MAX

    second = StoreHolder(db.db_path)
    try:
        n = 48
        ready = threading.Barrier(n + 1)
        release = threading.Event()
        checked_out = []
        lock = threading.Lock()

        def worker(i):
            target = db if i % 2 == 0 else second
            conn = target._checkout_read_conn()
            if conn is not None:
                with lock:
                    checked_out.append((target, conn))
            ready.wait(timeout=30)
            release.wait(timeout=30)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()

        ready.wait(timeout=30)
        peak_live = _live_count(db.db_path)
        peak_checked_out = len(checked_out)
        release.set()
        for t in threads:
            t.join(timeout=30)

        for target, conn in checked_out:
            target._close_read_conn(conn)

        assert peak_checked_out <= _READ_POOL_MAX, (
            f"{peak_checked_out} read connections checked out across two "
            f"holders; the ceiling is {_READ_POOL_MAX}. The permit is "
            f"per-instance again, so the fd budget scales with handle count."
        )
        # +2 for the writer connection each instance holds.
        assert peak_live <= _READ_POOL_MAX + 2, (
            f"{peak_live} live connections at peak against one file; ceiling is "
            f"{_READ_POOL_MAX} read (+2 writers)"
        )
    finally:
        second.close()


@pytest.mark.requires_wal
def test_idle_permits_are_reclaimed_from_a_peer_instance(db):
    """A peer's IDLE pooled connections must not starve a new handle.

    Permits are held for a connection's whole life, pooled-idle included, so
    sharing them per path without this would hand the whole budget to whichever
    handle warmed up first and demote every later one -- a cron job's transient
    store holder, a second profile's store -- to the locked writer connection for
    the life of the process. Trading one bug for a quieter one.
    """
    from persistence.sqlite._state.readpool import _READ_POOL_MAX

    # Warm every permit into db's IDLE pool.
    held = [db._checkout_read_conn() for _ in range(_READ_POOL_MAX)]
    assert all(c is not None for c in held)
    for c in held:
        db._read_pool.put_nowait(c)
    assert db._read_pool.qsize() == _READ_POOL_MAX
    assert not db._read_permits.acquire(blocking=False), "budget should be spent"

    second = StoreHolder(db.db_path)
    try:
        conn = second._checkout_read_conn()
        assert conn is not None, (
            "a peer holding only IDLE connections starved the new handle; "
            "the read path silently degraded to the writer lock"
        )
        assert db._read_pool.qsize() == _READ_POOL_MAX - 1, (
            "reclaim must close exactly one idle peer connection"
        )
        assert _live_count(db.db_path) <= _READ_POOL_MAX + 2
        second._close_read_conn(conn)
    finally:
        second.close()


# ── The process ceiling, and the descriptors this module does not own ──
#
# _READ_POOL_MAX bounds ONE file. A multiplexed gateway serves N profiles from
# one process and each has its own state.db, so a per-file ceiling still lets
# the cost grow with the profile count -- the per-instance bug one level out.
# And Hermes's SQLite descriptors are only ever a share of the fd table: the
# #98573 report is a process where ~20 state.db handles were the share that
# pushed httpx sockets and terminal subprocess pipes past 256, and the EMFILE
# surfaced in tools/terminal_tool.py, not here.


@pytest.mark.requires_wal
def test_peak_is_bounded_across_many_database_files(tmp_path, monkeypatch):
    """Read connections must be capped for the PROCESS, not just per file."""
    from persistence.sqlite._state.readpool import _READ_POOL_MAX, _READ_POOL_PROCESS_MIN

    _READ_POOL_PROCESS_MAX = _READ_POOL_PROCESS_MIN
    monkeypatch.setattr(readpool_module, "process_read_ceiling", lambda: _READ_POOL_PROCESS_MAX)

    n_files = (_READ_POOL_PROCESS_MAX // _READ_POOL_MAX) + 2
    dbs = []
    try:
        for i in range(n_files):
            d = StoreHolder(tmp_path / f"p{i}" / "state.db")
            create_session(d, "s1", "cli", model="m")
            append_message(d, "s1", role="user", content="graphiti")
            dbs.append(d)

        # Fill every pool, one file at a time.
        held = []
        for d in dbs:
            for _ in range(_READ_POOL_MAX):
                conn = d._checkout_read_conn()
                if conn is None:
                    break
                held.append((d, conn))

        assert len(held) <= _READ_POOL_PROCESS_MAX, (
            f"{len(held)} read connections open across {n_files} files; the "
            f"process ceiling is {_READ_POOL_PROCESS_MAX}. Per-file bounds "
            f"alone let the descriptor cost grow with the profile count."
        )
        assert len(held) > _READ_POOL_MAX, (
            "the process ceiling must be wider than one file's, or a "
            "multiplexed gateway serves every profile from the writer lock"
        )
        total_live = sum(_live_count(d.db_path) for d in dbs)
        assert total_live <= _READ_POOL_PROCESS_MAX + n_files, (
            f"{total_live} live connections process-wide (ceiling "
            f"{_READ_POOL_PROCESS_MAX} read + {n_files} writers)"
        )

        for d, conn in held:
            d._close_read_conn(conn)
    finally:
        for d in dbs:
            d.close()
        assert readpool_module._process_read_permits.acquire(), (
            "close() stranded a process permit"
        )
        readpool_module._process_read_permits.release()


@pytest.mark.requires_wal
def test_idle_connections_are_reclaimed_across_database_files(tmp_path, monkeypatch):
    """A quiet profile's idle connections must not starve the busy one."""
    from persistence.sqlite._state.readpool import _READ_POOL_MAX, _READ_POOL_PROCESS_MIN

    _READ_POOL_PROCESS_MAX = _READ_POOL_PROCESS_MIN
    monkeypatch.setattr(readpool_module, "process_read_ceiling", lambda: _READ_POOL_PROCESS_MAX)

    quiet = []
    try:
        # Saturate the process ceiling with IDLE connections on other files.
        for i in range(_READ_POOL_PROCESS_MAX // _READ_POOL_MAX):
            d = StoreHolder(tmp_path / f"q{i}" / "state.db")
            quiet.append(d)
            conns = [d._checkout_read_conn() for _ in range(_READ_POOL_MAX)]
            assert all(c is not None for c in conns)
            for c in conns:
                d._read_pool.put_nowait(c)

        busy = StoreHolder(tmp_path / "busy" / "state.db")
        quiet.append(busy)
        conn = busy._checkout_read_conn()
        assert conn is not None, (
            "idle connections on quiet profiles starved the profile being "
            "served; its reads silently fell back to the writer lock"
        )
        busy._close_read_conn(conn)
    finally:
        for d in quiet:
            d.close()


@pytest.mark.parametrize(("soft", "ceiling"), [(None, 256), (256, 24), (1024, 64), (4096, 256), (1 << 20, 256)])
def test_process_read_ceiling_follows_the_descriptor_limit(monkeypatch, soft, ceiling):
    """The process ceiling is a share of RLIMIT_NOFILE: the 256 a service manager hands out keeps the
    #98573 bound, while a raised limit lets a gateway with more profiles than 24 keep one idle reader per
    profile instead of closing one profile's to open another's on every read."""
    monkeypatch.setattr(readpool_module, "_fd_soft_limit", lambda: soft)
    assert readpool_module.process_read_ceiling() == ceiling


def test_process_permits_follow_a_limit_raised_after_import(monkeypatch):
    """The gateway raises its soft limit after this module is imported; permits must see the new ceiling."""
    permits = readpool_module._ProcessReadPermits()
    monkeypatch.setattr(readpool_module, "process_read_ceiling", lambda: 2)
    assert permits.acquire() and permits.acquire()
    assert not permits.acquire()
    monkeypatch.setattr(readpool_module, "process_read_ceiling", lambda: 3)
    assert permits.acquire()
    for _ in range(3):
        permits.release()
    with pytest.raises(ValueError):
        permits.release()


@pytest.mark.requires_wal
def test_many_profiles_reuse_their_idle_readers_under_a_raised_limit(tmp_path, monkeypatch):
    """More profiles than the historical ceiling of 24: once each profile has read once, reading
    them all again opens nothing (no profile's idle reader is closed to make room for another's)."""
    import hermes_cli.sqlite_safe_read as tracked

    monkeypatch.setattr(readpool_module, "_fd_soft_limit", lambda: 4096)
    dbs = []
    try:
        for i in range(30):
            d = StoreHolder(tmp_path / f"p{i}" / "state.db")
            create_session(d, "s1", "cli", model="m")
            dbs.append(d)
        for d in dbs:
            assert get_session(d, "s1") is not None
        opened = []
        real_connect = tracked.connect_tracked
        monkeypatch.setattr(tracked, "connect_tracked", lambda *a, **k: opened.append(a) or real_connect(*a, **k))
        for _ in range(2):
            for d in dbs:
                assert get_session(d, "s1") is not None
        assert opened == [], f"{len(opened)} read connections reopened across 30 warm profiles"
    finally:
        for d in dbs:
            d.close()


@pytest.mark.requires_wal
def test_the_store_read_longest_ago_gives_up_its_reader(tmp_path, monkeypatch):
    """At the ceiling a background read of a third store must not cost the chat in use its warm reader."""
    monkeypatch.setattr(readpool_module, "process_read_ceiling", lambda: 2)
    dbs = [StoreHolder(tmp_path / name / "state.db") for name in ("in_use", "quiet", "background")]
    in_use, quiet, background = dbs
    try:
        for d in dbs:
            create_session(d, "s1", "cli", model="m")
        for d in (in_use, quiet, in_use, background):
            assert get_session(d, "s1") is not None
        assert [d._read_pool.qsize() for d in dbs] == [1, 0, 1]
    finally:
        for d in dbs:
            d.close()


@pytest.mark.requires_wal
def test_no_read_connection_is_opened_without_descriptor_headroom(db, monkeypatch):
    """Low on fds, the read path yields to the rest of the process.

    The descriptors this module rations are shared with httpx sockets and
    subprocess pipes, and EMFILE lands on whoever asks next -- which in the
    report was terminal_tool, not SQLite.
    """
    from persistence.sqlite._state import readpool

    # Drain the pool so the next read must OPEN rather than reuse.
    while True:
        try:
            db._close_read_conn(db._read_pool.get_nowait())
        except queue.Empty:
            break

    monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: 256)
    monkeypatch.setattr(readpool, "_open_fd_count", lambda: 250)
    monkeypatch.setattr(readpool, "_fd_usage_cache", (0.0, None))

    assert db._get_read_conn() is None, "a read connection was opened with 6 fds left"
    # The read still has to work -- degradation, not failure.
    assert get_session(db, "s1") is not None
    assert readpool._read_open_denied_fd_headroom > 0, (
        "the guard fired without leaving a trace to diagnose it from"
    )

    monkeypatch.setattr(readpool, "_open_fd_count", lambda: 10)
    monkeypatch.setattr(readpool, "_fd_usage_cache", (0.0, None))
    conn = db._get_read_conn()
    assert conn is not None, "headroom returned but the read path stayed degraded"
    db._close_read_conn(conn)


@pytest.mark.requires_wal
def test_a_burst_of_first_reads_counts_its_own_opens(tmp_path, monkeypatch):
    """Many profiles read at once inside one cached count: together they still leave the reserve alone."""
    monkeypatch.setattr(readpool_module, "_fd_soft_limit", lambda: 1024)
    monkeypatch.setattr(readpool_module, "_open_fd_count", lambda: 940)  # room for 20 descriptors above the reserve
    monkeypatch.setattr(readpool_module, "_FD_USAGE_CACHE_SECONDS", 3600.0)
    dbs = [StoreHolder(tmp_path / f"p{i}" / "state.db") for i in range(20)]
    try:
        for d in dbs:
            while not d._read_pool.empty():
                d._close_read_conn(d._read_pool.get_nowait())
        monkeypatch.setattr(readpool_module, "_fd_usage_cache", (0.0, None))
        opened = [d._get_read_conn() for d in dbs]
        assert sum(conn is not None for conn in opened) == 10
        for d, conn in zip(dbs, opened):
            if conn is not None:
                d._close_read_conn(conn)
    finally:
        for d in dbs:
            d.close()


def test_fd_headroom_guard_fails_open_where_it_cannot_measure(monkeypatch):
    """No RLIMIT_NOFILE (Windows) means unmeasurable, not tight."""
    from persistence.sqlite._state import readpool

    monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: None)
    assert readpool._fd_headroom_ok() is True

    # A probe that could not get a descriptor of its own is evidence, not
    # absence of evidence.
    monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: 256)
    monkeypatch.setattr(readpool, "_open_fd_count", lambda: -1)
    monkeypatch.setattr(readpool, "_fd_usage_cache", (0.0, None))
    assert readpool._fd_headroom_ok() is False


def test_fd_soft_limit_fails_open_for_importable_resource_stub(monkeypatch):
    """An importable ``resource`` without ``getrlimit`` (third-party Windows stub,
    #111877) must read as "unmeasurable", not abort every session read."""
    import sys
    import types

    monkeypatch.setitem(sys.modules, "resource", types.ModuleType("resource"))

    assert readpool_module._fd_soft_limit() is None
    assert readpool_module._fd_headroom_ok() is True


@pytest.mark.platforms("windows")
def test_fd_soft_limit_remembers_a_missing_resource_module(monkeypatch):
    """Where ``resource`` does not exist (Windows), the failed import is attempted once.

    Python does not cache a failed import, so re-trying it on every read-connection
    checkout walked sys.path under the import lock from every reader thread (#143256).
    A finder at the END of sys.meta_path only sees lookups every real finder failed."""
    import sys

    from persistence.sqlite._state import readpool

    attempts = []

    class _RecordMisses:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "resource":
                attempts.append(name)

    monkeypatch.setattr(readpool, "_resource_unavailable", False)
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, _RecordMisses])
    for _ in range(50):
        assert readpool._fd_soft_limit() is None
    assert attempts == ["resource"]


@pytest.mark.requires_wal
def test_duplicate_handles_on_one_path_are_reported(db, caplog):
    """The one-shot warning must identify earlier holders, not just the last opener."""
    import logging
    import re

    from persistence.sqlite._state.readpool import _HANDLES_PER_PATH_WARN

    def open_extra_handle():
        return StoreHolder(db.db_path)

    def open_read_only_attach():
        return StoreHolder(db.db_path, read_only=True)

    extra = []
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            # A read-only attach is outside the count (#110934); it must be outside the list too.
            extra.append(open_read_only_attach())
            for _ in range(_HANDLES_PER_PATH_WARN + 1):
                extra.append(open_extra_handle())
        warnings = [
            r.getMessage()
            for r in caplog.records
            if "live SessionDB handles on" in r.getMessage()
        ]
        assert len(warnings) == 1
        warning = warnings[0]
        assert f"{_HANDLES_PER_PATH_WARN + 1} live SessionDB handles on {db.db_path}" in warning
        # The fixture returned before any duplicate was opened. Its creation
        # site must still be available when another caller triggers the warning.
        assert re.search(rf"{re.escape(__name__)}\.db:\d+", warning)
        assert len(re.findall(rf"{re.escape(__name__)}\.open_extra_handle:\d+", warning)) == _HANDLES_PER_PATH_WARN
        assert "open_read_only_attach" not in warning, "listed a holder the count excludes"
    finally:
        for d in extra:
            d.close()


@pytest.mark.requires_wal
def test_read_only_handles_do_not_count_toward_the_duplicate_writer_warning(db, caplog):
    """The warning names the cost of WRITER handles (writer connection, write lock, close-time
    checkpoint). Read-only attaches are the sanctioned per-request shape for dashboard routers
    and CLI lookups, so any number of them must stay silent (#100896)."""
    import logging

    from persistence.sqlite._state.readpool import _HANDLES_PER_PATH_WARN

    extra = []
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            for _ in range(_HANDLES_PER_PATH_WARN + 2):
                extra.append(StoreHolder(db.db_path, read_only=True))
        assert not any(
            "live SessionDB handles on" in r.getMessage() for r in caplog.records
        ), "read-only attaches were counted as duplicate writers"
    finally:
        for d in extra:
            d.close()


def test_handle_diagnostics_do_not_retain_the_creators_frame(tmp_path):
    """Remembering where a handle opened must not retain its caller's locals."""
    import gc
    import weakref

    class Context:
        pass

    def open_handle():
        context = Context()
        return StoreHolder(tmp_path / "state.db"), weakref.ref(context)

    handle, context_ref = open_handle()
    try:
        gc.collect()
        assert context_ref() is None
    finally:
        handle.close()


def test_handle_diagnostics_unavailable_does_not_block_database(tmp_path, monkeypatch):
    """An audit hook denying frame access must not deny session storage."""
    from types import SimpleNamespace

    def deny_frame_access(depth):
        raise PermissionError("frame access denied")

    # Replace only this module's sys reference; pytest/logging keep the real one.
    module_sys = SimpleNamespace(**vars(_holder.sys))
    module_sys._getframe = deny_frame_access
    monkeypatch.setattr(_holder, "sys", module_sys)

    with StoreHolder(tmp_path / "state.db") as handle:
        create_session(handle, "available", "cli", model="m")
        assert get_session(handle, "available")["id"] == "available"
        assert handle._creation_site == "unknown"


@pytest.mark.requires_wal
def test_closed_handles_do_not_count_toward_duplicate_writer_warning(db, caplog):
    """Closing a writer releases its duplicate-writer diagnostic membership."""
    import logging

    from persistence.sqlite._state.readpool import _HANDLES_PER_PATH_WARN

    closed = [StoreHolder(db.db_path) for _ in range(_HANDLES_PER_PATH_WARN - 1)]
    for handle in closed:
        handle.close()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        survivor = StoreHolder(db.db_path)
    try:
        assert not any(
            "live SessionDB handles on" in record.getMessage() for record in caplog.records
        ), "closed writers were retained as live duplicate handles"
    finally:
        survivor.close()


def test_failed_initialization_does_not_register_duplicate_writer_handle(db, monkeypatch):
    """A constructor that raises before opening must never join the handle budget."""
    budget = readpool_module._read_budget_for(db.db_path)
    registered = []
    original_register = budget.register

    def remember_register(handle):
        registered.append(handle)
        original_register(handle)

    def fail_open_writer(self):
        raise sqlite3.OperationalError("injected initialization failure")

    monkeypatch.setattr(budget, "register", remember_register)
    monkeypatch.setattr(StoreHolder, "_open_writer", fail_open_writer)

    with pytest.raises(sqlite3.OperationalError, match="injected initialization failure"):
        StoreHolder(db.db_path)

    assert registered == []
