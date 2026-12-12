"""The read-only holder must not serialize every read on its one connection (t_61a77c18).

The serve browse pool (``persistence_assembly.open_browse_reader``) keeps ONE read-only
``StoreHolder`` per state.db and hands that same store to every request. A read-only holder
never opened pooled readers (``_get_read_conn`` / ``_checkout_read_conn`` excluded
``self.read_only``), so every statement every request ran took the deliberate-degradation
path in ``_read_ctx``: ``with self._lock`` around the holder's single mode=ro connection.
Concurrent WAL readers — which never conflict — became a convoy: measured 0.64x throughput
scaling at 8 concurrent reads against the live 3.48 GB code-monkey store (mean /api/sessions
latency 9–10 s, p95 pinned at the 30 s histogram ceiling, 18% of gateway service time).

The contract pinned here: on a CONFIRMED-WAL store a read-only holder joins the same bounded
read pool as a writable holder (permits, ceilings and fd-headroom gate included), but only
UNDER CONTENTION — uncontended reads stay on the holder's own single connection (the browse
pool's one-open-per-store cost model), overlapping reads really overlap on distinct
connections, and every existing degrade path (no permit, DELETE journal mode) still falls
back to the locked single connection exactly as before.
"""

import threading

import pytest
import sqlite3

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.readpool import _READ_POOL_MAX
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture()
def db(tmp_path):
    d = StoreHolder(tmp_path / "state.db")
    create_session(d, "s1", "cli", model="m")
    for i in range(20):
        append_message(d, "s1", role="user", content=f"message number {i}")
    yield d
    d.close()


def _open_ro(db):
    ro = StoreHolder(db.db_path, read_only=True)
    return ro


@pytest.mark.requires_wal
def test_read_only_holder_confirms_wal_and_borrows_pooled_readers(db):
    """A read-only attach on a WAL store confirms the mode and uses the read pool.

    Today the pool is refused outright (``or self.read_only``), so the browse-convoy's
    only read connection stays the locked one.
    """
    ro = _open_ro(db)
    try:
        assert ro._wal_active is True, "read-only attach never confirmed the WAL header"
        conn = ro._checkout_read_conn()
        assert conn is not None, "read-only holder refused the read pool"
        try:
            assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
        finally:
            ro._read_pool.put_nowait(conn)
        # Lifo reuse: the next borrow is the same connection, not a fresh open.
        again = ro._checkout_read_conn()
        try:
            assert again is conn
        finally:
            if again is not None:
                ro._read_pool.put_nowait(again)
    finally:
        ro.close()


@pytest.mark.requires_wal
def test_two_reads_on_one_read_only_holder_overlap(db):
    """While one thread holds a pooled read, a second thread gets a DIFFERENT connection
    instead of blocking on the holder lock. Serialized today: the second context waits
    on ``self._lock`` for the first to finish."""
    ro = _open_ro(db)
    held = threading.Event()
    release = threading.Event()
    got = threading.Event()
    conns = {}
    errors = []

    def reader_a():
        try:
            with ro._read_ctx() as conn:
                conn.execute("SELECT count(*) FROM sessions").fetchone()
                conns["a"] = conn
                held.set()
                release.wait(5)
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
            held.set()

    def reader_b():
        try:
            with ro._read_ctx() as conn:
                conns["b"] = conn
                got.set()
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
            got.set()

    ta = threading.Thread(target=reader_a)
    tb = threading.Thread(target=reader_b)
    try:
        ta.start()
        assert held.wait(5), "reader A never acquired the read path"
        tb.start()
        assert got.wait(1.5), "reader B serialized behind reader A's holder lock"
        assert not errors, f"readers raised: {errors!r}"
        assert conns["b"] is not conns["a"], "both readers share the one connection"
    finally:
        release.set()
        ta.join(5)
        tb.join(5)
        ro.close()


@pytest.mark.requires_wal
def test_read_only_holder_without_permits_degrades_to_locked_connection(db, monkeypatch):
    """The degradation contract is unchanged: no permit -> no pooled open, and the read
    still succeeds on the holder's own locked mode=ro connection."""
    ro = _open_ro(db)
    try:
        monkeypatch.setattr(ro._read_budget, "acquire", lambda requester: False)
        assert ro._get_read_conn() is None, "opened a pooled reader without a permit"
        with ro._read_ctx() as conn:
            assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
    finally:
        ro.close()


def test_read_only_attach_on_delete_mode_store_does_not_pool(tmp_path):
    """Fail-closed like the writable path (test_wal_active_confirmed, #86515): with the
    header not confirming WAL, a read-only attach must keep every read on the locked
    connection — a mode=ro reader under a rollback journal hits SQLITE_BUSY storms."""
    path = tmp_path / "state.db"
    db = StoreHolder(path)
    create_session(db, "s1", "cli")
    db.close()
    offline = sqlite3.connect(str(path))
    assert offline.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() == "delete"
    offline.close()

    ro = StoreHolder(path, read_only=True)
    try:
        assert ro._wal_active is False
        assert ro._checkout_read_conn() is None, "pooled readers enabled on a DELETE-mode store"
        with ro._read_ctx() as conn:
            assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
    finally:
        ro.close()


@pytest.mark.requires_wal
def test_read_only_holder_pool_is_bounded(db):
    """Contention opens leaders, never past the pool's ceiling: staggered readers escalate
    one by one (each sees the previous read holding the connection), and _READ_POOL_MAX
    simultaneous readers get _READ_POOL_MAX DISTINCT connections at most — the EMFILE
    guard applies to read-only holders too."""
    ro = _open_ro(db)
    conns = []
    lock = threading.Lock()
    inside = threading.Barrier(_READ_POOL_MAX)

    def reader(entered: threading.Event) -> None:
        with ro._read_ctx() as conn:
            with lock:
                conns.append(id(conn))
            entered.set()  # announced from INSIDE: the read path is held from here on
            inside.wait(5)  # all readers are inside at once (peak)
            conn.execute("SELECT count(*) FROM sessions").fetchone()

    try:
        threads = []
        for _ in range(_READ_POOL_MAX):
            entered = threading.Event()
            t = threading.Thread(target=reader, args=(entered,))
            threads.append(t)
            t.start()
            # Event-driven stagger: the next reader starts only after the
            # previous one is confirmed inside the read path, so every
            # escalation decision observes live contention — deterministic,
            # no wall-clock assumption.
            assert entered.wait(5), "reader never entered the read path"
        for t in threads:
            t.join(10)
        assert not any(t.is_alive() for t in threads), "readers wedged"
        assert len(conns) == _READ_POOL_MAX
        assert len(set(conns)) == _READ_POOL_MAX, "contended readers did not get their own connections"
        import hermes_cli.sqlite_safe_read as mod
        with mod._live_lock:
            live = mod._live_connections.get(mod._key(db.db_path), 0)
        # Per-file registry total: the writable fixture holder's connection + this
        # read-only holder's own connection + at most _READ_POOL_MAX - 1 pooled leaders
        # (the first reader answers from the holder's own connection under the gate).
        assert live <= _READ_POOL_MAX + 2, f"read-only holder opened {live} connections on one file"
    finally:
        ro.close()


@pytest.mark.requires_wal
def test_uncontended_reads_never_open_a_second_connection(db):
    """The browse pool's one-open-per-store contract: ten sequential reads on a fresh
    read-only holder stay on its own connection — an idle store pays no pooled reader
    (the fence t_browse_reader_pool counts at the door level)."""
    ro = _open_ro(db)
    import hermes_cli.sqlite_safe_read as mod
    key = mod._key(db.db_path)
    try:
        for _ in range(10):
            with ro._read_ctx() as conn:
                conn.execute("SELECT count(*) FROM sessions").fetchone()
        assert ro._read_pool.empty(), "uncontended reads escalated to the pool"
        with mod._live_lock:
            live = mod._live_connections.get(key, 0)
        # writer fixture holder's connection + this read-only holder's own, nothing else
        assert live <= 2, f"uncontended read-only holder opened {live} connections on one file"
    finally:
        ro.close()
