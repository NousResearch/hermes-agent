"""Overflow readers wait briefly for a returned pooled slot instead of immediately
hijacking the writer mutex, nested reads reuse their thread's connection without
self-deadlocking, and fallback reads under ``_lock`` name their caller on ``_writer_owner``."""

import logging
import threading

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import readpool as readpool_mod
from persistence.sqlite._state.write import WriterMutexTimeout, describe_site
from persistence.sqlite.conversation._store.sessions import create_session, get_session


@pytest.fixture()
def db(tmp_path):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "s1", "test")
    yield handle
    handle.close()


def test_overflow_reader_waits_for_pooled_slot_instead_of_taking_writer_lock(db, monkeypatch, caplog):
    """When all ``_READ_POOL_MAX`` connections are checked out AND the writer mutex is held,
    an arriving reader waits for a returned pooled connection instead of immediately falling
    back onto the locked writer connection."""
    held_conns = [db._checkout_read_conn() for _ in range(readpool_mod._READ_POOL_MAX)]
    assert all(c is not None for c in held_conns)

    entered_wait = threading.Event()
    real_wait = readpool_mod.wait_for_slot_since

    def tracked_wait(seen_gen, timeout_s):
        entered_wait.set()
        return real_wait(seen_gen, timeout_s)

    monkeypatch.setattr(readpool_mod, "wait_for_slot_since", tracked_wait)

    reader_done = threading.Event()
    reader_result = []
    writer_locked = threading.Event()
    release_writer = threading.Event()

    def hold_writer():
        with db._lock:
            writer_locked.set()
            release_writer.wait(timeout=5.0)

    def overflow_reader():
        reader_result.append(get_session(db, "s1"))
        reader_done.set()

    wt = threading.Thread(target=hold_writer)
    rt = threading.Thread(target=overflow_reader)
    getattr(readpool_mod, "_pool_exhaustion_warned_at", {}).clear()
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            wt.start()
            assert writer_locked.wait(timeout=2.0)
            rt.start()
            assert entered_wait.wait(timeout=2.0)
            conn = held_conns.pop()
            db._read_pool.put_nowait(conn)
            db._read_budget.notify_slot_returned()
            # Reader finishes on the pooled connection EVEN WHILE the writer lock is still held.
            assert reader_done.wait(timeout=2.0)
            assert reader_result and reader_result[0] is not None
    finally:
        release_writer.set()
        wt.join(timeout=5.0)
        rt.join(timeout=5.0)
        for c in held_conns:
            db._close_read_conn(c)

    warnings = [r for r in caplog.records if "read pool at capacity" in r.getMessage()]
    assert warnings == []


def test_nested_read_ctx_reuses_thread_connection_without_deadlock(db):
    """A thread holding a pooled read connection reuses it on nested ``_read_ctx()`` calls
    even when every other permit is checked out (no second permit, no self-deadlock)."""
    held_conns = [db._checkout_read_conn() for _ in range(readpool_mod._READ_POOL_MAX - 1)]
    assert all(c is not None for c in held_conns)
    try:
        with db._read_ctx() as outer:
            with db._read_ctx() as inner:
                assert inner is outer
                assert inner.execute("SELECT id FROM sessions WHERE id = 's1'").fetchone()[0] == "s1"
    finally:
        for c in held_conns:
            db._close_read_conn(c)


def test_fallback_read_on_writer_lock_names_reader_in_writer_owner(db, monkeypatch, caplog):
    """When a read genuinely degrades to ``_lock``, ``_writer_owner`` names the reader site
    so a timed-out writer reports the actual reader instead of 'an untracked holder'."""
    monkeypatch.setattr(db, "_wal_active", True)
    monkeypatch.setattr(db._read_budget, "acquire", lambda requester: False)
    monkeypatch.setattr(readpool_mod, "_READ_POOL_WAIT_S", 0.0)
    monkeypatch.setattr(db, "_WRITE_PATIENCE_S", 0.05)

    inside_read = threading.Event()
    release_read = threading.Event()
    observed_owner = []

    def slow_fallback_reader():
        with db._read_ctx() as conn:
            observed_owner.append(db._writer_owner)
            inside_read.set()
            release_read.wait(timeout=5.0)
            conn.execute("SELECT 1").fetchone()

    rt = threading.Thread(target=slow_fallback_reader, name="test-fallback-reader")
    rt.start()
    try:
        assert inside_read.wait(timeout=2.0)
        assert observed_owner and observed_owner[0] is not None
        owner_thread, owner_site, _ = observed_owner[0]
        assert owner_thread == "test-fallback-reader"
        assert "slow_fallback_reader" in describe_site(owner_site)

        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            with pytest.raises(WriterMutexTimeout):
                db._execute_write(lambda conn: None)
    finally:
        release_read.set()
        rt.join(timeout=5.0)

    owner_logs = [r.getMessage() for r in caplog.records if "writer mutex unavailable" in r.getMessage()]
    assert owner_logs
    assert "slow_fallback_reader" in owner_logs[0]
    assert "untracked holder" not in owner_logs[0]


def test_returned_slot_before_wait_is_not_lost():
    """Returning a slot after capturing ``slot_generation()`` and before calling
    ``wait_for_slot_since()`` wakes immediately with zero lost wakeup."""
    gen = readpool_mod.slot_generation()
    readpool_mod.notify_slot_returned()
    assert readpool_mod.wait_for_slot_since(gen, 0.0) is True


def test_overlapping_same_thread_read_ctx_refcount(db):
    """If two overlapping ``_read_ctx()`` contexts on the same thread exit in acquisition
    order, the shared connection stays checked out until the last context exits."""
    cm1 = db._read_ctx()
    cm2 = db._read_ctx()
    c1 = cm1.__enter__()
    c2 = cm2.__enter__()
    assert c1 is c2
    cm1.__exit__(None, None, None)
    # Pool must still be empty because cm2 still holds a lease on the shared connection.
    assert db._read_pool.empty()
    assert c2.execute("SELECT id FROM sessions WHERE id = 's1'").fetchone()[0] == "s1"
    cm2.__exit__(None, None, None)
    assert not db._read_pool.empty()
