"""A different process owns the WAL write slot, not the local reader's mutex."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from persistence.core.context import foreground
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.write import WriteAttempt


def _own_wal(path, ready, release):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        ready.set()
        assert release.wait(30)
        conn.rollback()


def test_foreign_writer_yields_local_mutex_before_retry(tmp_path, monkeypatch):
    ctx = get_context("spawn")
    ready, release, started = ctx.Event(), ctx.Event(), ctx.Event()
    with closing(StoreHolder(tmp_path / "state.db")) as db, ThreadPoolExecutor(1) as pool:
        if not db._wal_active:
            pytest.skip("needs WAL")
        db.set_meta("phase", "before")
        assert db._conn is not None
        db._conn.execute("PRAGMA busy_timeout=10000")
        # Force the long-hold phase without waiting two seconds in every test run.
        monkeypatch.setattr(db, "_WRITE_RETRY_SLOW_AFTER_S", 0)
        waits = []
        jitter = SimpleNamespace(uniform=lambda low, high: waits.append((low, high)) or high)
        monkeypatch.setattr("persistence.sqlite._holder.random", jitter)
        child = ctx.Process(target=_own_wal, args=(db.db_path, ready, release))
        child.start()
        calls = []

        def update(conn):
            calls.append(conn.execute("PRAGMA busy_timeout").fetchone()[0])
            conn.execute("UPDATE state_meta SET value='after' WHERE key='phase'")

        try:
            assert ready.wait(10)
            db._conn.set_trace_callback(lambda sql: started.set() if sql == "BEGIN IMMEDIATE" else None)
            pending = pool.submit(db._execute_write, update)
            assert started.wait(5)
            assert db._lock.acquire(timeout=3), "sibling write monopolized local mutex"
            try:
                assert db._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
            finally:
                db._lock.release()
            assert foreground(db.get_meta)("phase") == "before"
            assert not pending.done() and not calls
        finally:
            release.set()
            child.join(5)
            if child.is_alive():
                child.kill()
                child.join(5)
        assert child.exitcode == 0
        pending.result(timeout=5)
        assert calls == [10000]
        assert waits and set(waits) == {db._WAL_BEGIN_RETRY_S}
        assert db.get_meta("phase") == "after"


@pytest.mark.parametrize("wal, timeout", [(True, 0), (False, 1000)])
def test_begin_keeps_nowait_and_rollback_journal_policy(wal, timeout):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(f"PRAGMA busy_timeout={timeout}")
        statements = []
        conn.set_trace_callback(statements.append)
        attempt = WriteAttempt()
        attempt.begin(SimpleNamespace(_wal_active=wal), conn, 0)
        assert not attempt.sliced_begin
        assert conn.in_transaction
        assert not any("busy_timeout=" in sql for sql in statements)
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
        conn.rollback()


@pytest.mark.parametrize("busy,denials", [(True, 0), (False, 0), (False, 1), (False, 2)])
def test_failed_restore_preserves_begin_error_and_discards_writer(tmp_path, busy, denials, monkeypatch):
    with closing(StoreHolder(tmp_path / "state.db")) as db, closing(sqlite3.connect(db.db_path)) as other:
        if not db._wal_active:
            pytest.skip("needs WAL")
        conn = db._conn
        assert conn is not None
        original = conn.execute("PRAGMA busy_timeout").fetchone()[0]

        rollback_attempts = []

        def deny_restore(action, key, value, *_):
            if action == sqlite3.SQLITE_TRANSACTION and key == "ROLLBACK":
                rollback_attempts.append(key)
                if len(rollback_attempts) <= denials:
                    return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_PRAGMA and key == "busy_timeout" and value == str(original):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(deny_restore)
        pinned = []
        with monkeypatch.context() as m, closing(conn):
            if busy:
                other.execute("BEGIN IMMEDIATE")
            else:
                # Simulate quarantine on a runtime that must retain the handle unclosed.
                m.setattr(StoreHolder, "_quarantine_reason", lambda self: "test quarantine")
                m.setattr("persistence.sqlite._holder._close_time_checkpoint_configurable", lambda: False)
                m.setattr(db, "_retire_connection", pinned.append)
            error = RuntimeError if denials == 2 else sqlite3.DatabaseError
            message = "retry close" if denials == 2 else ("locked" if busy else "not authorized")
            with pytest.raises(error, match=message):
                db._execute_write(lambda _: pytest.fail("must not run"), patience_s=0)
            if denials == 2:
                assert db._conn is conn
                db.close()
            if not busy:
                assert pinned == [conn]
                assert len(rollback_attempts) == denials + 1
                assert not conn.in_transaction
                other.execute("BEGIN IMMEDIATE")
            other.rollback()
        assert db._conn is None
        if denials == 2:
            return  # explicitly closed above
        db.set_meta("reuse", "fresh")
        assert db.get_meta("reuse") == "fresh"
        assert db._conn is not conn


@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("sibling", [False, True])
def test_queued_writer_rechecks_quarantine_under_mutex(tmp_path, monkeypatch, detach, sibling):
    from threading import Event

    from persistence.sqlite._schema import _enter_fts_fail_open
    from persistence.sqlite._state.errors import StateDbCorruptError
    from persistence.sqlite._state.health import mark_storage_corrupt

    with closing(StoreHolder(tmp_path / "state.db")) as db, ThreadPoolExecutor(1) as pool:
        checked = Event()
        original = db._raise_if_db_corrupt
        statements = []
        db._conn.set_trace_callback(statements.append)

        def check(**kwargs):
            original(**kwargs)
            checked.set()

        monkeypatch.setattr(db, "_raise_if_db_corrupt", check)
        with db._lock:
            if detach:
                if not db._fts_enabled:
                    pytest.skip("needs FTS")
                error = sqlite3.DatabaseError("fts5: corruption in messages_fts")
                error.sqlite_errorcode = sqlite3.SQLITE_CORRUPT_VTAB
                pending = pool.submit(_enter_fts_fail_open, db, error)
            else:
                pending = pool.submit(db._execute_write, lambda _: None)
            assert checked.wait(5)
            if sibling:
                mark_storage_corrupt(db.db_path, "database disk image is malformed")
            else:
                db._db_corrupt = True
        with pytest.raises(StateDbCorruptError):
            pending.result(timeout=5)
        assert "BEGIN IMMEDIATE" not in statements


def test_failed_rollback_keeps_writer_for_corruption_quarantine(tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as db:
        conn = db._conn
        assert conn is not None

        def deny_rollback(action, key, *_):
            if action == sqlite3.SQLITE_TRANSACTION and key == "ROLLBACK":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def corrupt(writer):
            writer.set_authorizer(deny_rollback)
            raise sqlite3.DatabaseError("database disk image is malformed")

        with pytest.raises(sqlite3.DatabaseError):
            db._execute_write(corrupt)
        assert db._db_corrupt
        assert db._conn is conn
        conn.set_authorizer(None)
        conn.rollback()


@pytest.mark.parametrize("phase", ["begin", "restore"])
def test_failed_restore_quarantines_corruption_before_close(tmp_path, phase):
    with closing(StoreHolder(tmp_path / "state.db")) as db:
        if not db._wal_active:
            pytest.skip("needs WAL")
        conn = db._conn
        original = conn.execute("PRAGMA busy_timeout").fetchone()[0]

        class BrokenWriter:
            def __getattr__(self, name):
                return getattr(conn, name)

            def execute(self, sql, *args):
                if phase == "begin" and sql == "BEGIN IMMEDIATE":
                    raise sqlite3.DatabaseError("database disk image is malformed")
                if sql == f"PRAGMA busy_timeout={original}":
                    if phase == "restore":
                        raise sqlite3.DatabaseError("database disk image is malformed")
                    raise sqlite3.DatabaseError("restore failed")
                return conn.execute(sql, *args)

        db._conn = writer = BrokenWriter()
        with pytest.raises(sqlite3.DatabaseError):
            db._execute_write(lambda _: pytest.fail("must not run"))
        assert db._db_corrupt
        assert db._conn is writer
        assert not conn.in_transaction


@pytest.mark.parametrize("close_fails", [False, True])
def test_restore_interrupt_wins_over_busy_begin(close_fails):
    class InterruptedRestore(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "BEGIN IMMEDIATE":
                raise sqlite3.OperationalError("database is locked")
            if sql == "PRAGMA busy_timeout=1000":
                raise KeyboardInterrupt
            return super().execute(sql, *args)

    with closing(sqlite3.connect(":memory:", timeout=1, factory=InterruptedRestore)) as conn:
        def close_writer():
            conn.close()
            if close_fails:
                raise RuntimeError("retirement failed")

        holder = SimpleNamespace(
            _wal_active=True, _close_writer_locked=close_writer,
            _is_structural_corruption_error=StoreHolder._is_structural_corruption_error,
        )
        with pytest.raises(KeyboardInterrupt):
            WriteAttempt().begin(holder, conn, 0)
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
