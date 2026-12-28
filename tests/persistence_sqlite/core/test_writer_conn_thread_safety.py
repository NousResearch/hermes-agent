"""Cross-thread races on the shared writer connection (2026-08-20 incident).

The store holder shares ONE writer connection (``check_same_thread=False``)
guarded by ``self._lock``.  A handful of read-only methods executed
statements on that same connection object WITHOUT taking the lock
(``get_compression_lock_holder``, ``list_pending_handoffs``,
``get_handoff_state``, and the no-op fast path of
``clear_session_activity_labels``).  When one of those SELECTs raced a
turn-boundary ``append_messages_batch`` on the same connection, CPython's
sqlite3 layer raised a bare ``SystemError`` ("<Connection> returned NULL
without setting an exception"): which is NOT a ``sqlite3.Error``, so it
escaped ``_execute_write``'s entire retry net and destroyed the user's
turn as ``session_persistence_failed``.

Two independent layers are asserted here:

1. The unlocked readers now route through ``_read_ctx()`` (per-thread
   read-only connections under WAL), so hammering them concurrently with
   turn-shaped batch writes must produce ZERO errors on either side.
2. Exactly-once containment: a bare ``SystemError`` inside the transaction
   callback is never replayed, while post-commit maintenance failures are
   logged without invalidating the already-durable write.
"""

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message, append_messages_batch, get_messages
from persistence.sqlite.conversation._store.sessions import (
    clear_session_activity_labels, create_session, get_session,
)
from tests.persistence_sqlite.core._lent_store import lent_store


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(StoreHolder, "_WRITE_PATIENCE_S", 2.0)
    monkeypatch.setattr(StoreHolder, "_WRITE_RETRY_MIN_S", 0.001)
    monkeypatch.setattr(StoreHolder, "_WRITE_RETRY_MAX_S", 0.005)
    d = StoreHolder(tmp_path / "state.db")
    yield d
    d.close()


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("reader", [False, True], ids=["writer", "pooled-reader"])
def test_statement_is_prepared_again_after_thread_handoff(db, reader):
    """#178060: observe preparation directly, without waiting for a native crash."""
    prepared = []

    def authorize(action, *_):
        if action == sqlite3.SQLITE_SELECT:
            prepared.append(threading.get_ident())
        return sqlite3.SQLITE_OK

    def query(conn, value):
        if not prepared:
            conn.set_authorizer(authorize)
        return conn.execute("SELECT ? AS handoff", (value,)).fetchone()[0]

    def run(value):
        if reader:
            with db._read_ctx(pooled_only=True) as conn:
                assert conn is not None
                return query(conn, value)
        return db._execute_write(lambda conn: query(conn, value))

    assert run(1) == 1
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(run, 2).result(timeout=10) == 2
    assert len(set(prepared)) == 2


class TestConcurrentReadersDoNotRaceTheWriter:
    """Layer 1: the formerly-unlocked readers, hammered against batch writes.

    Before the fix this reproduced the production ``SystemError`` within a
    few seconds on every run (each reader independently); after routing the
    readers through ``_read_ctx()`` the writer and readers touch different
    connection objects and the race is structurally gone.
    """

    def _run_race(self, db, reader_fn, duration_s=3.0):
        sid = create_session(db, "race-sess", "test")
        errors = []
        stop = threading.Event()

        def writer():
            n = 0
            while not stop.is_set():
                try:
                    append_messages_batch(db, sid, [
                        {"role": "user", "content": f'u{n:d}'},
                        {"role": "assistant", "content": f'a{n:d}'},
                        {"role": "tool", "content": f't{n:d}',
                         "tool_name": "x", "tool_call_id": f'c{n:d}'},
                    ])
                    n += 1
                except Exception as exc:
                    errors.append(("writer", type(exc).__name__, str(exc)))
                    stop.set()
                    return

        def reader():
            while not stop.is_set():
                try:
                    reader_fn(db, sid)
                except Exception as exc:
                    errors.append(("reader", type(exc).__name__, str(exc)))
                    stop.set()
                    return

        threads = [threading.Thread(target=writer)] + [
            threading.Thread(target=reader) for _ in range(3)
        ]
        for t in threads:
            t.start()
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline and not stop.is_set():
            time.sleep(0.05)
        stop.set()
        for t in threads:
            t.join(timeout=10)
        return errors

    def test_compression_lock_holder_reads_race_free(self, db):
        coordination = lent_store(db).coordination
        errors = self._run_race(
            db, lambda d, sid: coordination.get_compression_lock_holder(session_id=sid)
        )
        assert errors == []

    def test_pending_handoff_reads_race_free(self, db):
        coordination = lent_store(db).coordination
        errors = self._run_race(
            db, lambda d, sid: (coordination.list_pending_handoffs(),
                                coordination.get_handoff(session_id=sid))
        )
        assert errors == []

    def test_activity_label_noop_fast_path_race_free(self, db):
        errors = self._run_race(
            db, lambda d, sid: clear_session_activity_labels(d, sid)
        )
        assert errors == []



class TestSystemErrorTransactionBoundary:
    """A bare SystemError must never replay an ambiguous write."""

    def test_matching_error_inside_callback_is_not_replayed(self, db):
        calls = {"n": 0}

        def broken(_conn):
            calls["n"] += 1
            raise SystemError(
                "<TrackedConnection object at 0x0> returned NULL "
                "without setting an exception"
            )

        with pytest.raises(SystemError, match="returned NULL"):
            db._execute_write(broken)
        assert calls["n"] == 1

    def test_post_commit_maintenance_error_does_not_replay_message(
        self, db, monkeypatch
    ):
        create_session(db, "s1", "cli")
        before = db._write_count
        maintenance_calls = {"n": 0}

        def fail_once(holder, *, max_pages):
            maintenance_calls["n"] += 1
            if maintenance_calls["n"] == 1:
                raise SystemError(
                    "<TrackedConnection object at 0x0> returned NULL "
                    "without setting an exception"
                )
            return 0

        monkeypatch.setattr(db, "_FTS_MERGE_EVERY_N_WRITES", 1)
        monkeypatch.setattr(_schema, "_merge_fts_incrementally", fail_once)

        message_id = append_message(db, "s1", "user", "exactly-once")
        matching = [
            row for row in get_messages(db, "s1")
            if row["content"] == "exactly-once"
        ]

        assert isinstance(message_id, int)
        assert len(matching) == 1
        assert get_session(db, "s1")["message_count"] == 1
        assert db._write_count == before + 1
        assert maintenance_calls["n"] == 1
