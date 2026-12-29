"""Write-lock patience for the shared state.db (#74478).

A shared state.db is legitimately held for multi-second stretches by
sibling Hermes processes (VACUUM after auto-prune, TRUNCATE checkpoint at
close on a large WAL, a long FTS pass from an older still-running
install).  The old attempt-counted retry budget (15 x <=150ms jitter)
gave up in ~1-2s of retrying, so:

- ``append_message`` failed -> the conversation loop aborted the turn as
  ``session_persistence_failed`` ("No reply: ... session storage could
  not be written") even though the store was healthy and merely busy;
- opening the store failed -> the CLI disabled persistence for the
  whole run ("... database is locked").

These tests lock the DB from a second connection for a bounded window and
assert the three contracts: transcript writes ride out long holds, open
rides out long holds, and exhausted patience raises an error that names
the real cause instead of reading like disk damage.
"""

import sqlite3
import threading
import time

import pytest

from persistence.sqlite import _holder, _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session


def _hold_write_lock(db_path, hold_s, started_evt):
    """Hold the SQLite write lock on *db_path* for *hold_s* seconds."""
    conn = sqlite3.connect(str(db_path), timeout=1.0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        started_evt.set()
        time.sleep(hold_s)  # health: allow HX013 -- the sibling holding the write lock this long is the contention under test
        conn.execute("COMMIT")
    finally:
        conn.close()


@pytest.fixture
def db(tmp_path):
    d = StoreHolder(tmp_path / "state.db")
    yield d
    d.close()


class TestTranscriptWritePatience:
    def test_append_message_survives_multi_second_lock_hold(self, db, tmp_path):
        """A transcript append must ride out a lock held well past the old
        ~1-2s attempt-counted budget instead of aborting the turn."""
        create_session(db, "s1", "cli")

        started = threading.Event()
        # 3s hold: comfortably beyond the old worst-case retry budget,
        # comfortably inside _TRANSCRIPT_WRITE_PATIENCE_S.
        holder = threading.Thread(
            target=_hold_write_lock, args=(db.db_path, 3.0, started)
        )
        holder.start()
        try:
            assert started.wait(5.0)
            msg_id = append_message(
                db, session_id="s1", role="user", content="survived the lock"
            )
        finally:
            holder.join(timeout=10.0)
        assert not holder.is_alive()
        assert isinstance(msg_id, int)
        msgs = get_messages(db, "s1")
        assert any(m["content"] == "survived the lock" for m in msgs)

    def test_exhausted_patience_names_the_real_cause(self, db, monkeypatch):
        """When patience genuinely runs out, the error must say the lock was
        held by another process: not read like disk/permission damage."""
        monkeypatch.setattr(StoreHolder, "_WRITE_PATIENCE_S", 0.2)

        started = threading.Event()
        holder = threading.Thread(
            target=_hold_write_lock, args=(db.db_path, 2.0, started)
        )
        holder.start()
        try:
            assert started.wait(5.0)
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                db.set_meta("k", "v")  # routine write, short patience
        finally:
            holder.join(timeout=10.0)
        assert not holder.is_alive()
        text = str(excinfo.value)
        assert "another Hermes process" in text
        assert "healthy" in text


class TestOpenLockPatience:
    def test_open_survives_multi_second_lock_hold(self, tmp_path):
        """A store holder open must wait out a sibling's lock hold instead of
        disabling persistence for the whole run."""
        db_path = tmp_path / "state.db"
        # Create + close so the schema exists (open still runs reconcile DDL
        # through the same 1s-timeout connection).
        StoreHolder(db_path).close()

        started = threading.Event()
        holder = threading.Thread(
            target=_hold_write_lock, args=(db_path, 3.0, started)
        )
        holder.start()
        try:
            assert started.wait(5.0)
            db = StoreHolder(db_path)  # must NOT raise
        finally:
            holder.join(timeout=10.0)
        assert not holder.is_alive()
        try:
            create_session(db, "s-open", "cli")
            append_message(db, session_id="s-open", role="user", content="ok")
            assert len(get_messages(db, "s-open")) == 1
        finally:
            db.close()

    def test_open_propagates_non_lock_errors_immediately(self, tmp_path):
        """A non-lock open failure must not sit in the patience loop."""
        # A directory is not openable as a database file: raises an
        # OperationalError that is NOT the locked/busy class.
        bad_path = tmp_path / "state.db"
        bad_path.mkdir()
        t0 = time.monotonic()
        with pytest.raises(sqlite3.Error):
            StoreHolder(bad_path)
        # Must fail well before a full patience window (loose bound).
        assert time.monotonic() - t0 < 15.0


def _use_delete_journal_mode(monkeypatch, tmp_path):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))


def _hold_exclusive(db_path, hold_s, started_evt):
    """DELETE mode: only EXCLUSIVE shuts readers out (a sibling's commit or VACUUM)."""
    conn = sqlite3.connect(str(db_path), timeout=1.0, isolation_level=None)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        started_evt.set()
        time.sleep(hold_s)  # health: allow HX013 -- the sibling holding the exclusive lock this long is the contention under test
        conn.execute("COMMIT")
    finally:
        conn.close()


@pytest.mark.parametrize("read_only", [False, True], ids=["writer", "read_only"])
def test_open_waits_out_lock_lost_inside_fts_constructor(tmp_path, monkeypatch, read_only):
    """A DELETE-mode sibling taking the lock between schema load and the messages_fts probe
    makes SQLite report SQLITE_BUSY as "vtable constructor failed: messages_fts" (FTS5's
    xConnect reads %_config). The open must wait that out like any other lock, not fail."""
    _use_delete_journal_mode(monkeypatch, tmp_path)
    db_path = tmp_path / "state.db"
    seed = StoreHolder(db_path)
    assert not seed._wal_active
    create_session(seed, "s", "cli")
    append_message(seed, session_id="s", role="user", content="needle")
    seed.close()

    started = threading.Event()
    holder = threading.Thread(target=_hold_exclusive, args=(db_path, 2.5, started))
    real_probe = _schema._fts_table_probe

    def probe_after_sibling_takes_lock(self, cursor, table_name):
        if table_name == "messages_fts" and not holder.is_alive() and not started.is_set():
            cursor.execute("SELECT count(*) FROM sqlite_master").fetchall()  # schema cached
            holder.start()
            assert started.wait(5.0)
        return real_probe(self, cursor, table_name)

    # The writer's schema step and the read-only open each probe through their own binding.
    monkeypatch.setattr(_schema, "_fts_table_probe", probe_after_sibling_takes_lock)
    monkeypatch.setattr(_holder, "_fts_table_probe", probe_after_sibling_takes_lock)
    try:
        db = StoreHolder(db_path, read_only=read_only)
    finally:
        if started.is_set():
            holder.join(timeout=10.0)
    try:
        assert started.is_set(), "the lock race was never placed"
        assert db._fts_enabled is True
        assert [m["content"] for m in get_messages(db, "s")] == ["needle"]
    finally:
        db.close()


def test_open_reruns_init_when_sibling_ddl_lands_inside_fts_constructor(tmp_path, monkeypatch):
    """Openers migrating one store together commit DDL while another's FTS5 xConnect reads
    %_config; once sqlite3_prepare's single schema retry is spent SQLite reports SQLITE_SCHEMA as
    "vtable constructor failed: messages_fts_trigram". The store is healthy: the open must rerun
    init, not surface a PermanentStoreError (the cross-process hosted-room migration flake)."""
    db_path = tmp_path / "state.db"
    StoreHolder(db_path).close()
    real_probe = _schema._fts_table_probe
    raised = []

    def probe_losing_schema_race(self, cursor, table_name):
        if table_name == "messages_fts_trigram" and not raised:
            exc = sqlite3.OperationalError(f"vtable constructor failed: {table_name}")
            exc.sqlite_errorcode, exc.sqlite_errorname = sqlite3.SQLITE_SCHEMA, "SQLITE_SCHEMA"
            raised.append(exc)
            raise exc
        return real_probe(self, cursor, table_name)

    monkeypatch.setattr(_schema, "_fts_table_probe", probe_losing_schema_race)
    db = StoreHolder(db_path)
    try:
        assert raised, "the schema race was never placed"
        assert db._fts_enabled is True and db._trigram_available is True
    finally:
        db.close()


def test_lock_lost_inside_fts_constructor_classifies_as_busy(tmp_path):
    """When patience does run out, the same error must read as "busy" (HTTP 503, "locked"
    guidance), not as an internal error: SQLite keeps SQLITE_BUSY but not the wording."""
    from persistence.sqlite._state.errors import classify_persistence_error, is_transient_sqlite_error

    db_path = tmp_path / "fts.db"
    setup = sqlite3.connect(str(db_path))
    setup.execute("PRAGMA journal_mode=DELETE")
    setup.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(content)")
    setup.commit()
    setup.close()
    reader = sqlite3.connect(str(db_path), timeout=0.05)
    holder = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        reader.execute("SELECT count(*) FROM sqlite_master").fetchall()
        holder.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError) as excinfo:
            reader.execute("SELECT * FROM messages_fts LIMIT 0").fetchall()
    finally:
        holder.close()
        reader.close()
    assert "vtable constructor failed" in str(excinfo.value)
    assert is_transient_sqlite_error(excinfo.value)
    assert classify_persistence_error(excinfo.value) == "locked"


def test_search_on_a_locked_store_raises_instead_of_reporting_no_matches(tmp_path, monkeypatch):
    """A store held past the read budget is "could not search", never an empty result: session_search
    and the Desktop sidebar both read ``[]`` as "nothing matches" and tell the user so."""
    _use_delete_journal_mode(monkeypatch, tmp_path)
    db_path = tmp_path / "state.db"
    db = StoreHolder(db_path)
    create_session(db, "s", "cli")
    append_message(db, session_id="s", role="user", content="deploy the nimbus cluster 部署集群服务")
    # One query per MATCH route: the word index, and the trigram index CJK searches use.
    queries = ("nimbus", "部署集群")
    assert [len(search_messages(db, query)) for query in queries] == [1, 1]  # control: the hits exist

    monkeypatch.setattr(_holder, "_READ_BUSY_TIMEOUT_S", 0.2)
    sibling = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        sibling.execute("BEGIN EXCLUSIVE")
        for query in queries:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                search_messages(db, query)
        sibling.execute("ROLLBACK")
        assert [len(search_messages(db, query)) for query in queries] == [1, 1]
    finally:
        sibling.close()
        db.close()


def test_a_query_that_names_busy_is_a_bad_query_not_a_busy_store(tmp_path):
    """FTS5 repeats the query's word in its error (``no such column: busy``); only SQLite's result code
    tells that from a store that could not be read."""
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "s", "cli")
        append_message(db, session_id="s", role="user", content="deploy the nimbus cluster")
        assert search_messages(db, "nimbus -busy") == search_messages(db, "nimbus -other") == []
    finally:
        db.close()


def test_search_on_an_unreadable_store_raises_instead_of_reporting_no_matches(tmp_path, monkeypatch):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "s", "cli")
        full = sqlite3.OperationalError("database or disk is full")
        full.sqlite_errorcode = sqlite3.SQLITE_FULL

        def fail(_read):
            raise full

        monkeypatch.setattr(db, "_read_retrying_ioerr", fail)
        for query in ("nimbus", "部署集群"):
            with pytest.raises(sqlite3.OperationalError, match="full"):
                search_messages(db, query)
    finally:
        db.close()
