"""FTS5 integrity-check health probe & extended append_message error logging (#169153).

Corrupted ``messages_fts`` / ``messages_fts_trigram`` shadow tables (such as damaged
``_docsize`` or ``_data`` totals rows) can pass ``PRAGMA integrity_check``, empty-phrase
``MATCH '""'``, and the rolled-back ``VALUES('flush')`` write probe while leaving the index
corrupt. ``_db_opens_cleanly`` must run FTS5's ``integrity-check`` command so health checks
detect the damage and ``repair_state_db_schema`` heals it via ``rebuild_fts``, while
respecting unsettled backfill/stale-index markers in ``state_meta``.
"""

import logging
import sqlite3
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.session_persistence import _db_flush_failed
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.repair import _db_opens_cleanly, repair_state_db_schema
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session


def _build_populated_db(db_path: Path) -> str:
    db = StoreHolder(db_path)
    if not db._fts_enabled:
        db.close()
        pytest.skip("SQLite FTS5 unavailable")
    sid = create_session(db, str(uuid.uuid4()), "cli")
    for i in range(5):
        append_message(db, sid, role="user", content=f"alpha bravo charlie {i} unique_needle_{i}")
    db.close()
    return sid


def _corrupt_messages_fts_docsize(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        row = conn.execute("SELECT MIN(id) FROM messages_fts_docsize").fetchone()
        assert row is not None and row[0] is not None
        conn.execute("UPDATE messages_fts_docsize SET sz = X'FF' WHERE id = ?", (row[0],))
    finally:
        conn.close()


def _corrupt_messages_fts_totals(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("UPDATE messages_fts_data SET block = X'FF' WHERE id = 1")
    finally:
        conn.close()


def _corrupt_trigram_docsize(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        row = conn.execute("SELECT MIN(id) FROM messages_fts_trigram_docsize").fetchone()
        assert row is not None and row[0] is not None
        conn.execute("UPDATE messages_fts_trigram_docsize SET sz = X'FF' WHERE id = ?", (row[0],))
    finally:
        conn.close()


def test_health_probe_detects_corrupt_messages_fts_docsize_and_repair_heals(tmp_path):
    db_path = tmp_path / "state.db"
    sid = _build_populated_db(db_path)
    _corrupt_messages_fts_docsize(db_path)

    # Confirm the corruption slips past ordinary PRAGMA integrity_check and MATCH '""'.
    check_conn = sqlite3.connect(str(db_path))
    try:
        assert check_conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert check_conn.execute(
            "SELECT 1 FROM messages_fts WHERE messages_fts MATCH '\"\"' LIMIT 1"
        ).fetchall() == []
    finally:
        check_conn.close()

    reason = _db_opens_cleanly(db_path)
    assert reason is not None
    assert "messages_fts" in reason

    report = repair_state_db_schema(db_path, backup=False)
    assert report.get("repaired"), report
    assert report.get("strategy") == "rebuild_fts"
    assert _db_opens_cleanly(db_path) is None

    with StoreHolder(db_path) as db:
        db._conn.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)")
        assert db._conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (sid,)).fetchone()[0] == 5
        assert search_messages(db, "unique_needle_3")


def test_health_probe_detects_corrupt_messages_fts_totals_row(tmp_path):
    db_path = tmp_path / "state.db"
    _build_populated_db(db_path)
    _corrupt_messages_fts_totals(db_path)

    check_conn = sqlite3.connect(str(db_path))
    try:
        assert check_conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    finally:
        check_conn.close()

    reason = _db_opens_cleanly(db_path)
    assert reason is not None
    assert "messages_fts" in reason

    report = repair_state_db_schema(db_path, backup=False)
    assert report.get("repaired"), report
    assert _db_opens_cleanly(db_path) is None


def test_health_probe_detects_corrupt_trigram_docsize(tmp_path):
    db_path = tmp_path / "state.db"
    db = StoreHolder(db_path)
    if not db._trigram_available:
        db.close()
        pytest.skip("trigram tokenizer unavailable in this SQLite build")
    sid = create_session(db, str(uuid.uuid4()), "cli")
    append_message(db, sid, role="user", content="trigram searchable message content")
    db.close()

    _corrupt_trigram_docsize(db_path)
    reason = _db_opens_cleanly(db_path)
    assert reason is not None
    assert "messages_fts_trigram" in reason

    report = repair_state_db_schema(db_path, backup=False)
    assert report.get("repaired"), report
    assert report.get("strategy") == "rebuild_fts"
    assert _db_opens_cleanly(db_path) is None


@pytest.mark.parametrize("marker_key", ["fts_rebuild_high_water", "fts_stale"])
def test_health_probe_does_not_false_positive_when_fts_is_unsettled(tmp_path, marker_key):
    db_path = tmp_path / "state.db"
    sid = _build_populated_db(db_path)

    # Simulate an intentionally unindexed row while a deferred backfill or stale-FTS marker is active.
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        max_id = conn.execute("SELECT MAX(id) FROM messages").fetchone()[0]
        conn.execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)",
            (marker_key, str(max_id + 10) if marker_key == "fts_rebuild_high_water" else "1"),
        )
        if marker_key == "fts_rebuild_high_water":
            conn.execute(
                "INSERT OR REPLACE INTO state_meta(key, value) VALUES('fts_rebuild_progress', ?)",
                (str(max_id),),
            )
            # Trigger skips rows in (progress, high_water].
            conn.execute(
                "INSERT INTO messages(id, session_id, role, content, timestamp) VALUES(?, ?, 'user', 'pending row', 1.0)",
                (max_id + 1, sid),
            )
        else:
            conn.execute("DROP TRIGGER IF EXISTS messages_fts_insert")
            conn.execute("DROP TRIGGER IF EXISTS messages_fts_trigram_insert")
            conn.execute(
                "INSERT INTO messages(session_id, role, content, timestamp) VALUES(?, 'user', 'detached row', 1.0)",
                (sid,),
            )
    finally:
        conn.close()

    assert _db_opens_cleanly(db_path) is None


def test_append_message_failure_logs_sqlite_extended_error_and_errno(caplog):
    agent = SimpleNamespace(
        session_id="sess-1",
        _last_persistence_error_cause=None,
        _parent_session_id=None,
    )

    io_err = sqlite3.OperationalError("disk I/O error")
    io_err.sqlite_errorcode = 266
    io_err.sqlite_errorname = "SQLITE_IOERR_READ"

    with caplog.at_level(logging.WARNING, logger="run_agent"):
        _db_flush_failed(agent, io_err, [], adoption_budget=0, messages=[])
    assert "Session DB append_message failed: disk I/O error [sqlite=SQLITE_IOERR_READ(266)]" in caplog.text

    caplog.clear()
    os_cause = OSError(28, "No space left on device")
    vtab_err = sqlite3.DatabaseError("database disk image is malformed")
    vtab_err.sqlite_errorcode = 267
    vtab_err.sqlite_errorname = "SQLITE_CORRUPT_VTAB"
    vtab_err.__cause__ = os_cause

    with caplog.at_level(logging.WARNING, logger="run_agent"):
        _db_flush_failed(agent, vtab_err, [], adoption_budget=0, messages=[])
    assert "sqlite=SQLITE_CORRUPT_VTAB(267)" in caplog.text
    assert "errno=28" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        _db_flush_failed(agent, RuntimeError("plain failure"), [], adoption_budget=0, messages=[])
    assert "Session DB append_message failed: plain failure" in caplog.text
    assert "[" not in caplog.text
