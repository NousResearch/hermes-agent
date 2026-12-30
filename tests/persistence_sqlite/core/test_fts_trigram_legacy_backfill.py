"""Deferred trigram backfill on the legacy content-only trigram layout (#170557).

LEGACY_FTS_TRIGRAM_SQL declares ``fts5(content, ...)`` with no ``tool_name`` column. The backfill and
boundary-sweep statements used to name ``tool_name`` unconditionally, so a deferred rebuild on that
layout aborted with "table messages_fts_trigram has no column named tool_name".
"""

from __future__ import annotations

import pytest

from persistence.sqlite import _schema_ddl
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.admin._maintenance import _FtsStorageOptimizer
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session

_TRIGGERS = ("messages_fts_trigram_insert", "messages_fts_trigram_delete", "messages_fts_trigram_update")


def _trigram_hits(db: StoreHolder, term: str) -> set[int]:
    return {
        row[0]
        for row in db._conn.execute(
            "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH ?", (f'"{term}"',)
        )
    }


@pytest.fixture
def legacy_trigram_db(tmp_path):
    db = StoreHolder(db_path=tmp_path / "state.db")
    if not db._trigram_available:
        db.close()
        pytest.skip("trigram tokenizer unavailable in this SQLite build")
    create_session(db, "cli", source="cli")
    ids = {
        "user": append_message(db, "cli", role="user", content="legacy-alpha-prompt"),
        "tool": append_message(db, "cli", role="tool", content="legacy-beta-output", tool_name="terminal"),
    }
    # Swap the current trigram layout for the legacy content-only one, as an old store has it.
    db._conn.executescript(
        "".join(f"DROP TRIGGER IF EXISTS {name};" for name in _TRIGGERS)
        + "DROP VIEW IF EXISTS messages_fts_trigram_src;"
        + "DROP TABLE IF EXISTS messages_fts_trigram;"
        + _schema_ddl.LEGACY_FTS_TRIGRAM_SQL
    )
    db._conn.commit()
    yield db, ids
    db.close()


def test_deferred_backfill_runs_on_legacy_trigram_layout(legacy_trigram_db):
    db, ids = legacy_trigram_db
    columns = {row[0] for row in db._conn.execute("SELECT name FROM pragma_table_info('messages_fts_trigram')")}
    assert columns == {"content"}  # precondition: the layout the issue reports

    # The legacy table is a plain fts5 table (no external content), so it starts empty.
    assert db._conn.execute("SELECT COUNT(*) FROM messages_fts_trigram").fetchone()[0] == 0
    with db._lock:
        _FtsStorageOptimizer(db)._seed_fts_rebuild_markers(db._conn, force=True)
        db._conn.commit()

    # Pre-fix this raised OperationalError("table messages_fts_trigram has no column named tool_name").
    while _FtsStorageOptimizer(db).fts_rebuild_step():
        pass

    assert db.get_meta("fts_rebuild_high_water") is None
    assert _trigram_hits(db, "alpha-prom") == {ids["user"]}
    assert _trigram_hits(db, "beta-outp") == {ids["tool"]}
    # The legacy triggers index tool_name as part of the concatenated content; the backfill must too.
    assert _trigram_hits(db, "minal") == {ids["tool"]}


def test_boundary_sweep_runs_on_legacy_trigram_layout(legacy_trigram_db):
    db, ids = legacy_trigram_db
    db._conn.execute("DELETE FROM messages_fts_trigram")
    db.set_meta("fts_rebuild_high_water", str(ids["tool"]), cursor=db._conn)
    db.set_meta("fts_rebuild_progress", str(ids["tool"]), cursor=db._conn)
    db._conn.commit()

    # Pre-fix the sweep raised on the same missing column.
    _FtsStorageOptimizer(db)._fts_rebuild_finish()

    assert db.get_meta("fts_rebuild_high_water") is None
    assert _trigram_hits(db, "beta-outp") == {ids["tool"]}


def test_healed_rows_index_on_legacy_trigram_layout_without_tool_name(legacy_trigram_db):
    from persistence.sqlite import _schema

    db, ids = legacy_trigram_db
    # The _delegate_from heal calls this helper; it wrote tool_name into the trigram table unconditionally.
    _schema._index_healed_rows_for_trigram(db, db._conn.cursor(), ["cli"])
    db._conn.commit()

    # Nothing is written into the content-only table by the heal (the legacy triggers own indexing there).
    assert db._conn.execute("SELECT COUNT(*) FROM messages_fts_trigram").fetchone()[0] == 0


def test_legacy_projection_runs_on_external_content_single_column_table():
    """A trigram table declared ``content='messages'`` with one column (reported on #170557) has no
    ``tool_name`` column either, so the backfill and boundary sweep must take the legacy projection."""
    import sqlite3

    from persistence.sqlite.conversation._store import search

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(
            "CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT,"
            " content TEXT, tool_name TEXT, tool_calls TEXT, timestamp REAL);"
            "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content, content='messages',"
            " content_rowid='id', tokenize='trigram');"
        )
        conn.executemany(
            "INSERT INTO messages(session_id, role, content, tool_name, tool_calls, timestamp)"
            " VALUES (?, ?, ?, ?, ?, 1.0)",
            [("s", "user", "external-alpha-prompt", "", ""), ("s", "tool", "external-beta-output", "terminal", "{}")],
        )
        assert search._trigram_declares_tool_name(conn) is False
        conn.execute(search.trigram_chunk_insert_sql(conn), (0, 10))
        conn.execute(search.trigram_boundary_sweep_sql(conn), (0, 10))
        hits = {
            row[0]
            for row in conn.execute(
                "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH ?", ('"beta-output"',)
            )
        }
        assert hits == {2}
    finally:
        conn.close()


def test_backfill_does_not_double_index_rows_the_legacy_triggers_already_indexed(legacy_trigram_db):
    """Rows written after the layout swap are indexed by the legacy triggers already; a deferred
    backfill that re-inserts them corrupts the trigram index (review on #170748, 16 Dec)."""
    db, ids = legacy_trigram_db
    after = append_message(db, "cli", role="user", content="late-gamma-prompt")
    total = db._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

    with db._lock:
        _FtsStorageOptimizer(db)._seed_fts_rebuild_markers(db._conn, force=True)
        db._conn.commit()
    while _FtsStorageOptimizer(db).fts_rebuild_step():
        pass

    rows = db._conn.execute("SELECT COUNT(*) FROM messages_fts_trigram").fetchone()[0]
    assert rows == total  # one index entry per message, not two
    assert _trigram_hits(db, "late-gamma") == {after}
