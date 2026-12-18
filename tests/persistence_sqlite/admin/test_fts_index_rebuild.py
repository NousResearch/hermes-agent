"""``integrity_findings`` lists every problem the check finds, and ``rebuild_fts_index`` rebuilds one damaged search
index in place on both layouts: the older one, where each index keeps its own copy of the text, and the current
external-content one. Each store is built here and damaged on purpose."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import persistence.sqlite.admin._doctor as doctor
from persistence import StoreContention
from persistence.core.errors import PersistenceError
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import _FTS_TRIGGERS
from persistence.sqlite._schema_ddl import FTS_STALE_KEY, LEGACY_FTS_SQL, LEGACY_FTS_TRIGRAM_SQL
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session

LEGACY_FINDING = "malformed inverted index for FTS5 table main.messages_fts_trigram"


@contextmanager
def connect(path: Path):
    """A raw connection that commits on success and is always closed."""
    conn = sqlite3.connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _store(path: Path, rows: int = 30) -> Path:
    holder = StoreHolder(db_path=path)
    if not holder._trigram_available:
        holder.close()
        pytest.skip("SQLite FTS5 trigram tokenizer unavailable")
    try:
        create_session(holder, session_id="s1", source="cli")
        for i in range(rows):
            append_message(holder, "s1", role="user", content=f"note {i} about the zebra deploy")
    finally:
        holder.close()
    return path


def legacy_store(path: Path) -> Path:
    """The older layout the July stores still carry: each index keeps its own copy of the text."""
    _store(path)
    with connect(path) as conn:
        conn.executescript("".join(f"DROP TRIGGER IF EXISTS {name};" for name in _FTS_TRIGGERS)
                           + "DROP TABLE messages_fts; DROP TABLE messages_fts_trigram;"
                           + "DROP VIEW IF EXISTS messages_fts_src; DROP VIEW IF EXISTS messages_fts_trigram_src;")
        conn.executescript(LEGACY_FTS_SQL + LEGACY_FTS_TRIGRAM_SQL)
        for table in ("messages_fts", "messages_fts_trigram"):
            conn.execute(f"INSERT INTO {table}(rowid, content) SELECT id, content FROM messages")
    return path


def damage_legacy_trigram(path: Path) -> None:
    """Change one message and the trigram index's own copy of it, but not the index: the copy still agrees with
    the message, and the index no longer matches either, as on the July stores."""
    with connect(path) as conn:
        conn.executescript("".join(f"DROP TRIGGER IF EXISTS {name};" for name in _FTS_TRIGGERS))
        conn.execute("UPDATE messages SET content = 'text the index never saw' WHERE id = (SELECT min(id) FROM messages)")
        conn.execute("UPDATE messages_fts_trigram_content SET c0 = 'text the index never saw' "
                     "WHERE id = (SELECT min(id) FROM messages_fts_trigram_content)")
        conn.executescript(LEGACY_FTS_SQL + LEGACY_FTS_TRIGRAM_SQL)


def damage_index_blob(path: Path, table: str = "messages_fts_trigram") -> None:
    """Zero one leaf blob of the index itself."""
    with connect(path) as conn:
        conn.execute(f"UPDATE {table}_data SET block = zeroblob(length(block)) "
                     f"WHERE id = (SELECT min(id) FROM {table}_data WHERE id > 10)")


def quick_check(path: Path) -> list[str]:
    with connect(path) as conn:
        return [row[0] for row in conn.execute("PRAGMA quick_check")]


def table_sql(path: Path, name: str) -> str:
    with connect(path) as conn:
        return conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]


def test_findings_list_every_damaged_index_and_the_check_still_answers_with_the_first(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    damage_index_blob(path, "messages_fts")
    admin = SQLiteStoreAdmin(path)

    findings = admin.integrity_findings()

    assert len(findings) == 2 and LEGACY_FINDING in findings
    assert admin.integrity_check() == findings[0]
    assert SQLiteStoreAdmin(tmp_path / "missing.db").integrity_findings() == ("absent",)


def test_rebuilds_an_index_that_keeps_its_own_copy_of_the_text(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    assert quick_check(path) == [LEGACY_FINDING]

    seconds = SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)

    assert seconds >= 0.0
    assert quick_check(path) == ["ok"]
    assert "content=" not in table_sql(path, "messages_fts_trigram")
    with connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 30
        assert conn.execute("SELECT count(*) FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'zebra'"
                            ).fetchone()[0] == conn.execute(
            "SELECT count(*) FROM messages WHERE content LIKE '%zebra%'").fetchone()[0] == 29


def test_rebuilds_an_external_content_index_from_its_source(tmp_path):
    path = _store(tmp_path / "state.db")
    damage_index_blob(path)
    assert quick_check(path)[0].startswith("fts5: corruption found reading blob")

    SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)

    assert quick_check(path) == ["ok"]
    assert "content='messages_fts_trigram_src'" in table_sql(path, "messages_fts_trigram")


def test_a_rebuild_past_its_budget_rolls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "_FTS_INDEX_REBUILD_PROGRESS_OPS", 1)
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)

    with pytest.raises(TimeoutError):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=0.0)

    assert quick_check(path) == [LEGACY_FINDING]


def test_a_rebuild_stopped_halfway_rolls_back_and_the_writer_keeps_working(tmp_path, monkeypatch):
    clock = iter(range(10**9))
    monkeypatch.setattr(doctor, "time", SimpleNamespace(monotonic=lambda: next(clock) / 1000))  # 1 ms per look
    monkeypatch.setattr(doctor, "_FTS_INDEX_REBUILD_PROGRESS_OPS", 1)
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    admin = SQLiteStoreAdmin(path, read_only=False)

    with pytest.raises(TimeoutError):
        admin.rebuild_fts_index("messages_fts_trigram", budget_s=0.2)

    assert quick_check(path) == [LEGACY_FINDING]
    holder = StoreHolder(db_path=path)
    try:
        append_message(holder, "s1", role="user", content="written after the rollback")
    finally:
        holder.close()


@pytest.mark.parametrize("change, orphaned", [
    ("DELETE FROM messages_fts_trigram_content WHERE id = (SELECT max(id) FROM messages)", 0),
    # Same row count and highest id, but the fifth message has no copy.
    ("UPDATE messages_fts_trigram_content SET id = 0 WHERE id = (SELECT id FROM messages ORDER BY id LIMIT 1 OFFSET 4)", 1),
])
def test_an_older_layout_copy_missing_a_message_is_not_trusted(tmp_path, change, orphaned):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    with connect(path) as conn:
        conn.execute(change)

    with pytest.raises(ValueError, match=f"misses 1 messages and has {orphaned} rows with no message"):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)


def test_a_file_the_check_cannot_read_raises_the_store_error(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"not a database" * 512)

    with pytest.raises(PersistenceError) as raised:
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)
    assert not isinstance(raised.value, sqlite3.Error)


def test_a_pending_recovery_of_the_store_keeps_the_index_as_it_is(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    with connect(path) as conn:
        conn.execute("INSERT INTO state_meta (key, value) VALUES (?, '1')", (FTS_STALE_KEY,))

    with pytest.raises(StoreContention):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)

    assert quick_check(path) == [LEGACY_FINDING]


def test_only_a_search_index_of_the_store_is_rebuilt(tmp_path):
    path = legacy_store(tmp_path / "state.db")

    with pytest.raises(ValueError):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages", budget_s=15.0)


def test_another_writer_holding_the_lock_is_contention(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "_FTS_INDEX_REBUILD_BUSY_S", 0.1)
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(StoreContention):
            SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)
    finally:
        other.execute("ROLLBACK")
        other.close()

    assert quick_check(path) == [LEGACY_FINDING]


def test_a_connection_open_across_the_rebuild_searches_and_writes_after_it(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    other = sqlite3.connect(path, isolation_level=None)
    match = "SELECT count(*) FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'zebra'"
    try:
        assert other.execute(match).fetchone()[0] == 30  # the damaged index still has the changed row

        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_index("messages_fts_trigram", budget_s=15.0)

        assert other.execute(match).fetchone()[0] == 29  # the rebuilt index agrees with the messages again
        other.execute("INSERT INTO messages (session_id, role, content, timestamp) "
                      "VALUES ('s1', 'user', 'one more zebra', 99)")
        assert other.execute(match).fetchone()[0] == 30
    finally:
        other.close()
    assert quick_check(path) == ["ok"]
