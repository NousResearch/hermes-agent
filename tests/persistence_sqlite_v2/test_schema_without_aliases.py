"""The SC9 close (spec 036, P2 row D1): the alias table, the segment columns and ``messages_prefix_segment`` are gone
from the schema, and a store that holds alias data is refused loudly on every path that can meet one.

A store this code builds cannot hold an alias row or a segment value (neither has a home in the schema). A store that
can is one written at an older schema version, and each path that opens a sqlite-v2 store (the schema step,
``migrate-store`` forward and reverse, admin salvage, the profile-repair import) refuses it with the version refusal
before it reads a row. An export payload carrying alias data is refused by the import's own check, which reads no
table (``test_authority_no_alias_statements.py``, ``test_housekeeping_no_alias_statements.py``).
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from persistence.core.admin import SessionRecoverySourceError
from persistence.sqlite_v2 import _ddl, sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2ProfileRepairAdmin, V2StoreAdmin
from persistence.sqlite_v2.migrate import MigrationRefused, _engine

OLD = 100
FILES = ("state.db", "projections.db", "payloads.db")
SEGMENT_COLUMNS = ("segment", "from_segment", "origin_segment")


def _schema(tmp_path: Path) -> sqlite3.Connection:
    db = tmp_path / "home" / "state.db"
    db.parent.mkdir(parents=True)
    StoreHolder(db).close()
    return sqlite3.connect(str(db))


# ------------------------------------------------------------------ the schema


def test_the_schema_has_no_alias_table_and_no_segment_column(tmp_path: Path):
    with closing(_schema(tmp_path)) as conn:
        objects = {name for (name,) in conn.execute("SELECT name FROM sqlite_schema")}
        assert not {name for name in objects if "alias" in name.lower() or "segment" in name.lower()}, objects
        tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")]
        held = {f"{table}.{column}" for table in tables
                for (_cid, column, *_rest) in conn.execute(f"PRAGMA table_info('{table}')")
                if column in SEGMENT_COLUMNS}
        assert held == set()
        sql = "\n".join(text or "" for (text,) in conn.execute("SELECT sql FROM sqlite_schema"))
        assert "session_aliases" not in sql and not re.search(r"\b(segment|from_segment|origin_segment)\b", sql)


def test_topic_bindings_session_is_keyed_by_the_session_alone(tmp_path: Path):
    with closing(_schema(tmp_path)) as conn:
        assert [row[2] for row in conn.execute("PRAGMA index_info('topic_bindings_session')")] == ["session_id"]


def test_the_three_triggers_keep_only_their_session_terms(tmp_path: Path):
    with closing(_schema(tmp_path)) as conn:
        bodies = dict(conn.execute("SELECT name, sql FROM sqlite_schema WHERE type = 'trigger' AND name IN "
                                   "('usage_append_only', 'sessions_delete_leases', 'sessions_delete_automations')"))
    assert set(bodies) == {"usage_append_only", "sessions_delete_leases", "sessions_delete_automations"}
    assert "DELETE FROM leases WHERE session_id = old.id;" in bodies["sessions_delete_leases"]
    assert "DELETE FROM automations WHERE subject = old.id;" in bodies["sessions_delete_automations"]
    assert "new.turn_id IS NULL AND old.turn_id IS NOT NULL" in bodies["usage_append_only"]


def test_a_title_stays_unique_across_sessions_without_the_namespace_triggers(tmp_path: Path):
    with closing(_schema(tmp_path)) as conn:
        assert conn.execute("SELECT sql FROM sqlite_schema WHERE name = 'sessions_title'").fetchone()[0] == (
            "CREATE UNIQUE INDEX sessions_title ON sessions(title) WHERE title IS NOT NULL")


def test_no_registered_statement_names_alias_or_segment_data_or_the_dropped_index():
    import persistence.sqlite_v2.admin.profile_repair  # registers its statements
    import persistence.sqlite_v2.admin._recovery

    pattern = re.compile(r"session_aliases|messages_prefix_segment|\b(segment|from_segment|origin_segment)\b")
    names = {statement.name for statement in sql_registry.all_statements()}
    assert not [name for name in names if pattern.search(sql_registry.get(name).sql)]
    assert not names & {"admin.recover.alias_table", "admin.recover.alias_rows", "admin.profile.move.alias_rows"}


# ------------------------------------------------------------------ a store of an older version holding alias data


def _old_store_with_alias_data(home: Path) -> Path:
    """A store the provider built, given the alias table with one row and an empty ``messages.segment`` column (the
    store holds no message, so no segment value), then stamped version 100."""
    home.mkdir(parents=True, exist_ok=True)
    StoreHolder(home / "state.db").close()
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as conn:
        conn.execute("CREATE TABLE session_aliases (alias TEXT PRIMARY KEY, session_id TEXT NOT NULL, kind TEXT NOT "
                     "NULL, first_seq INTEGER NOT NULL, created_at REAL NOT NULL, title TEXT, title_source TEXT)")
        conn.execute("INSERT INTO session_aliases VALUES ('s1-seg', 's1', 'segment', 2, 0, NULL, NULL)")
        conn.execute("ALTER TABLE messages ADD COLUMN segment TEXT")
    for name in FILES:
        with closing(sqlite3.connect(str(home / name), isolation_level=None)) as conn:
            conn.execute(f"PRAGMA user_version = {OLD}")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home / "state.db"


def _alias_rows(db: Path) -> int:
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        return conn.execute("SELECT COUNT(*) FROM session_aliases").fetchone()[0]


def _refusal(text: str) -> None:
    assert f"schema version {OLD}" in text and f"schema version {_ddl.SCHEMA_VERSION}" in text, text
    assert "Nothing has been changed" in text and "--rollback reverse" in text, text


def test_the_schema_step_refuses_a_store_holding_alias_data(tmp_path: Path):
    db = _old_store_with_alias_data(tmp_path / "home")
    with pytest.raises(_ddl.StoreKindMismatch) as raised:
        StoreHolder(db)
    _refusal(str(raised.value))
    assert _alias_rows(db) == 1


def test_migrate_store_forward_refuses_a_store_holding_alias_data(tmp_path: Path):
    db = _old_store_with_alias_data(tmp_path / "home")
    with pytest.raises(MigrationRefused) as raised:
        _engine.migrate(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                        provider_of=lambda _home: "sqlite")
    assert raised.value.reason == "schema"
    _refusal(raised.value.detail)
    assert _alias_rows(db) == 1


def test_migrate_store_reverse_refuses_a_store_holding_alias_data(tmp_path: Path):
    db = _old_store_with_alias_data(tmp_path / "home")
    with pytest.raises(MigrationRefused) as raised:
        _engine.rollback_reverse(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                                 provider_of=lambda _home: "sqlite-v2")
    assert raised.value.reason == "schema"
    _refusal(raised.value.detail)
    assert _alias_rows(db) == 1


def test_salvage_refuses_a_source_holding_alias_data(tmp_path: Path):
    db = _old_store_with_alias_data(tmp_path / "home")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    with pytest.raises(SessionRecoverySourceError) as raised:
        V2StoreAdmin.recover_transcripts(db, out)
    _refusal(str(raised.value))
    assert not out.exists()
    assert _alias_rows(db) == 1


def test_the_profile_repair_import_refuses_a_store_holding_alias_data(tmp_path: Path):
    from persistence import PermanentStoreError

    db = _old_store_with_alias_data(tmp_path / "home")
    with pytest.raises(PermanentStoreError) as raised:
        V2ProfileRepairAdmin(db, read_only=False).import_moved_session({"session": {"id": "mv"}, "tables": {}},
                                                                       profile_name="work")
    _refusal(str(raised.value))
    assert _alias_rows(db) == 1
