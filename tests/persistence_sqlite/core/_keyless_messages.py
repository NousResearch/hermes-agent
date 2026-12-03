"""A state.db whose ``messages`` table declares no key on ``id``, for the tests of the rebuild that installs it (#143402).

The shipped DDL declares ``id INTEGER PRIMARY KEY AUTOINCREMENT`` and ``_INSERT_MESSAGE_SQL`` leaves the column out,
so on a keyless table every appended row is stored with a NULL id. The fixture swaps only the ``id`` line of
``SCHEMA_SQL`` (or the whole table for one that predates most columns), so every other column, index and trigger is
the real store's.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from persistence.sqlite._schema_ddl import (
    DEFERRED_INDEX_SQL,
    FTS_SQL,
    FTS_TRIGRAM_SQL,
    LEGACY_FTS_SQL,
    LEGACY_FTS_TRIGRAM_SQL,
    SCHEMA_SQL,
)
from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL, _MESSAGE_WRITE_COLUMNS

KEYED_ID_LINE = "id INTEGER PRIMARY KEY AUTOINCREMENT,"

# What earlier stores and conversion tooling left on ``id``: untyped, typed without the key, text ids.
KEYLESS_ID_LINES = {
    "bare": "id,",
    "integer": "id INTEGER,",
    "text": "id TEXT,",
}

# Both layouts the FTS family has: the external-content one this code creates and the inline one a pre-v23 install keeps.
FTS_LAYOUTS = {
    "external-content": FTS_SQL + FTS_TRIGRAM_SQL,
    "legacy-inline": LEGACY_FTS_SQL + LEGACY_FTS_TRIGRAM_SQL,
}

SESSION = "s"


def append_idless(raw, role, content, timestamp, **columns) -> int:
    """Append one row the way the store appends every message: the real statement, which binds no ``id``."""
    row = {column: None for column in _MESSAGE_WRITE_COLUMNS}
    row.update(session_id=SESSION, role=role, content=content, timestamp=timestamp, observed=0, active=1,
               _compressed_summary=0, **columns)
    return raw.execute(_INSERT_MESSAGE_SQL, [row[column] for column in _MESSAGE_WRITE_COLUMNS]).lastrowid


def keyless_store(db_path: Path, *, id_line: str = KEYLESS_ID_LINES["integer"], layout: str = "external-content",
                  rows: tuple = (), version: int | None = None, table_sql: str | None = None) -> Path:
    """Build *db_path* with a keyless ``messages`` table and no store ever opened on it.

    *id_line* replaces the shipped ``id`` line (``KEYED_ID_LINE`` keeps the key: the same store as this code
    creates it); *table_sql* replaces the whole table (a store that predates most columns, whose declared columns
    the reconciler adds on open). *layout* names the FTS DDL the store carries.
    *rows* are ``(id, role, content, timestamp)``: a NULL *id* is appended through ``_INSERT_MESSAGE_SQL``. An
    integer *id* is written with the row, as an import did; any other, and every id on a text-id table, is stamped on
    afterwards, as a backfill did.
    *version* stamps ``schema_version``; None leaves the table empty, as on a store this code created.
    """
    if table_sql is None:
        schema = SCHEMA_SQL.replace(KEYED_ID_LINE, id_line, 1)
        assert schema != SCHEMA_SQL or id_line == KEYED_ID_LINE, "messages DDL changed; re-anchor the id line"
    else:
        start = SCHEMA_SQL.index("CREATE TABLE IF NOT EXISTS messages (")
        end = SCHEMA_SQL.index("CREATE TABLE IF NOT EXISTS session_model_usage (")
        schema = SCHEMA_SQL[:start] + table_sql + ";\n\n" + SCHEMA_SQL[end:]
    raw = sqlite3.connect(db_path, isolation_level=None)
    try:
        raw.execute("PRAGMA foreign_keys=ON")
        # A store an earlier release opened carries the deferred indexes and triggers too; they name columns the
        # early table lacks, so that one gets them from the open.
        raw.executescript(schema + FTS_LAYOUTS[layout] + ("" if table_sql is not None else DEFERRED_INDEX_SQL))
        raw.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', 1.0)", (SESSION,))
        for row_id, role, content, timestamp in rows:
            if isinstance(row_id, int) and "TEXT" not in id_line.upper():
                # An import wrote the id with the row, so the search triggers indexed it under that id.
                raw.execute("INSERT INTO messages (id, session_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                            (row_id, SESSION, role, content, timestamp))
                continue
            if table_sql is None:  # the table has every column the statement binds
                rowid = append_idless(raw, role, content, timestamp)
            else:  # it predates them
                rowid = raw.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                    (SESSION, role, content, timestamp)).lastrowid
            if row_id is not None:
                # A text id was stamped afterwards, as a backfill did: the inline triggers hand new.id to the index
                # as a rowid, which refuses text.
                raw.execute("UPDATE messages SET id = ? WHERE rowid = ?", (row_id, rowid))
        if version is not None:
            raw.execute("INSERT INTO schema_version (version) VALUES (?)", (version,))
    finally:
        raw.close()
    return db_path


def table_rows(conn) -> list[tuple]:
    """``(rowid, id, content)`` of every message row, in rowid order."""
    return [tuple(row) for row in conn.execute("SELECT rowid, id, content FROM messages ORDER BY rowid")]


def id_column(conn) -> tuple:
    """``(declared type, primary-key position)`` of ``messages.id`` as SQLite reports it."""
    info = {row[1]: (row[2], row[5]) for row in conn.execute('PRAGMA table_info("messages")')}
    return info["id"]


def attached_objects(conn) -> set[str]:
    """Indexes and triggers defined on ``messages``."""
    return {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE tbl_name = 'messages' AND type IN ('index', 'trigger') "
        "AND sql IS NOT NULL")}


def table_shape(conn) -> tuple:
    """The table's declared shape: every ``PRAGMA table_info`` row, and the indexes and triggers on it."""
    return ([tuple(row) for row in conn.execute('PRAGMA table_info("messages")')], attached_objects(conn))


def fts_rowids(conn, table: str) -> set:
    return {row[0] for row in conn.execute(f"SELECT rowid FROM {table}")}
