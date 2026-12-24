"""``message_uid_rows``: the lookup of a message's copies by uid, for a store that already had history.

A fresh store has ``idx_messages_session_any_uid``. On a store with history ``CREATE INDEX`` holds SQLite's write lock
while it reads every message body (``message_uid`` is stored after them): minutes in which no process could start a
session or save a message (#175447). Such a store gets this side table with the index's columns instead, filled like
:mod:`rare_rows`: triggers keep it current for every writer and :func:`backfill_uid_rows` walks the history in short
steps on the housekeeping tick. Until the walk is done :func:`uid_source` offers nothing and reads take their grouped
pass, as they do without the index. An entry only says where to look: the join checks the row still has that uid.
Its ``id`` is the message's rowid, which a store converted from JSONL does not have in ``messages.id`` (see ``walk_history``).
"""

from __future__ import annotations

from typing import Any, Optional

from persistence.sqlite.conversation._store.rare_rows import covered_from, walk_history

UID_INDEX = "idx_messages_session_any_uid"
UID_ROWS_TABLE = "message_uid_rows"
_ADD_SQL = f"INSERT OR IGNORE INTO {UID_ROWS_TABLE} VALUES (new.session_id, new.message_uid, new.rowid);"
_CREATE_SQL = (
    f"CREATE TABLE IF NOT EXISTS {UID_ROWS_TABLE} (session_id TEXT NOT NULL, message_uid TEXT NOT NULL, "
    "id INTEGER NOT NULL, PRIMARY KEY (session_id, message_uid, id)) WITHOUT ROWID",
    f"CREATE TRIGGER IF NOT EXISTS messages_uid_rows_insert AFTER INSERT ON messages "
    f"WHEN new.message_uid IS NOT NULL BEGIN {_ADD_SQL} END",
    f"CREATE TRIGGER IF NOT EXISTS messages_uid_rows_update AFTER UPDATE OF session_id, message_uid ON messages "
    f"WHEN new.message_uid IS NOT NULL BEGIN {_ADD_SQL} END",
    f"CREATE TRIGGER IF NOT EXISTS messages_uid_rows_delete AFTER DELETE ON messages WHEN old.message_uid IS NOT NULL "
    f"BEGIN DELETE FROM {UID_ROWS_TABLE} WHERE session_id = old.session_id AND message_uid = old.message_uid "
    "AND id = old.rowid; END",
    f"INSERT INTO {UID_ROWS_TABLE} SELECT '', '', (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages) "
    f"WHERE NOT EXISTS (SELECT 1 FROM {UID_ROWS_TABLE} WHERE session_id = '')",
)


def _has_index(conn) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?", (UID_INDEX,)).fetchone() is not None


def _covered_from(conn) -> int:
    return 0 if _has_index(conn) else covered_from(conn, UID_ROWS_TABLE)


def uid_source(conn) -> Optional[str]:
    """The FROM term, to format with an alias, that seeks messages by ``session_id`` and ``message_uid``; None when
    neither the index nor a complete side table can."""
    if _has_index(conn):
        return f"messages AS {{0}} INDEXED BY {UID_INDEX}"
    if covered_from(conn, UID_ROWS_TABLE):
        return None
    return (f"{UID_ROWS_TABLE} AS {{0}}_at CROSS JOIN messages AS {{0}} ON {{0}}.rowid = {{0}}_at.id "
            "AND {0}_at.session_id = {0}.session_id AND {0}_at.message_uid = {0}.message_uid")


def uid_keys_source(conn) -> str:
    """The table term to group a session's uids over when :func:`uid_source` seeks them. It reads no message row, so the
    side table may still name a uid its row no longer has: check what is found through :func:`uid_source`."""
    return f"messages INDEXED BY {UID_INDEX}" if _has_index(conn) else UID_ROWS_TABLE


def _create(conn) -> None:
    for sql in _CREATE_SQL:
        conn.execute(sql)


def backfill_uid_rows(holder: Any) -> None:
    """One step of the walk; a no-op on a store that has the index or a complete table."""
    walk_history(holder, UID_ROWS_TABLE, _create, "SELECT session_id, message_uid, rowid FROM messages "
                 "WHERE rowid >= ? AND rowid < ? AND message_uid IS NOT NULL", lambda found: [tuple(row) for row in found],
                 covered_by=_covered_from)
