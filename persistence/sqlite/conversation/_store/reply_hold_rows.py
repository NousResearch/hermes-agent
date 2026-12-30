"""``message_reply_holds``: which rows are held back, so the first turn after a restart does not read the whole chat.

Before a turn every segment of a chat is asked for replies still held (:func:`reply_delivery.pending_reply_holds`).
Few rows are, and no index knows them: in a long chat that search read every row, 6 to 9 s when it is not in the page
cache (#176442). This side table lists them as ``(session_id, id)``, kept and filled the way ``rare_rows`` is:
triggers for every writer, a lock-free walk over existing history on the housekeeping tick. A released reply leaves
the list. Entries only say where to look; the reader repeats its own predicate on the row.
"""

from __future__ import annotations

from typing import Any

from persistence.sqlite.conversation._store.rare_rows import _BACKFILL_STEP_S, _MAX_ID, covered_from, walk_history

REPLY_HOLDS_TABLE = "message_reply_holds"
_HELD_SQL = "COALESCE(instr({0}display_metadata, '\"pending_silence_turn\"'), 0) > 0"
_ADD_SQL = f"INSERT OR IGNORE INTO {REPLY_HOLDS_TABLE}(session_id, id) VALUES (new.session_id, new.id);"
_CREATE_SQL = (
    f"CREATE TABLE IF NOT EXISTS {REPLY_HOLDS_TABLE} "
    "(session_id TEXT NOT NULL, id INTEGER NOT NULL, PRIMARY KEY (session_id, id)) WITHOUT ROWID",
    f"CREATE TRIGGER IF NOT EXISTS messages_reply_holds_insert AFTER INSERT ON messages "
    f"WHEN {_HELD_SQL.format('new.')} BEGIN {_ADD_SQL} END",
    f"CREATE TRIGGER IF NOT EXISTS messages_reply_holds_update AFTER UPDATE OF session_id, display_metadata ON messages "
    f"WHEN {_HELD_SQL.format('new.')} BEGIN {_ADD_SQL} END",
    f"CREATE TRIGGER IF NOT EXISTS messages_reply_holds_release AFTER UPDATE OF display_metadata ON messages "
    f"WHEN {_HELD_SQL.format('old.')} AND NOT {_HELD_SQL.format('new.')} "
    f"BEGIN DELETE FROM {REPLY_HOLDS_TABLE} WHERE session_id = new.session_id AND id = new.id; END",
    f"INSERT INTO {REPLY_HOLDS_TABLE}(session_id, id) SELECT '', (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages) "
    f"WHERE NOT EXISTS (SELECT 1 FROM {REPLY_HOLDS_TABLE} WHERE session_id = '')",
)


def create_reply_holds(conn) -> None:
    """The table, its triggers and the walk's starting point. Reads only when they exist."""
    if covered_from(conn, REPLY_HOLDS_TABLE) != _MAX_ID:
        return
    for sql in _CREATE_SQL:
        conn.execute(sql)


def held_row_parts(conn, session_id: str) -> list[tuple[str, tuple[Any, ...]]]:
    """``(condition, parameters)`` pairs that together reach every row of *session_id* that may be held."""
    covered = covered_from(conn, REPLY_HOLDS_TABLE)
    parts: list[tuple[str, tuple[Any, ...]]] = []
    if covered:
        parts.append(("rowid < ?", (covered,)))
    if covered != _MAX_ID:
        parts.append((f"id IN (SELECT id FROM {REPLY_HOLDS_TABLE} WHERE session_id = ?)", (session_id,)))
    return parts


def backfill_reply_holds(holder: Any, *, budget_s: float = _BACKFILL_STEP_S) -> None:
    """One step of the walk over existing history (a no-op once done)."""
    walk_history(holder, REPLY_HOLDS_TABLE, create_reply_holds,
                 f"SELECT session_id, id FROM messages WHERE rowid >= ? AND rowid < ? AND {_HELD_SQL.format('')}",
                 lambda found: [tuple(row) for row in found], budget_s=budget_s)
