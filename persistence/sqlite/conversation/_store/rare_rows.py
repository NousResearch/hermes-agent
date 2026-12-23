"""``message_rare_rows``: where a chat's few rows of a kind are, so opening the chat does not read all of it.

Opening a chat asks for two kinds of rows: Todo results (the plan a resume restores) and rows that absorbed other
messages (the newest page's copy check). No index holds either column, so each lookup read every row of the chat,
bodies included: ~12 s on a 45k-row chat that is not in the page cache. A partial index would be the plain answer,
but ``CREATE INDEX`` holds the write lock while it reads the whole table (minutes on an 18 GB state.db).

This side table lists those rows as ``(session_id, id)``. Two triggers keep it current for every writer, and
:func:`backfill_rare_rows` walks existing history newest first in short steps on the housekeeping tick: the scan
holds no lock, only the few ids found are written. The entry with the empty session id holds the first row id the
walk has covered. A read takes the listed rows and looks at the chat's uncovered rows itself
(:func:`rare_ids_sql`), so it is complete at any point. Entries only say where to look: a reader repeats its own
predicate on the row, so an entry whose row changed or went away is harmless.
"""

from __future__ import annotations

import time
from typing import Any

from persistence.sqlite.conversation._store.messages_sql import logger

RARE_ROWS_TABLE = "message_rare_rows"
TODO_ROWS_SQL = "tool_name IN ('todo_list', 'todo')"
_MAX_ID = 2**63 - 1
_BACKFILL_CHUNK = 2000
_BACKFILL_STEP_S = 5.0


def _is_rare_sql(row: str = "") -> str:
    return f"({row}{TODO_ROWS_SQL} OR {row}absorbed_message_uids IS NOT NULL)"


def _trigger_sql(name: str, event: str) -> str:
    return (f"CREATE TRIGGER IF NOT EXISTS {name} AFTER {event} ON messages WHEN {_is_rare_sql('new.')} BEGIN "
            f"INSERT OR IGNORE INTO {RARE_ROWS_TABLE}(session_id, id) VALUES (new.session_id, new.id); END")


_CREATE_SQL = (
    f"CREATE TABLE IF NOT EXISTS {RARE_ROWS_TABLE} "
    "(session_id TEXT NOT NULL, id INTEGER NOT NULL, PRIMARY KEY (session_id, id)) WITHOUT ROWID",
    _trigger_sql("messages_rare_rows_insert", "INSERT"),
    _trigger_sql("messages_rare_rows_update", "UPDATE OF session_id, tool_name, absorbed_message_uids"),
    f"INSERT INTO {RARE_ROWS_TABLE}(session_id, id) SELECT '', (SELECT COALESCE(MAX(id) + 1, 0) FROM messages) "
    f"WHERE NOT EXISTS (SELECT 1 FROM {RARE_ROWS_TABLE} WHERE session_id = '')",
)


def create_rare_rows(conn) -> None:
    """The table, its triggers and the walk's starting point (0, nothing to walk, on an empty store)."""
    for sql in _CREATE_SQL:
        conn.execute(sql)


def covered_from(conn) -> int:
    """The first row id the table covers: 0 once the walk is done, past every id before it starts."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (RARE_ROWS_TABLE,)).fetchone() is None:
        return _MAX_ID
    row = conn.execute(f"SELECT id FROM {RARE_ROWS_TABLE} WHERE session_id = ''").fetchone()
    return _MAX_ID if row is None else int(row[0])


def rare_ids_sql(conn, session_ids: list[str]) -> tuple[str, list[Any]]:
    """``(subquery, parameters)`` for the ids of *session_ids*' rows that may be rare."""
    marks, covered = ",".join("?" * len(session_ids)), covered_from(conn)
    listed = f"SELECT id FROM {RARE_ROWS_TABLE} WHERE session_id IN ({marks})"
    if not covered:
        return listed, list(session_ids)
    uncovered = (f"SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id IN ({marks}) "
                 f"AND id < {covered} AND {_is_rare_sql()}")
    if covered == _MAX_ID:
        return uncovered, list(session_ids)
    return f"{listed} UNION {uncovered}", [*session_ids, *session_ids]


def backfill_rare_rows(holder: Any, *, budget_s: float = _BACKFILL_STEP_S) -> None:
    """One step of the walk over existing history (a no-op once done); a busy store is retried on the next tick."""
    if getattr(holder, "read_only", False):
        return
    try:
        covered = holder._read_retrying_ioerr(covered_from)
        if not covered:
            return
        if covered == _MAX_ID:
            holder._execute_write(create_rare_rows)
            covered = holder._read_retrying_ioerr(covered_from)
        found, deadline = [], time.monotonic() + budget_s
        while covered and time.monotonic() < deadline:
            low = max(0, covered - _BACKFILL_CHUNK)
            found += [tuple(row) for row in holder._read_all(
                f"SELECT session_id, id FROM messages WHERE id >= ? AND id < ? AND {_is_rare_sql()}", (low, covered))]
            covered = low
        holder._execute_write(lambda conn: _record(conn, found, covered))
    except Exception:  # health: allow BLE001 -- an optional speedup; reads look at the uncovered rows themselves
        logger.debug("rare-row backfill step skipped", exc_info=True)


def _record(conn, found: list[tuple[str, int]], covered: int) -> None:
    conn.executemany(f"INSERT OR IGNORE INTO {RARE_ROWS_TABLE}(session_id, id) VALUES (?, ?)", found)
    # Another gateway on this store may have walked further.
    conn.execute(f"UPDATE {RARE_ROWS_TABLE} SET id = ? WHERE session_id = '' AND id > ?", (covered, covered))
