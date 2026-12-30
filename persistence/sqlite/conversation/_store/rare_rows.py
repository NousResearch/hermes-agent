"""``message_rare_rows``: where a chat's few rows of a kind are, so opening the chat does not read all of it.

Opening a chat asks for three kinds of rows: Todo results (the plan a resume restores), rows that absorbed other
messages (the newest page's copy check) and user rows (the prompt timeline). No index serves any of them, so each
lookup read every row of the chat, bodies included: 4 to 12 s each on a 45k-row chat that is not in the page cache.
Partial indexes would be the plain answer, but ``CREATE INDEX`` holds the write lock while it reads the whole table
(minutes on an 18 GB state.db).

This side table lists those rows as ``(session_id, kind, id)``. Two triggers keep it current for every writer, and
:func:`backfill_rare_rows` walks existing history newest first in short steps on the housekeeping tick: the scan
holds no lock, only the ids found are written. The entry with the empty session id holds the first rowid the walk
has covered. A read takes the listed rows and looks at the chat's uncovered rows itself (:func:`rare_ids_sql`), so
it is complete at any point. Entries only say where to look: a reader repeats its own predicate on the row, so an
entry whose row changed or went away is harmless.
"""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Callable, Optional

from persistence.sqlite.conversation._store.messages_sql import logger

RARE_ROWS_TABLE = "message_rare_rows"
TODO_ROWS_SQL = "tool_name IN ('todo_list', 'todo')"
TODO, ABSORBED, USER = "todo", "absorbed", "user"
_KIND_SQL = {TODO: "{0}" + TODO_ROWS_SQL, ABSORBED: "{0}absorbed_message_uids IS NOT NULL", USER: "{0}role = 'user'"}
_MAX_ID = 2**63 - 1
_BACKFILL_CHUNK = 2000
_BACKFILL_STEP_S = 5.0


def _is_rare_sql(row: str = "", kinds=tuple(_KIND_SQL)) -> str:
    return "(" + " OR ".join(_KIND_SQL[kind].format(row) for kind in kinds) + ")"


def _trigger_sql(name: str, event: str) -> str:
    inserts = " ".join(f"INSERT OR IGNORE INTO {RARE_ROWS_TABLE}(session_id, kind, id) "
                       f"SELECT new.session_id, '{kind}', new.id WHERE {sql.format('new.')};" for kind, sql in _KIND_SQL.items())
    return f"CREATE TRIGGER IF NOT EXISTS {name} AFTER {event} ON messages WHEN {_is_rare_sql('new.')} BEGIN {inserts} END"


_CREATE_SQL = (
    f"CREATE TABLE IF NOT EXISTS {RARE_ROWS_TABLE} "
    "(session_id TEXT NOT NULL, kind TEXT NOT NULL, id INTEGER NOT NULL, PRIMARY KEY (session_id, kind, id)) WITHOUT ROWID",
    _trigger_sql("messages_rare_rows_insert", "INSERT"),
    _trigger_sql("messages_rare_rows_update", "UPDATE OF session_id, role, tool_name, absorbed_message_uids"),
    f"INSERT INTO {RARE_ROWS_TABLE}(session_id, kind, id) SELECT '', '', (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages) "
    f"WHERE NOT EXISTS (SELECT 1 FROM {RARE_ROWS_TABLE} WHERE session_id = '')",
)


def create_rare_rows(conn) -> None:
    """The table, its triggers and the walk's starting point (0, nothing to walk, on an empty store). Reads only
    when they exist: an open must not wait on another process's write lock."""
    if covered_from(conn) != _MAX_ID:
        return
    for sql in _CREATE_SQL:
        conn.execute(sql)


def covered_from(conn, table: str = RARE_ROWS_TABLE) -> int:
    """The first rowid *table* covers: 0 once the walk is done, past every rowid before it starts."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone() is None:
        return _MAX_ID
    row = conn.execute(f"SELECT id FROM {table} WHERE session_id = ''").fetchone()
    return _MAX_ID if row is None else int(row[0])


def rare_ids_sql(conn, session_ids: list[str], *kinds: str) -> tuple[str, list[Any]]:
    """``(subquery, parameters)`` for the ids of *session_ids*' rows that may be of one of *kinds*."""
    sql, uses = rare_ids_query(conn, ",".join("?" * len(session_ids)), *kinds)
    return sql, [*session_ids] * uses


def rare_ids_query(conn, sessions: str, *kinds: str) -> tuple[str, int]:
    """:func:`rare_ids_sql` over the SQL list *sessions*, with how many times the subquery repeats it."""
    covered, names = covered_from(conn), ",".join(f"'{kind}'" for kind in kinds)
    listed = f"SELECT id FROM {RARE_ROWS_TABLE} WHERE session_id IN ({sessions}) AND kind IN ({names})"
    if not covered:
        return listed, 1
    # A converted store's text ids: the union must not mix them with the listed integers, or one half matches nothing.
    uncovered = (f"SELECT {'id' if covered == _MAX_ID else 'CAST(id AS INTEGER)'} FROM messages INDEXED BY idx_messages_session_id WHERE session_id IN ({sessions}) "
                 f"AND rowid < {covered} AND {_is_rare_sql(kinds=kinds)}")
    return (uncovered, 1) if covered == _MAX_ID else (f"{listed} UNION {uncovered}", 2)


def backfill_rare_rows(holder: Any, *, budget_s: float = _BACKFILL_STEP_S) -> None:
    """One step of the walk over existing history (a no-op once done)."""
    flags = ", ".join(sql.format("") for sql in _KIND_SQL.values())
    walk_history(holder, RARE_ROWS_TABLE, create_rare_rows,
                 f"SELECT session_id, id, {flags} FROM messages WHERE rowid >= ? AND rowid < ? AND {_is_rare_sql()}",
                 lambda found: [(sid, kind, row_id) for sid, row_id, *is_kind in found
                                for kind, flag in zip(_KIND_SQL, is_kind) if flag], budget_s=budget_s)


def walk_history(holder: Any, table: str, create: Callable[[Any], None], scan_sql: str,
                 entries: Callable[[list[Any]], list[tuple]], *, budget_s: float = _BACKFILL_STEP_S,
                 covered_by: Optional[Callable[[Any], int]] = None) -> None:
    """One step of side table *table*'s walk, newest rows first. The scan reads message bodies and holds no lock;
    each chunk's *entries* are a short write of their own. A busy store is retried on the next tick.

    Keyed on ``rowid``, which ``id`` is an alias of, except in a store converted from JSONL: its ``id TEXT`` compares
    as text, so a walk by ``id`` skipped rows (#141467). A list such a walk filled is walked again, finished or not."""
    if getattr(holder, "read_only", False):
        return
    walked_by_id = covered_by is None  # the tables released before the walk went by rowid
    covered_by = covered_by or partial(covered_from, table=table)
    try:
        covered = holder._read_retrying_ioerr(covered_by)
        if walked_by_id and covered != _MAX_ID and holder._read_retrying_ioerr(partial(_skipped_text_ids, table=table)):
            holder._execute_write(partial(_restart, table=table))
            covered = holder._read_retrying_ioerr(covered_by)
        if covered == _MAX_ID:
            holder._execute_write(create)
            covered = holder._read_retrying_ioerr(covered_by)
        deadline = time.monotonic() + budget_s
        while covered and time.monotonic() < deadline:
            low = max(0, covered - _BACKFILL_CHUNK)
            rows = entries(holder._read_all(scan_sql, (low, covered)))
            holder._execute_write(partial(_record, table=table, rows=rows, covered=low))
            covered = low
    except Exception:  # health: allow BLE001 -- an optional speedup; reads have a complete path without the table
        logger.debug("%s backfill step skipped", table, exc_info=True)


def _skipped_text_ids(conn, *, table: str) -> bool:
    return (conn.execute("SELECT 1 FROM pragma_table_info('messages') WHERE name = 'id' AND type = 'TEXT'").fetchone() is not None
            and conn.execute("SELECT 1 FROM state_meta WHERE key = ?", (f"{table}_by_rowid",)).fetchone() is None)


def _restart(conn, *, table: str) -> None:
    conn.execute(f"UPDATE {table} SET id = (SELECT COALESCE(MAX(rowid) + 1, 0) FROM messages) WHERE session_id = ''")
    conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '1')", (f"{table}_by_rowid",))


def _record(conn, *, table: str, rows: list[tuple], covered: int) -> None:
    if rows:
        conn.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
    # Another gateway on this store may have walked further.
    conn.execute(f"UPDATE {table} SET id = ? WHERE session_id = '' AND id > ?", (covered, covered))
