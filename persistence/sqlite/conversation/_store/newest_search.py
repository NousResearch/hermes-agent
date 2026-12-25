"""Newest-first full-text search that does not read every match.

``ORDER BY timestamp DESC LIMIT n`` makes SQLite read each matching message, build its snippet and sort them all
before it keeps ``n``. Message ids grow with time, so the newest page is nearly always among the newest ids. This runs
the caller's own statement with a lower id bound, and keeps the answer only when no message below the bound can
belong on the page and no two hits share a timestamp: SQLite may order a full tie differently under the bound.
"""

from __future__ import annotations

import sqlite3

# A step reads this many times the rows of the page or of the step before it. All failed steps together then read a
# third of the matches at most, so a search that ends in the plain statement stays close to its old cost.
_GROWTH = 4
_MAX_REACH = 1_000_000

# A row's displayed timestamp is its own or that of an earlier copy, never later, so its own timestamp is an upper
# bound. ``idx_messages_session`` answers per session.
_LATER_BELOW_SQL = (
    "SELECT EXISTS (SELECT 1 FROM sessions s WHERE EXISTS ("
    "SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.timestamp >= ? AND m.id < ?))"
)


def read_newest_page(
    conn: sqlite3.Connection, table: str, sql: str, params: list, *, limit: int, offset: int,
) -> list[sqlite3.Row] | None:
    """The rows of *sql*, a ``MATCH`` on *table* sorted by timestamp descending, or ``None`` when only the plain
    statement can tell. ``params`` starts with the match query and ends with limit and offset. The caller holds one
    read transaction."""
    match = f"{table} MATCH ?"
    if limit <= 0 or offset < 0:
        return None
    # Read from the first hit to one past the page, so a tie across either edge of the page shows.
    wanted = limit + offset + 1
    reach = wanted * _GROWTH
    while reach <= _MAX_REACH:
        floor = conn.execute(
            f"SELECT rowid FROM {table} WHERE {match} ORDER BY rowid DESC LIMIT 1 OFFSET ?", (params[0], reach),
        ).fetchone()
        if floor is None:
            return None  # few matches: the plain statement reads about as many
        bounded = sql.replace(match, f"{match} AND {table}.rowid >= {int(floor[0])}", 1)
        rows = conn.execute(bounded, [*params[:-2], wanted, 0]).fetchall()
        stamps = [row["timestamp"] for row in rows]
        if len(set(stamps)) < len(stamps):
            return None
        if len(rows) == wanted and stamps[-1] is not None and not conn.execute(
                _LATER_BELOW_SQL, (stamps[-1], floor[0])).fetchone()[0]:
            return rows[offset:offset + limit]
        reach *= _GROWTH
    return None
