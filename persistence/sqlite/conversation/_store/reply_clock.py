"""``sessions.last_completed_at``: the stamp of the newest reply that finished and is still visible.

The sidebar orders pinned and regular chats by it, so it is materialized at write time: a listing reads
one column per row instead of walking every listed row's compression chain (and probing that chain for a
removed copy) per row. :func:`recompute` re-derives a single session's value from its chain, the same
expression the listing used to run per row — and is cheap enough to run once per transcript write.

A row written before the column existed reads NULL until :func:`backfill_last_completed` runs, once, on the first
writable open after the upgrade. A read-only reader of such a store answers NULL: no reply recency, and
no chain walk either.
"""

from __future__ import annotations

from typing import Optional

from persistence.sqlite._schema_ddl import _sql_json_extract, _sql_literal
from persistence.sqlite.conversation._store.messages_sql import DISPLAY_VISIBLE_SQL
from persistence.sqlite.conversation._store.sql_common import (
    _ANCESTORS_CTE, _PREVIEW_STANDALONE_SUMMARY_SQL, _SQL_IN_WINDOW, _sql_trim_whitespace,
)
from session_rules.results import UNTYPED_FAILED_TURN_NOTICES

_FAILED_NOTICES_SQL = ", ".join(map(_sql_literal, UNTYPED_FAILED_TURN_NOTICES))

# One visible, finished reply of the chain segment ``segment``. The removal probe is the long arm: a reply
# that a later copy of itself in the same chain deactivated or rewound out of display (an undone send, an
# in-place compaction, a rolled-back turn) no longer counts, wherever in the chain the reader sits.
COMPLETED_REPLY_SQL = f"""m.role = 'assistant' AND (m.active = 1 OR m.compacted = 1)
      AND COALESCE(m.tool_calls, '') IN ('', '[]')
      AND COALESCE(m.tool_call_id, '') = '' AND COALESCE(m.tool_name, '') = ''
      AND LOWER(TRIM(COALESCE(m.finish_reason, ''))) IN ('', 'stop', 'end_turn', 'stop_sequence', 'completed')
      AND COALESCE(m.display_kind, '') IN ('', 'plain', 'final'){DISPLAY_VISIBLE_SQL}
      AND COALESCE({_sql_json_extract('m.display_metadata', '$.interrupted')}, 0) = 0
      AND COALESCE({_sql_json_extract('m.display_metadata', '$.presentation')}, '') <> 'notice'
      AND COALESCE(m._compressed_summary, 0) = 0 AND NOT {_PREVIEW_STANDALONE_SUMMARY_SQL}
      AND {_sql_trim_whitespace('m.content')} <> ''
      AND (COALESCE(m.display_kind, '') != '' OR {_sql_trim_whitespace('m.content')} NOT IN ({_FAILED_NOTICES_SQL}))
      AND NOT EXISTS (
          SELECT 1 FROM segment AS copy CROSS JOIN messages AS r INDEXED BY idx_messages_session
          WHERE r.session_id = copy.id AND r.timestamp = m.timestamp AND r.id > m.id
            AND r.active = 0 AND r.compacted = 0 AND r.role = 'assistant'
            AND ((r.message_uid != '' AND r.message_uid = m.message_uid)
                 OR (r.session_id != m.session_id AND COALESCE(r.display_identity = m.display_identity,
                     r.tool_calls IS m.tool_calls AND r.tool_call_id IS m.tool_call_id
                     AND r.tool_name IS m.tool_name AND r.content IS m.content)))
      )"""

# Compression clears the parent's turn clock mid-run, so every segment is fenced by this row's own clock:
# a reply that lands inside the live turn never outranks the one the reader has already been shown.
_RECOMPUTE_SQL = _ANCESTORS_CTE.format(seed=":session") + f""" SELECT MAX((
    SELECT m.timestamp FROM messages m INDEXED BY idx_messages_session
    WHERE m.session_id = segment.id AND m.timestamp {_SQL_IN_WINDOW}
      AND (:clock IS NULL OR m.timestamp < :clock)
      AND {COMPLETED_REPLY_SQL}
    ORDER BY m.timestamp DESC LIMIT 1
)) FROM segment"""


def recompute(conn, session_id: Optional[str]) -> None:
    """Re-derive one session's clock from its compression chain: after a transcript write, after a rewind
    that removed a reply, on a rollover, and per row by :func:`backfill_last_completed`. Idempotent, and the value a
    listing used to compute for that row on every read."""
    if not session_id:
        return
    row = conn.execute("SELECT turn_started_at FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        return
    value = conn.execute(_RECOMPUTE_SQL, {"session": session_id, "clock": row[0]}).fetchone()[0]
    conn.execute("UPDATE sessions SET last_completed_at = ? WHERE id = ?", (value, session_id))


def deactivate_rows(holder, session_id: str, sql: str, params: tuple, *, patience_s=None) -> int:
    """Deactivate message rows and re-derive this session's clock in the same write transaction: a reply the
    rewind removed must not keep ordering the chat."""
    def _do(conn):
        rowcount = conn.execute(sql, params).rowcount
        if rowcount:
            recompute(conn, session_id)
        return rowcount
    return holder._execute_write(_do, patience_s=patience_s)


def recompute_each(conn, session_ids) -> None:
    """``recompute`` for every row a multi-row write moved (a chain whose turn clock changed at once)."""
    for session_id in dict.fromkeys(session_ids):
        recompute(conn, session_id)


def backfill_last_completed(cursor) -> int:
    """One-time: derive the column for rows written before it existed. A row with no transcript is
    already NULL, so only sessions that hold one are re-derived. Returns the number of rows filled."""
    pending = [row[0] for row in cursor.execute(
        "SELECT id FROM sessions WHERE last_completed_at IS NULL"
        " AND (message_count > 0 OR parent_session_id IS NOT NULL)").fetchall()]
    for session_id in pending:
        recompute(cursor, session_id)
    return len(pending)
