"""Idempotent detached-result appends: delegation deliveries and completion notes."""


from __future__ import annotations
import time
from collections.abc import Iterator
from typing import Any
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _bump_session_counters, _check_transcript_write_guards, _message_row_params
from persistence.sqlite.conversation._store.rules import stamp_message_uid


# The dedupe lookup runs inside the writer transaction, so it is a walk of single-table lookups that leave the
# planner no join to reorder: a session's rows through its per-session index, then its compression parent by
# primary key. As one recursive join, sqlite_stat1 (fresh or stale, or none on older SQLite) could plan it as
# a SCAN of all of messages, or scan sessions for every compression-ended session at each lineage step.
# INDEXED BY (as in other message reads, e.g. stored_reads.py) is safe: this runs only on the writer path, and
# every writable open creates the index first.
_SESSION_MATCH_SQL = "SELECT m.id FROM messages m INDEXED BY idx_messages_session_id WHERE m.session_id = ? AND ("
_PARENT_SQL = "SELECT parent_session_id FROM sessions WHERE id = ?"
_END_REASON_SQL = "SELECT end_reason FROM sessions WHERE id = ?"


def _compression_lineage(conn, session_id: str | None) -> Iterator[str]:
    """Yield the session, then each ancestor it was compressed out of, nearest first (once each)."""
    seen = set()
    while session_id is not None and session_id not in seen:
        yield session_id
        seen.add(session_id)
        parent = conn.execute(_PARENT_SQL, (session_id,)).fetchone()
        parent_id = parent[0] if parent else None
        ended = conn.execute(_END_REASON_SQL, (parent_id,)).fetchone() if parent_id is not None else None
        session_id = parent_id if ended and ended[0] == 'compression' else None


def _first_lineage_match(conn, session_id: str, match_sql: str, params: tuple):
    """The first row ``match_sql`` (a condition on ``m``) finds walking up the lineage, or None."""
    for lineage_id in _compression_lineage(conn, session_id):
        # Parenthesized so an OR in a matcher could never escape the session restriction.
        row = conn.execute(_SESSION_MATCH_SQL + match_sql + ") LIMIT 1", (lineage_id, *params)).fetchone()
        if row is not None:
            return row
    return None


_DELEGATION_DELIVERY_MATCH = ("m.display_kind IN ('async_delegation_complete', 'hidden') AND json_extract(m.display_metadata, "
                              "'$.delegation_id') = ? AND coalesce(json_extract(m.display_metadata, '$.delivery_notice'), '') = ?")


def append_delegation_delivery(holder: StoreHolder, session_id: str, content: str, metadata: dict[str, Any]) -> int:
    """Record a detached API result once, keyed by the event's unit id (not its text or active flag)."""
    delegation_id = metadata.get("delegation_id")
    if not delegation_id:
        raise ValueError("Delegation delivery requires a stable delegation_id")
    kind = "hidden" if metadata.get("presentation_suppressed") else "async_delegation_complete"
    return _append_detached_result(holder, session_id, content, kind, metadata, _DELEGATION_DELIVERY_MATCH,
                                        (delegation_id, metadata.get("delivery_notice", "")))


def append_completion_note(holder: StoreHolder, session_id: str, admission_id: str, content: str, display_kind: str,
                           metadata: dict[str, Any]) -> int:
    """Record an unviewed completion's note once, keyed by its admission (stored as ``completion_admission``)."""
    return _append_detached_result(holder,
        session_id, content, display_kind, {**metadata, "completion_admission": admission_id},
        "json_extract(m.display_metadata, '$.completion_admission') = ?", (admission_id,))


def _append_detached_result(holder: StoreHolder, session_id: str, content: str, display_kind: str, metadata: dict[str, Any],
                            match_sql: str, params: tuple) -> int:
    """Record a result that arrived between turns as a user row once, including replay after rotation: a row
    ``match_sql`` (a condition on ``m``) finds in the compression lineage is returned instead. Check and insert
    share the writer transaction, so independent gateway processes cannot duplicate it; a live turn refuses it."""
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    msg = {"content": content, "display_kind": display_kind, "display_metadata": metadata}
    stamp_message_uid(msg)  # a fresh occurrence: mint its durable id
    row = _message_row_params(holder, session_id, "user", msg, None, time.time(), keep_reasoning=True)

    def _do(conn):
        existing = _first_lineage_match(conn, session_id, match_sql, params)
        if existing is not None:
            return existing[0]
        _check_transcript_write_guards(holder, conn, session_id, None, reject_active_turn_lease=True)
        msg_id = conn.execute(_INSERT_MESSAGE_SQL, row).lastrowid
        _bump_session_counters(conn, session_id, 1, 0, unit=True)
        return msg_id

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)
