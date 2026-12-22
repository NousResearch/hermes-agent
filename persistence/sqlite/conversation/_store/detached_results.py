"""Idempotent detached-result appends: delegation deliveries and completion notes."""


from __future__ import annotations
import time
from collections.abc import Iterator
from sqlite3 import Connection
from typing import Any
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _bump_session_counters, _check_transcript_write_guards, _message_row_params
from session_rules.turns import stamp_message_uid


# The dedupe lookup runs inside the writer transaction, so it is a walk of single-table lookups that leave the
# planner no join to reorder: a session's rows through its per-session index, then its compression parent by
# primary key. As one recursive join, sqlite_stat1 (fresh or stale, or none on older SQLite) could plan it as
# a SCAN of all of messages, or scan sessions for every compression-ended session at each lineage step.
# INDEXED BY (as in other message reads, e.g. stored_reads.py) is safe: this runs only for a writable handle
# (its writer or its pooled readers of the same file), and every writable open creates the index first.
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


def _first_lineage_match(conn, session_id: str, match_sql: str, params: tuple, *, newer_than: int = 0,
                         read: frozenset[str] = frozenset(), walked: list[str] | None = None):
    """The first row ``match_sql`` (a condition on ``m``) finds walking up the lineage, or None. In a session
    listed in ``read`` only rows with an id above ``newer_than`` are checked; ``walked`` collects the visit."""
    for lineage_id in _compression_lineage(conn, session_id):
        if walked is not None:
            walked.append(lineage_id)
        floor = newer_than if lineage_id in read else 0
        # Parenthesized so an OR in a matcher could never escape the session restriction.
        row = conn.execute(_SESSION_MATCH_SQL + match_sql + ") AND m.id > ? LIMIT 1",
                           (lineage_id, *params, floor)).fetchone()
        if row is not None:
            return row
    return None


def _precheck_lineage(holder: StoreHolder, session_id: str, match_sql: str, params: tuple):
    """Walk the lineage on a reader before the writer is taken: (copy id or None, id horizon, sessions read).

    A miss reads every row of every lineage session, so it must not run under the writer mutex (#157132). The
    horizon is read first: ``messages.id`` is AUTOINCREMENT, so a row committed after it has a larger id and
    the writer transaction only has to re-check those. Only a pooled reader is used: a plain read would fall back
    to the writer connection under the writer mutex. Without one (rollback-journal store, read-only handle, every
    reader busy past the pool wait) nothing is pre-read and the writer transaction checks the whole lineage."""
    if holder.read_only:
        return None, 0, frozenset()
    walked: list[str] = []
    with holder._read_ctx(pooled_only=True, pooled_wait=True) as conn:
        if conn is None:
            return None, 0, frozenset()
        horizon = conn.execute("SELECT coalesce(max(id), 0) FROM messages").fetchone()[0]
        row = _first_lineage_match(conn, session_id, match_sql, params, walked=walked)
    return (None if row is None else row[0]), horizon, frozenset(walked)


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
                           metadata: dict[str, Any], *, connection: Connection | None = None) -> int:
    """Record an unviewed completion's note once, keyed by its admission (stored as ``completion_admission``)."""
    return _append_detached_result(holder,
        session_id, content, display_kind, {**metadata, "completion_admission": admission_id},
        "json_extract(m.display_metadata, '$.completion_admission') = ?", (admission_id,), connection=connection)


def _append_detached_result(holder: StoreHolder, session_id: str, content: str, display_kind: str, metadata: dict[str, Any],
                            match_sql: str, params: tuple, *, connection: Connection | None = None) -> int:
    """Record a result that arrived between turns as a user row once, including replay after rotation: a row
    ``match_sql`` (a condition on ``m``) finds in the compression lineage is returned instead. The full lineage
    is read before the writer is taken; the writer transaction re-checks the rows committed since, then inserts,
    so independent gateway processes cannot duplicate it; a live turn refuses it."""
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    found, horizon, read = (None, 0, frozenset()) if connection is not None else _precheck_lineage(holder, session_id, match_sql, params)
    if found is not None:
        return found
    msg = {"content": content, "display_kind": display_kind, "display_metadata": metadata}
    stamp_message_uid(msg)  # a fresh occurrence: mint its durable id
    row = _message_row_params(holder, session_id, "user", msg, None, time.time(), keep_reasoning=True)

    def _do(conn):
        existing = _first_lineage_match(conn, session_id, match_sql, params, newer_than=horizon, read=read)
        if existing is not None:
            return existing[0]
        _check_transcript_write_guards(holder, conn, session_id, None, reject_active_turn_lease=True)
        msg_id = conn.execute(_INSERT_MESSAGE_SQL, row).lastrowid
        _bump_session_counters(conn, session_id, 1, 0, unit=True)
        return msg_id

    if connection is not None:
        return _do(connection)
    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)
