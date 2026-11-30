"""Idempotent detached-result appends: delegation deliveries and completion notes."""


from __future__ import annotations
import json
import time
from collections.abc import Callable, Iterator
from typing import Any
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _bump_session_counters, _check_transcript_write_guards, _message_row_params
from persistence.sqlite.conversation._store.sql_common import _CONTINUATION_EDGE_SQL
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
                         read: frozenset[str] = frozenset(), walked: list[str] | None = None,
                         lineage: Callable[..., Iterator[str]] = _compression_lineage):
    """The first row ``match_sql`` (a condition on ``m``) finds walking up the lineage, or None. In a session
    listed in ``read`` only rows with an id above ``newer_than`` are checked; ``walked`` collects the visit."""
    for lineage_id in lineage(conn, session_id):
        if walked is not None:
            walked.append(lineage_id)
        floor = newer_than if lineage_id in read else 0
        # Parenthesized so an OR in a matcher could never escape the session restriction.
        row = conn.execute(_SESSION_MATCH_SQL + match_sql + ") AND m.id > ? LIMIT 1",
                           (lineage_id, *params, floor)).fetchone()
        if row is not None:
            return row
    return None


def _precheck_lineage(holder: StoreHolder, session_id: str, match_sql: str, params: tuple, *,
                      lineage: Callable[..., Iterator[str]] = _compression_lineage):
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
        row = _first_lineage_match(conn, session_id, match_sql, params, walked=walked, lineage=lineage)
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
                           metadata: dict[str, Any]) -> int:
    """Record an unviewed completion's note once, keyed by its admission (stored as ``completion_admission``)."""
    return _append_detached_result(holder,
        session_id, content, display_kind, {**metadata, "completion_admission": admission_id},
        "json_extract(m.display_metadata, '$.completion_admission') = ?", (admission_id,))


def _append_detached_result(holder: StoreHolder, session_id: str, content: str, display_kind: str, metadata: dict[str, Any],
                            match_sql: str, params: tuple) -> int:
    """Record a result that arrived between turns as a user row once, including replay after rotation: a row
    ``match_sql`` (a condition on ``m``) finds in the compression lineage is returned instead. The full lineage
    is read before the writer is taken; the writer transaction re-checks the rows committed since, then inserts,
    so independent gateway processes cannot duplicate it; a live turn refuses it."""
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    found, horizon, read = _precheck_lineage(holder, session_id, match_sql, params)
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

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


def _insert_card_note(holder: StoreHolder, conn, session_id: str, model_text: str, text: str, card: dict[str, Any]) -> None:
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    _check_transcript_write_guards(holder, conn, session_id, None, reject_active_turn_lease=True)
    msg = {"content": model_text, "display_kind": "plugin_card", "display_metadata": {"display_text": text, "plugin_card": card}}
    stamp_message_uid(msg)
    conn.execute(_INSERT_MESSAGE_SQL,
                 _message_row_params(holder, session_id, "user", msg, None, time.time(), keep_reasoning=True))
    _bump_session_counters(conn, session_id, 1, 0, unit=True)


_CARD_MATCH = ("m.display_kind = 'plugin_card' AND json_extract(m.display_metadata, '$.plugin_card.plugin_id') = ? "
               "AND json_extract(m.display_metadata, '$.plugin_card.card_id') = ?")
# Two primary-key lookups. A branch, reset or delegate child of a compressed session is another conversation.
_CONTINUED_PARENT_SQL = ("SELECT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id"
                         f" WHERE c.id = ? AND {_CONTINUATION_EDGE_SQL}")


def _card_lineage(conn, session_id: str | None) -> Iterator[str]:
    """Yield the session, then each ancestor it continues, nearest first (once each). Unlike
    ``_compression_lineage`` this stops at a fork: a fork must not take the cards its origin still waits for."""
    seen = set()
    while session_id is not None and session_id not in seen:
        yield session_id
        seen.add(session_id)
        parent = conn.execute(_CONTINUED_PARENT_SQL, (session_id,)).fetchone()
        session_id = parent[0] if parent else None


def _pending_card(conn, session_id: str, key: tuple[str, str]):
    """The accepted card ``key`` names if it still waits for a turn boundary, by its unique index."""
    for lineage_id in _card_lineage(conn, session_id):
        row = conn.execute("SELECT display_text, descriptor FROM pending_plugin_cards"
                           " WHERE session_id = ? AND plugin_id = ? AND card_id = ?", (lineage_id, *key)).fetchone()
        if row is not None:
            return row
    return None


def record_plugin_card(holder: StoreHolder, session_id: str, model_text: str, text: str, card: dict[str, Any], *,
                       existing_only: bool, wait_for: tuple[str, ...] | None) -> str:
    """Decide replay, conflict or append once across compression rotations. Like ``_append_detached_result``, the
    lineage is read before the writer is taken and the writer transaction re-checks only the rows committed since."""
    key = (card["plugin_id"], card["card_id"])
    found, horizon, read = _precheck_lineage(holder, session_id, _CARD_MATCH, key, lineage=_card_lineage)

    def _stored_metadata(conn):
        if found is not None:
            row = conn.execute(f"SELECT m.session_id, m.display_metadata FROM messages m WHERE m.id = ? AND ({_CARD_MATCH})",
                               (found, *key)).fetchone()
            if row is not None and row[0] in _card_lineage(conn, session_id):
                return row[1]
        # The pre-read stops at its first match, so a match gone since proves nothing about the other rows.
        match = _first_lineage_match(conn, session_id, _CARD_MATCH, key, newer_than=horizon,
                                     read=read if found is None else frozenset(), lineage=_card_lineage)
        return None if match is None else conn.execute(
            "SELECT display_metadata FROM messages WHERE id = ?", (match[0],)).fetchone()[0]

    def _do(conn):
        metadata = _stored_metadata(conn)
        if metadata is not None:
            stored = json.loads(metadata)
            return "duplicate" if stored.get("display_text") == text and stored.get("plugin_card") == card else "conflict"
        waiting = _pending_card(conn, session_id, key)
        if waiting is not None:
            return "duplicate" if waiting[0] == text and json.loads(waiting[1]) == card else "conflict"
        if existing_only:
            return "missing"
        if wait_for is not None:
            _check_transcript_write_guards(holder, conn, session_id, None)
            conn.execute("""INSERT INTO pending_plugin_cards(session_id, plugin_id, card_id, model_text,
                         display_text, descriptor, wait_for) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                         (session_id, *key, model_text, text, json.dumps(card), json.dumps(wait_for)))
            return "pending"
        _insert_card_note(holder, conn, session_id, model_text, text, card)
        return "created"

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


def has_pending_plugin_cards(holder: StoreHolder, session_id: str) -> bool:
    with holder._read_ctx() as conn:
        return any(conn.execute("SELECT 1 FROM pending_plugin_cards WHERE session_id = ? LIMIT 1", (lineage_id,)).fetchone()
                   for lineage_id in _card_lineage(conn, session_id))


def drain_plugin_cards(holder: StoreHolder, session_id: str, waiting: frozenset[str]) -> tuple[tuple[dict, ...], bool]:
    """At a turn boundary, materialize the eligible prefix of accepted cards and retire it atomically."""

    def _do(conn):
        events = []
        rows = [row for lineage_id in _card_lineage(conn, session_id) for row in conn.execute(
            "SELECT * FROM pending_plugin_cards WHERE session_id = ?", (lineage_id,)).fetchall()]
        for row in sorted(rows, key=lambda row: row["seq"]):
            if waiting.intersection(json.loads(row["wait_for"])):
                return tuple(events), True
            card, text = json.loads(row["descriptor"]), row["display_text"]
            _insert_card_note(holder, conn, session_id, row["model_text"], text, card)
            conn.execute("DELETE FROM pending_plugin_cards WHERE seq = ?", (row["seq"],))
            events.append({**card, "text": text})
        return tuple(events), False

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)
