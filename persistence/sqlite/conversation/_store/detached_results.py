"""Idempotent detached-result appends: delegation deliveries and completion notes."""


from __future__ import annotations
import json
import time
from typing import Any
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _bump_session_counters, _check_transcript_write_guards, _message_row_params
from persistence.sqlite.conversation._store.rules import stamp_message_uid


_COMPRESSION_LINEAGE = """WITH RECURSIVE lineage(id) AS (SELECT ? UNION
    SELECT s.parent_session_id FROM sessions s JOIN lineage l ON s.id = l.id
    JOIN sessions p ON p.id = s.parent_session_id WHERE p.end_reason = 'compression'
) """
_LINEAGE_ROWS = " FROM messages m JOIN lineage l ON m.session_id = l.id WHERE "
_LINEAGE_MATCH_SQL = _COMPRESSION_LINEAGE + "SELECT m.id" + _LINEAGE_ROWS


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
    def _do(conn):
        existing = conn.execute(_LINEAGE_MATCH_SQL + match_sql + " LIMIT 1", (session_id, *params)).fetchone()
        if existing is not None:
            return existing[0]
        return _insert_note(holder, conn, session_id, content, display_kind, metadata)

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


def _insert_note(holder, conn, session_id, content, kind, metadata):
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    _check_transcript_write_guards(holder, conn, session_id, None, reject_active_turn_lease=True)
    msg = {"content": content, "display_kind": kind, "display_metadata": metadata}
    stamp_message_uid(msg)
    row = _message_row_params(holder, session_id, "user", msg, None, time.time(), keep_reasoning=True)
    msg_id = conn.execute(_INSERT_MESSAGE_SQL, row).lastrowid
    _bump_session_counters(conn, session_id, 1, 0, unit=True)
    return msg_id


def record_plugin_card(holder, session_id, model_text, text, card, *, existing_only, wait_for):
    """Decide replay, conflict or append in one writer transaction, across compression rotations."""
    sql = _COMPRESSION_LINEAGE + "SELECT m.display_metadata" + _LINEAGE_ROWS + """
        m.display_kind = 'plugin_card' AND json_extract(m.display_metadata, '$.plugin_card.plugin_id') = ?
        AND json_extract(m.display_metadata, '$.plugin_card.card_id') = ? LIMIT 1"""

    def write(conn):
        row = conn.execute(sql, (session_id, card['plugin_id'], card['card_id'])).fetchone()
        if row is not None:
            stored = json.loads(row[0])
            return 'duplicate' if stored.get('display_text') == text and stored.get('plugin_card') == card else 'conflict'
        pending = conn.execute(_PENDING_CARDS + " AND plugin_id = ? AND card_id = ? LIMIT 1",
                               (session_id, card['plugin_id'], card['card_id'])).fetchone()
        if pending is not None:
            return 'duplicate' if pending['display_text'] == text and json.loads(pending['descriptor']) == card else 'conflict'
        if existing_only:
            return 'missing'
        if wait_for is not None:
            _check_transcript_write_guards(holder, conn, session_id, None)
            conn.execute("""INSERT INTO pending_plugin_cards(session_id, plugin_id, card_id, model_text,
                         display_text, descriptor, wait_for) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                         (session_id, card['plugin_id'], card['card_id'], model_text, text,
                          json.dumps(card), json.dumps(wait_for)))
            return 'pending'
        _insert_note(holder, conn, session_id, model_text, 'plugin_card', {'display_text': text, 'plugin_card': card})
        return 'created'

    return holder._execute_write(write, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


_PENDING_CARDS = _COMPRESSION_LINEAGE + "SELECT * FROM pending_plugin_cards WHERE session_id IN (SELECT id FROM lineage)"


def has_pending_plugin_cards(holder, session_id):
    with holder._read_ctx() as conn:
        return conn.execute(_PENDING_CARDS + " LIMIT 1", (session_id,)).fetchone() is not None


def drain_plugin_cards(holder, session_id, waiting):
    """At a turn boundary, materialize the eligible prefix of accepted cards and retire it atomically."""

    def write(conn):
        events = []
        for row in conn.execute(_PENDING_CARDS + " ORDER BY seq", (session_id,)).fetchall():
            if waiting.intersection(json.loads(row['wait_for'])):
                return tuple(events), True
            card, text = json.loads(row['descriptor']), row['display_text']
            _insert_note(holder, conn, session_id, row['model_text'], 'plugin_card', {'display_text': text, 'plugin_card': card})
            conn.execute("DELETE FROM pending_plugin_cards WHERE seq = ?", (row['seq'],))
            events.append({**card, 'text': text})
        return tuple(events), False

    return holder._execute_write(write, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)
