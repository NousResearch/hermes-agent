"""Admission and receipt reconciliation of same-turn delegation carriers on the owner's connection.

These helpers never open a connection or commit: transcript insertion and delivery takeover must serialize
against the same SQLite writer, including across verified compression continuations.
"""

import json
import sqlite3
import time

from persistence.core.errors import DelegationClaimLostError

from .._schema_ddl import _non_continuation_child_sql


def completion_parent_matches(conn, parent_session_id: str, session_id: str) -> bool:
    """An immutable delegation parent may own its verified compression continuation, not a branch or delegate."""
    if parent_session_id == session_id:
        return True
    if not parent_session_id or not session_id:
        return False
    edge = _non_continuation_child_sql('child.', 'parent.id')
    return conn.execute("""
        WITH RECURSIVE ancestors(id) AS (
            SELECT ? UNION SELECT parent.id FROM ancestors a
            JOIN sessions child ON child.id=a.id
            JOIN sessions parent ON parent.id=child.parent_session_id
            WHERE parent.end_reason='compression'
        """ + edge + ") SELECT 1 FROM ancestors WHERE id=? LIMIT 1",
        (session_id, parent_session_id)).fetchone() is not None


def validate_tool_carrier_claims(conn, session_id: str, messages: list[dict]) -> None:
    """Fence fresh carrier insertion on every exact token inside the transcript write transaction."""
    for message in messages:
        if "_delegation_delivery_claims" not in message:
            continue
        claims = message["_delegation_delivery_claims"]
        metadata = message.get("display_metadata") or {}
        identities = metadata.get("delegation_event_ids") or []
        if (message.get("role") != "tool" or metadata.get("delegation_delivery") != "tool_boundary"
                or not isinstance(claims, dict) or not claims or set(claims) != set(identities)):
            raise DelegationClaimLostError("Missing exact claim for fresh delegation carrier")
        for event_id, token in claims.items():
            row = conn.execute(
                "SELECT delivery_state, delivery_claim, parent_session_id FROM async_delegations "
                "WHERE delegation_id=?", (event_id,),
            ).fetchone()
            if (not token or row is None or row[0] != "pending"
                    or row[1] != token or not completion_parent_matches(conn, row[2], session_id)):
                raise DelegationClaimLostError(f"Delegation carrier claim lost: {event_id}")


def reconcile_tool_carrier(conn, delegation_id: str, payload: str | None) -> bool:
    """Close the commit-before-ack crash window from the exact transcript receipt, before token takeover."""
    event = json.loads(payload or "{}")
    if event.get("result_delivery", "after_turn") == "after_turn" or not event.get("parent_session_id"):
        return False
    try:
        edge = _non_continuation_child_sql('child.', 'parent.id')
        rows = conn.execute("""
            WITH RECURSIVE lineage(id) AS (
                SELECT ? UNION SELECT child.id FROM lineage l
                JOIN sessions parent ON parent.id=l.id
                JOIN sessions child ON child.parent_session_id=parent.id
                WHERE parent.end_reason='compression'
            """ + edge + ") SELECT display_metadata FROM messages "
            "WHERE session_id IN (SELECT id FROM lineage) AND role='tool' "
            "AND display_metadata IS NOT NULL AND instr(display_metadata, ?) > 0",
            (event["parent_session_id"], delegation_id),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc) or "no such column" in str(exc):
            return False
        raise
    for (raw,) in rows:
        try:
            metadata = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(metadata, dict) or metadata.get("delegation_delivery") != "tool_boundary":
            continue
        identities = metadata.get("delegation_event_ids")
        if isinstance(identities, list) and delegation_id in identities:
            now = time.time()
            conn.execute(
                "UPDATE async_delegations SET delivery_state='delivered', delivered_at=?, updated_at=?, "
                "delivery_claim=NULL, delivery_claimed_at=NULL WHERE delegation_id=? AND delivery_state='pending'",
                (now, now, delegation_id),
            )
            return True
    return False
