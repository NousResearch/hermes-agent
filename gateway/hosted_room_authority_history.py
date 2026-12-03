"""Bounded replay context for committed authority changes, never election proof.

Reused from the recovery prerequisite; lineage mechanics build on Teknium's
#99047, authored commit 6af548a1f73f26bca54dd2e23f0d278c37f3ba6c.
The passive wire contract applies stricter bounds in hosted_room_passive_lineage.
"""

from __future__ import annotations

import json
from typing import Any

from persistence.gateway.hosted_rooms import AuthorityHistoryError
from session_rules.hosted_rooms import (
    MAX_AUTHORITY_SPANS, AuthoritySpan, _gateway, at_sequence, validate_history,
)

#: Committed authority transfers, each the first event of its span. ``authority.claimed`` is the new
#: owner's record; ``authority.lost`` is the record the outgoing owner commits when it is fenced to
#: a proven newer epoch (``hosted_room_replicas.demote_room``; the standalone -> gateway handoff in
#: ``hosted_rooms_gateway_import``). Both carry the same previous/next/epoch payload and are
#: checked alike, so a store whose log holds its own fence followed by a later claim (a handed-off
#: room, a returning gateway that reclaims) reads as one unbroken chain.
TRANSFER_KINDS = ("authority.claimed", "authority.lost")


def origin_gateway_id(room: dict[str, Any]) -> str:
    """Keep the group/session namespace stable when its coordinator changes."""
    history = validate_history(room.get("authority_history"), gateway_id=room["authority_gateway_id"],
                               epoch=room["authority_epoch"])
    return history[0].gateway_id


def read_history_locked(conn, room_id: str, *, gateway_id: str, epoch: int) -> list[dict[str, Any]] | None:
    """Read committed authority transfers within the caller's room-state transaction.

    Legacy adoption is left on its existing path; it is not retroactively
    certified as a history of physical-host transfers.
    """
    rows = conn.execute(
        f"""SELECT seq,authority_epoch,actor_json,payload_json FROM hosted_room_events
           WHERE room_id=? AND kind IN {TRANSFER_KINDS} ORDER BY seq LIMIT ?""",
        (room_id, MAX_AUTHORITY_SPANS),
    ).fetchall()
    if len(rows) >= MAX_AUTHORITY_SPANS:
        raise AuthorityHistoryError("authority history exceeds its bound")
    if not rows:
        if epoch == 1:
            return None
        raise AuthorityHistoryError("current authority has no committed lineage")
    first = json.loads(rows[0]["payload_json"])
    if isinstance(first, dict) and first.get("previous_gateway_id") == "legacy":
        return None
    if not isinstance(first, dict) or "previous_gateway_id" not in first:
        raise AuthorityHistoryError("authority history has no previous owner")
    history = [AuthoritySpan(_gateway(first["previous_gateway_id"]), 1, 0)]
    for row in rows:
        actor, payload = json.loads(row["actor_json"]), json.loads(row["payload_json"])
        if actor != {"kind": "system", "id": "authority-control"} or not isinstance(payload, dict):
            raise AuthorityHistoryError("authority claim provenance is invalid")
        expected = history[-1].epoch + 1
        if (payload.get("previous_gateway_id") != history[-1].gateway_id
                or type(payload.get("authority_epoch")) is not int or payload["authority_epoch"] != expected
                or row["authority_epoch"] != expected):
            raise AuthorityHistoryError("authority claim does not extend its predecessor")
        history.append(AuthoritySpan(_gateway(payload.get("authority_gateway_id")), expected, int(row["seq"])))
    result = [span.as_mapping() for span in history]
    validate_history(result, gateway_id=gateway_id, epoch=epoch)
    return result
