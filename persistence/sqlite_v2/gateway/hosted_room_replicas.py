"""``HostedRoomReplicaRepository`` on sqlite-v2: replicated room logs and the authority takeover primitives in the
file ``placement`` names, each verb one transaction."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from persistence import JsonValue
from persistence.gateway.hosted_rooms import (
    HostedPlacement, ReplicaEpochRegressionError, ReplicaError, ReplicaGapError, ReplicaPage, RoomConflictError,
)
from session_rules.hosted_rooms import (
    MAX_REPLICA_EVENT_BYTES, MAX_REPLICA_ROOMS, _actor_json, _control_event, _event_bytes, _payload_json, clock,
    utf8_len,
)

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ._hosted_common import EVENT_COLUMNS, INSERT_EVENT, INSERT_ROW, IS_RETIRED, ROOM_DELETE, ROOM_EXISTS
from ._hosted_store import HostedConnection, HostedFiles, HostedRow

__all__ = ["SQLiteV2HostedRoomReplicaRepository"]


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.replicas.{name}", cls, sql, **bound)


_SELECT_REPLICA = _q("select", "hot read", "SELECT * FROM hosted_room_replicas WHERE room_id=?")
_REPLICA_STATE = _q("state", "hot read", """SELECT authority_gateway_id, authority_epoch, last_seq, latest_seq,
    event_bytes FROM hosted_room_replicas WHERE room_id=?""")
_COUNT_REPLICAS = _q("count", "hot read", "SELECT COUNT(*) FROM hosted_room_replicas",
                     reason="bounded by MAX_REPLICA_ROOMS: a new replica is admitted only under that cap",
                     expect="SCAN hosted_room_replicas")
_INSERT_REPLICA_EVENT = INSERT_ROW["hosted_room_replica_events"]
_INSERT_REPLICA = INSERT_ROW["hosted_room_replicas"]
_SNAPSHOT = _q("snapshot", "hot write",
               "UPDATE hosted_room_replicas SET name=?, members_json=?, latest_seq=? WHERE room_id=?")
_CURSOR = _q("cursor", "hot write", """UPDATE hosted_room_replicas SET authority_gateway_id=?, authority_epoch=?,
    last_seq=?, latest_seq=?, event_bytes=event_bytes+?, updated_at=? WHERE room_id=?""")
_PROMOTE_ROOM = _q("promote.room", "admin", """INSERT INTO hosted_rooms
    (room_id, name, members_json, authority_gateway_id, authority_epoch, next_seq, event_bytes,
     revision, created_at, updated_at, disbanded_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, NULL)""")
_PROMOTE_EVENTS = _q("promote.events", "admin", f"""INSERT INTO hosted_room_events ({EVENT_COLUMNS})
    SELECT {EVENT_COLUMNS} FROM hosted_room_replica_events WHERE room_id=?""")
_DROP_REPLICA_EVENTS = ROOM_DELETE["hosted_room_replica_events"]
_DROP_REPLICA = ROOM_DELETE["hosted_room_replicas"]
_DEMOTE_ROOM = _q("demote.room", "admin", """SELECT authority_gateway_id, authority_epoch, next_seq
    FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NULL""")
_DEMOTE = _q("demote", "admin", """UPDATE hosted_rooms
    SET authority_gateway_id=?, authority_epoch=?, next_seq=next_seq+1, revision=revision+1, updated_at=?
    WHERE room_id=?""")


def _as_int(value: JsonValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ValueError(f"expected numeric/string int value, got {type(value).__name__}")


def _as_float(value: JsonValue, default: float) -> float:
    if value is None or value == "" or value is False:
        return default
    if isinstance(value, (int, float, str)):
        return float(value) or default
    raise ValueError(f"expected numeric/string float value, got {type(value).__name__}")


def _replica_row_state(conn: HostedConnection, room_id: str) -> tuple[HostedRow | None, int, int, int]:
    """(row, stored_epoch, last_seq, stored_bytes); a new room is admitted only under the room cap."""
    row = conn.execute(_REPLICA_STATE, (room_id,)).fetchone()
    if row is None:
        if int(conn.execute(_COUNT_REPLICAS).fetchone()[0]) >= MAX_REPLICA_ROOMS:
            raise ReplicaError("replica room capacity exhausted")
        return None, 0, 0, 0
    return row, int(row["authority_epoch"]), int(row["last_seq"]), int(row["event_bytes"])


def _store_replica(conn: HostedConnection, *, row: HostedRow | None, room_id: str, room_name: str, members_json: str,
                   page: ReplicaPage, new_last: int, added_bytes: int, now: float) -> int:
    """Insert the replica row for a new room, else update it (event_bytes accumulates); returns the stored
    latest_seq. The name and roster are a snapshot at the page's ``(authority_epoch, latest_seq)``: one no newer than
    the stored snapshot (a retried or late page) keeps the stored name, roster and latest_seq."""
    page_latest = max(page.latest_seq if page.latest_seq is not None else new_last, new_last)
    authority = (page.authority_gateway_id, page.authority_epoch)
    if row is None:
        conn.execute(_INSERT_REPLICA, (room_id, room_name, members_json, *authority, new_last, page_latest,
                                       added_bytes, now, now))
        return page_latest
    stored_latest = int(row["latest_seq"])
    if (page.authority_epoch, page_latest) > (int(row["authority_epoch"]), stored_latest):
        conn.execute(_SNAPSHOT, (room_name, members_json, page_latest, room_id))
        stored_latest = page_latest
    latest_seq = max(stored_latest, new_last)
    conn.execute(_CURSOR, (*authority, new_last, latest_seq, added_bytes, now, room_id))
    return latest_seq


class SQLiteV2HostedRoomReplicaRepository:
    """Replicated room logs and the authority takeover primitives."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._files = HostedFiles(store)

    def ingest_page(self, *, placement: HostedPlacement, room_id: str, room_name: str, members_json: str,
                    page: ReplicaPage, now: float | None = None) -> Mapping[str, JsonValue]:
        """Store the page's unseen events in order, refusing an older epoch or a gap; the caller validates the page."""
        events = list(page.events)
        authority = {"gateway_id": page.authority_gateway_id, "epoch": page.authority_epoch}
        now = clock(now)

        def write(conn: HostedConnection) -> tuple[int, int, int]:
            row, stored_epoch, last_seq, stored_bytes = _replica_row_state(conn, room_id)
            if page.authority_epoch < stored_epoch:
                raise ReplicaEpochRegressionError("page authority epoch is older than the stored replica epoch")
            new_events = [event for event in events if _as_int(event["seq"]) > last_seq]
            if new_events and _as_int(new_events[0]["seq"]) != last_seq + 1:
                raise ReplicaGapError("page skips sequences the replica has not stored")
            added_bytes = 0
            for event in new_events:
                size = _event_bytes(dict(event))
                if stored_bytes + added_bytes + size > MAX_REPLICA_EVENT_BYTES:
                    raise ReplicaError("replica event storage exhausted")
                conn.execute(_INSERT_REPLICA_EVENT, (
                    room_id, _as_int(event["seq"]), event["event_id"], event["kind"], _actor_json(event["actor"]),
                    event.get("authority_epoch"), _payload_json(event["payload"]),
                    _as_float(event.get("created_at"), now)))
                added_bytes += size
            new_last = _as_int(new_events[-1]["seq"]) if new_events else last_seq
            latest_seq = _store_replica(conn, row=row, room_id=room_id, room_name=room_name,
                                        members_json=members_json, page=page, new_last=new_last,
                                        added_bytes=added_bytes, now=now)
            return new_last, len(new_events), latest_seq
        with translated():
            new_last, ingested, latest_seq = self._files.write(placement, write)
        return {"room_id": room_id, "stored_seq": new_last, "ingested": ingested, "authority": authority,
                "caught_up": new_last >= latest_seq}

    def promote_replica(self, *, placement: HostedPlacement, room_id: str, local_gateway_id: str,
                        reason: str = "authority-unreachable", now: float | None = None) -> Mapping[str, JsonValue]:
        """Make the replica a local room at the next epoch, logging the claim; the caller validates the arguments."""
        now = clock(now)

        def write(conn: HostedConnection) -> tuple[str, int, int, int]:
            replica = conn.execute(_SELECT_REPLICA, (room_id,)).fetchone()
            if replica is None:
                raise ReplicaError("replica not found")
            if replica["authority_gateway_id"] == local_gateway_id:
                raise ReplicaError("this gateway already holds the room authority")
            if conn.execute(ROOM_EXISTS, (room_id,)).fetchone():
                raise RoomConflictError("room_id already exists in the local authoritative store")
            if conn.execute(IS_RETIRED, (room_id,)).fetchone():
                raise RoomConflictError("room_id belongs to a disbanded room")
            previous_gateway, previous_epoch = str(replica["authority_gateway_id"]), int(replica["authority_epoch"])
            target_epoch, claim_seq = previous_epoch + 1, int(replica["last_seq"]) + 1
            claim = _control_event("claimed", target_epoch, {
                "previous_gateway_id": previous_gateway, "authority_gateway_id": local_gateway_id,
                "authority_epoch": target_epoch, "promoted_from_replica": True, "reason": reason})
            conn.execute(_PROMOTE_ROOM, (
                room_id, replica["name"], replica["members_json"], local_gateway_id, target_epoch, claim_seq + 1,
                int(replica["event_bytes"]) + utf8_len(*claim), now, now))
            conn.execute(_PROMOTE_EVENTS, (room_id,))
            event_id, kind, actor_json, payload_json = claim
            conn.execute(INSERT_EVENT, (room_id, claim_seq, event_id, kind, actor_json, target_epoch, payload_json,
                                        now))
            conn.execute(_DROP_REPLICA_EVENTS, (room_id,))
            conn.execute(_DROP_REPLICA, (room_id,))
            return previous_gateway, previous_epoch, target_epoch, claim_seq
        with translated():
            previous_gateway, previous_epoch, target_epoch, claim_seq = self._files.write(placement, write)
        return {"room_id": room_id, "authority_gateway_id": local_gateway_id, "authority_epoch": target_epoch,
                "previous_gateway_id": previous_gateway, "previous_epoch": previous_epoch, "claim_seq": claim_seq,
                "latest_seq": claim_seq}

    def demote_room(self, *, placement: HostedPlacement, room_id: str, observed_gateway_id: str, observed_epoch: int,
                    local_gateway_id: str, now: float | None = None) -> Mapping[str, JsonValue]:
        """Hand the room to a newer observed authority with a loss event; the caller validates the arguments."""
        now = clock(now)

        def write(conn: HostedConnection) -> dict[str, Any]:
            row = conn.execute(_DEMOTE_ROOM, (room_id,)).fetchone()
            if row is None:
                raise ReplicaError("room not found in the local authoritative store")
            current_gateway, current_epoch = str(row["authority_gateway_id"]), int(row["authority_epoch"])
            if current_gateway == observed_gateway_id and current_epoch == observed_epoch:
                return {"room_id": room_id, "authority_gateway_id": current_gateway,
                        "authority_epoch": current_epoch, "idempotent": True}
            if observed_epoch <= current_epoch:
                raise ReplicaEpochRegressionError("observed epoch does not supersede the stored authority")
            if current_gateway != local_gateway_id:
                raise ReplicaError("room is not locally authoritative; nothing to demote")
            event_id, kind, actor_json, payload_json = _control_event("lost", observed_epoch, {
                "previous_gateway_id": current_gateway, "authority_gateway_id": observed_gateway_id,
                "authority_epoch": observed_epoch})
            conn.execute(INSERT_EVENT, (room_id, int(row["next_seq"]), event_id, kind, actor_json, observed_epoch,
                                        payload_json, now))
            conn.execute(_DEMOTE, (observed_gateway_id, observed_epoch, now, room_id))
            return {"room_id": room_id, "authority_gateway_id": observed_gateway_id,
                    "authority_epoch": observed_epoch, "idempotent": False}
        with translated():
            return self._files.write(placement, write)

    def replica_state(self, *, placement: HostedPlacement, room_id: str) -> Mapping[str, JsonValue]:
        """The stored replica; refuses a room with no replica. The caller validates the arguments."""
        with translated():
            row = self._files.read(placement, lambda conn: conn.execute(_SELECT_REPLICA, (room_id,)).fetchone(),
                                   snapshot=False)
        if row is None:
            raise ReplicaError("replica not found")
        return {
            "room_id": row["room_id"], "name": row["name"], "members": json.loads(row["members_json"]),
            "authority": {"gateway_id": row["authority_gateway_id"], "epoch": int(row["authority_epoch"])},
            "last_seq": int(row["last_seq"]), "latest_seq": int(row["latest_seq"]),
            "event_bytes": int(row["event_bytes"]), "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"])}


register_repository("hosted_room_replicas", SQLiteV2HostedRoomReplicaRepository)
