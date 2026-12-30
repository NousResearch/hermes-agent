"""What the hosted-room repositories share inside their transactions: the epoch fence (a stale epoch refuses as the
contract's ``FenceStale``), the compare-and-swap check, the room and event statements and views, the driver task view
of the member check, and the attachment commitments a message append retains."""

from __future__ import annotations

import json
from typing import Any, Callable

from persistence import FenceStale
from persistence.core.errors import StaleFenceKind
from persistence.gateway.hosted_rooms import (
    AttachmentError, DriverValidationError, EventAttachmentConflictError, HostedTaskIdentity, TaskConflictError,
)
from session_rules.hosted_attachments import validate_manifest
from session_rules.hosted_tasks import normalize_task_payload

from .. import sql_registry
from ._hosted_schema import TABLE_COLUMNS
from ._hosted_store import HostedConnection, HostedRow

__all__ = [
    "EVENT_COLUMNS", "INSERT_EVENT", "INSERT_RETIRED", "INSERT_ROW", "IS_RETIRED", "MAINTENANCE_GAP_S", "ROOM_DELETE",
    "ROOM_EXISTS", "SELECT_EVENT", "SELECT_EVENT_AT",
    "TASK_COLUMN_ORDER", "check_epoch", "event_from_row", "fenced_update", "retain_message_attachments",
    "room_from_row", "task_from_row",
]

_EPOCH = sql_registry.declare("hosted.epoch", "hot read", "SELECT epoch FROM runtime_epoch WHERE singleton=1")

#: The pause between two transactions of one hosted maintenance loop (a purge's rooms, a policy replay's pages), so
#: the file's other writers and its checkpoint get in between.
MAINTENANCE_GAP_S = 0.1

#: The room event columns, in the order every event statement selects and inserts them.
EVENT_COLUMNS = "room_id, seq, event_id, kind, actor_json, authority_epoch, payload_json, created_at"
SELECT_EVENT = sql_registry.declare(
    "hosted.event.by_id", "hot read", f"SELECT {EVENT_COLUMNS} FROM hosted_room_events WHERE room_id=? AND event_id=?")
SELECT_EVENT_AT = sql_registry.declare(
    "hosted.event.at_seq", "hot read", f"SELECT {EVENT_COLUMNS} FROM hosted_room_events WHERE room_id=? AND seq=?")
#: ``INSERT INTO <table> (<every column>) VALUES (...)`` for every hosted table: the hand-off copy, and the event
#: inserts of the room log and the replica log (both tables list exactly :data:`EVENT_COLUMNS`).
INSERT_ROW: dict[str, str] = {
    table: sql_registry.declare(
        f"hosted.insert.{table}", "hot write",
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})")
    for table, columns in TABLE_COLUMNS.items()}
INSERT_EVENT = INSERT_ROW["hosted_room_events"]
ROOM_EXISTS = sql_registry.declare("hosted.room.exists", "hot read", "SELECT 1 FROM hosted_rooms WHERE room_id=?")
IS_RETIRED = sql_registry.declare(
    "hosted.retired.exists", "hot read", "SELECT 1 FROM hosted_room_retired_ids WHERE room_id=?")
INSERT_RETIRED = sql_registry.declare(
    "hosted.retired.insert", "hot write",
    "INSERT OR IGNORE INTO hosted_room_retired_ids (room_id, retired_at) VALUES (?, ?)")

#: ``DELETE FROM <table> WHERE room_id=?`` for every hosted table keyed by room: a disbanded room's purge and the
#: policy checkpoint's rebuild.
ROOM_DELETE: dict[str, str] = {
    table: sql_registry.declare(f"hosted.room_delete.{table}", "maintenance", f"DELETE FROM {table} WHERE room_id=?")
    for table, columns in TABLE_COLUMNS.items() if "room_id" in columns}


def check_epoch(conn: HostedConnection, epoch: int) -> None:
    """Refuse ``FenceStale`` unless ``epoch`` is the store's current owner epoch."""
    row = conn.execute(_EPOCH).fetchone()
    if type(epoch) is not int or row is None or row[0] != epoch:
        raise FenceStale(StaleFenceKind.STALE_EPOCH, "runtime_epoch", "singleton")


def fenced_update(conn: HostedConnection, sql: str, params: tuple[Any, ...], error: Exception) -> None:
    """Run a compare-and-swap UPDATE; anything but exactly one row means the fence was lost."""
    if conn.execute(sql, params).rowcount != 1:
        raise error


def room_from_row(row: HostedRow, *, idempotent: bool = False) -> dict[str, Any]:
    """The room view of a row; ``disbanded_at`` and ``latest_seq`` appear only when the row carries them."""
    keys = row.keys()
    return {
        "room_id": row["room_id"], "name": row["name"], "members": json.loads(row["members_json"]),
        "authority_gateway_id": row["authority_gateway_id"], "authority_epoch": int(row["authority_epoch"]),
        "revision": int(row["revision"]), "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]), "idempotent": idempotent,
        **({"disbanded_at": float(row["disbanded_at"])} if "disbanded_at" in keys and row["disbanded_at"] is not None
           else {}),
        **({"latest_seq": int(row["next_seq"]) - 1} if "next_seq" in keys else {})}


def event_from_row(row: HostedRow, *, idempotent: bool = False) -> dict[str, Any]:
    """The event view of a row, with actor and payload decoded."""
    epoch = row["authority_epoch"]
    return {
        "room_id": row["room_id"], "seq": int(row["seq"]), "event_id": row["event_id"], "kind": row["kind"],
        "actor": json.loads(row["actor_json"]), "authority_epoch": int(epoch) if epoch is not None else None,
        "payload": json.loads(row["payload_json"]), "created_at": float(row["created_at"]), "idempotent": idempotent}


# ------------------------------------------------------------------ driver tasks

#: The driver task columns in table order.
TASK_COLUMN_ORDER = (
    "room_id", "task_id", "thread_id", "turn_id", "source_event_seq", "payload_json", "payload_digest", "status",
    "execution_generation", "cancel_generation", "run_gateway_id", "run_process_generation", "run_lease_generation",
    "cancel_id", "settlement_id", "settlement_status", "result_json", "created_at", "updated_at", "started_at",
    "terminal_at", "indeterminate_at")


def _optional(cast: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda value: cast(value) if value is not None else None


# Task-view casts per column after payload_digest; result_json is exposed as "result", others pass through untouched.
_TASK_VIEW_CASTS: dict[str, Callable[[Any], Any]] = {
    "execution_generation": int, "cancel_generation": int, "run_lease_generation": _optional(int),
    "result_json": _optional(json.loads), "created_at": float, "updated_at": float, "started_at": _optional(float),
    "terminal_at": _optional(float), "indeterminate_at": _optional(float)}


def task_from_row(row: HostedRow, *, idempotent: bool = False) -> dict[str, Any]:
    """The task view of one stored driver task row; a stored payload that fails its normalization or integrity check
    refuses ``TaskConflictError``."""
    try:
        payload, encoded_payload, payload_digest = normalize_task_payload(json.loads(row["payload_json"]))
    except (TypeError, json.JSONDecodeError, DriverValidationError) as exc:
        raise TaskConflictError("stored task payload is invalid") from exc
    if (encoded_payload, payload_digest, payload["source_event_seq"]) != (
            row["payload_json"], row["payload_digest"], int(row["source_event_seq"])):
        raise TaskConflictError("stored task payload failed its integrity check")
    task: dict[str, Any] = {
        "identity": HostedTaskIdentity(
            room_id=row["room_id"], task_id=row["task_id"], thread_id=row["thread_id"], turn_id=row["turn_id"]),
        "payload": payload}
    for column in TASK_COLUMN_ORDER[TASK_COLUMN_ORDER.index("payload_digest"):]:
        task["result" if column == "result_json" else column] = _TASK_VIEW_CASTS.get(column, lambda v: v)(row[column])
    task["idempotent"] = idempotent
    return task


# ------------------------------------------------------------------ attachments a message append retains

_ATTACHMENT = sql_registry.declare(
    "hosted.attachment.by_id", "hot read", "SELECT * FROM hosted_room_attachments WHERE attachment_id=?")
_RETAIN_ATTACHMENT = sql_registry.declare(
    "hosted.attachment.retain", "hot write",
    "UPDATE hosted_room_attachments SET expires_at=NULL, updated_at=? WHERE attachment_id=?")


def retain_message_attachments(conn: HostedConnection, *, room_id: str, event_id: str, manifest: Any,
                               now: float) -> None:
    """Inside the append's transaction: check each committed attachment the message names against its stored
    commitment, then clear their expiry."""
    normalized = validate_manifest(manifest)
    if not normalized:
        return
    if normalized != manifest:
        raise AttachmentError("published attachment metadata must be canonical")
    for entry in normalized:
        row = conn.execute(_ATTACHMENT, (entry["attachment_id"],)).fetchone()
        if (row is None or row["room_id"] != room_id or row["event_id"] != event_id or row["state"] != "committed"
                or row["viewer_access"] != 1
                or (row["expires_at"] is not None and float(row["expires_at"]) <= now)
                or any(row[key] != value for key, value in entry.items())):
            raise EventAttachmentConflictError("attachment commitment changed before event publication")
    conn.executemany(_RETAIN_ATTACHMENT, ((now, entry["attachment_id"]) for entry in normalized))
