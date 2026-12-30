"""``HostedRoomDriverRepository`` on sqlite-v2: the room driver's fenced leases and task state machine in the
hosted-room tables of either file, each verb one ``BEGIN IMMEDIATE`` transaction or one read snapshot of the
placement's file.

The caller-side validators (identifiers, generations, TTL and clock windows, settlement shapes, the payload
normalization before ``admit_task``) run in the gateway before each call; the backend re-derives the stored payload JSON
and digest with the same normalization and encodes results as compact JSON. Every write that changes a task runs the
work-record capture after its update in the same transaction.

The driver tables are part of the hosted-room layout both files carry (``_hosted_schema``), so no verb sets anything up.
``room_change_rows`` reads every live room with its shown tasks in one statement.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Collection, Mapping
from typing import Any, Callable, Literal, Optional, TypeGuard, overload

from persistence import JsonValue
from persistence.gateway.hosted_rooms import (
    SHOWN_TASK_STATUSES, TERMINAL_STATUSES, DriverLease, HostedPlacement, HostedTaskIdentity,
    InvalidTaskTransitionError, LeaseHeldError, LeaseRelease, RoomChangeRows, RoomRecovery, RoomUnavailableError,
    StaleLeaseError, StaleTaskError, TaskAttempt, TaskConflictError, TaskStatus, TerminalStatus,
)
from session_rules.hosted_rooms import clock, compact_json
from session_rules.hosted_tasks import (
    MAX_RETAINED_TERMINAL_TASKS, MAX_TASK_PRUNE_BATCH, TERMINAL_TASK_RETENTION_SECONDS, normalize_task_payload,
)

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ._hosted_common import fenced_update, task_from_row
from ._hosted_schema import TABLE_PRESENT
from ._hosted_store import HostedConnection, HostedFiles, HostedRow
from ._hosted_work import capture_transition_locked
from .hosted_rooms import _TASK as _SELECT_TASK

__all__ = ["SQLiteV2HostedRoomDriverRepository"]


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.driver.{name}", cls, sql, **bound)


_ONE_ROOM_TASKS = "one room's driver tasks: its live work plus the terminal tasks retention keeps"
_TASK_ORDER = "ORDER BY source_event_seq, created_at, task_id"
# A status set travels as one JSON array (``json_each``): one statement text for any set.
_IN_STATUSES = "status IN (SELECT value FROM json_each(?))"

_SELECT_LEASE = _q("lease", "hot read", "SELECT * FROM hosted_room_driver_leases WHERE room_id=?")
_ACTIVE_ROOM = _q("room", "hot read", """SELECT room_id, authority_gateway_id, authority_epoch, disbanded_at
    FROM hosted_rooms WHERE room_id=?""")
_INSERT_LEASE = _q("lease.insert", "hot write", """INSERT INTO hosted_room_driver_leases (
    room_id, gateway_id, authority_epoch, process_generation, lease_generation, expires_at, acquired_at, updated_at,
    released_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?, NULL)""")
_EXTEND_LEASE = _q("lease.extend", "hot write", """UPDATE hosted_room_driver_leases SET expires_at=?, updated_at=?
    WHERE room_id=? AND lease_generation=?""")
_RECLAIM_LEASE = _q("lease.reclaim", "hot write", """UPDATE hosted_room_driver_leases
    SET gateway_id=?, authority_epoch=?, process_generation=?, lease_generation=lease_generation + 1,
        expires_at=?, acquired_at=?, updated_at=?, released_at=NULL
    WHERE room_id=? AND lease_generation=? AND (
        gateway_id != ? OR authority_epoch != ? OR released_at IS NOT NULL OR expires_at <= ?)""")
_RENEW_LEASE = _q("lease.renew", "hot write", """UPDATE hosted_room_driver_leases SET expires_at=?, updated_at=?
    WHERE room_id=? AND gateway_id=? AND process_generation=? AND lease_generation=? AND released_at IS NULL
    AND expires_at > ?""")
_RELEASE_LEASE = _q("lease.release", "hot write", """UPDATE hosted_room_driver_leases
    SET expires_at=?, updated_at=?, released_at=? WHERE room_id=? AND lease_generation=?""")
_RUNNING = _q("running", "hot read",
              "SELECT 1 FROM hosted_room_driver_tasks WHERE room_id=? AND status='running' LIMIT 1")
_TASK_FOR_TURN = _q("task_for_turn", "hot read",
                    "SELECT * FROM hosted_room_driver_tasks WHERE room_id=? AND thread_id=? AND turn_id=?")
_ADMIT = _q("admit", "hot write", """INSERT INTO hosted_room_driver_tasks (
    room_id, task_id, thread_id, turn_id, source_event_seq, payload_json, payload_digest, status,
    execution_generation, cancel_generation, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0, 0, ?, ?)""")
_BLOCKING = _q("blocking", "hot read", """SELECT 1 FROM hosted_room_driver_tasks
    WHERE room_id=? AND status IN ('running', 'indeterminate', 'stopping') LIMIT 1""")
_NEXT_QUEUED = _q("next_queued", "hot read",
                  f"SELECT task_id FROM hosted_room_driver_tasks WHERE room_id=? AND status='queued' {_TASK_ORDER} LIMIT 1")
_START = _q("start", "hot write", """UPDATE hosted_room_driver_tasks
    SET status='running', execution_generation=?, run_gateway_id=?, run_process_generation=?, run_lease_generation=?,
        started_at=?, updated_at=?
    WHERE room_id=? AND task_id=? AND status='queued' AND cancel_generation=?""")
_TASKS = _q("tasks", "user read", f"SELECT * FROM hosted_room_driver_tasks WHERE room_id=? {_TASK_ORDER}",
            reason=_ONE_ROOM_TASKS, expect="TEMP B-TREE FOR ORDER BY")
_TASKS_OF_STATUS = _q("tasks_of_status", "user read",
                      f"SELECT * FROM hosted_room_driver_tasks WHERE room_id=? AND status=? {_TASK_ORDER}")

# --- Fenced task UPDATE statements (one per state-machine transition) ---------
# Every transition is "UPDATE ... SET <set> WHERE room_id=? AND task_id=? AND <fence>"; the fence names the expected
# status plus the generations that must not have moved.
_GENERATION_FENCE = "execution_generation=? AND cancel_generation=?"
_RUN_FENCE = "run_gateway_id=? AND run_process_generation=? AND run_lease_generation=?"
_SETTLE_SET = "status=?, settlement_id=?, settlement_status=?, result_json=?, terminal_at=?, updated_at=?"
_REQUEUE_SET = "status='queued', run_gateway_id=NULL, run_process_generation=NULL, run_lease_generation=NULL"
_CANCEL_SET = "status='cancelled', result_json=NULL, cancel_generation=?, cancel_id=?, terminal_at=?, updated_at=?"


def _task_update(name: str, set_clause: str, fence: str) -> str:
    return _q(f"transition.{name}", "hot write",
              f"UPDATE hosted_room_driver_tasks SET {set_clause} WHERE room_id=? AND task_id=? AND {fence}")


def _generation_update(name: str, set_clause: str, status: str, extra: str = "") -> str:
    """Transition fenced on ``status`` + both generations (terminal settlements and the recovery family)."""
    return _task_update(name, set_clause, f"status='{status}' AND {_GENERATION_FENCE}{extra}")


_SETTLE_RUNNING_SQL = _generation_update("settle_running", _SETTLE_SET, "running", f" AND {_RUN_FENCE}")
_SETTLE_STOPPING_SQL = _generation_update("settle_stopping", _SETTLE_SET, "stopping")
_REQUEUE_RUNNING_SQL = _task_update(
    "requeue_running", f"{_REQUEUE_SET}, started_at=NULL, updated_at=?",
    f"status='running' AND {_GENERATION_FENCE} AND {_RUN_FENCE}")
_CANCEL_QUEUED_SQL = _task_update("cancel_queued", _CANCEL_SET,
                                  "status IN ('queued', 'deferred') AND cancel_generation=?")
_BEGIN_STOP_SQL = _task_update(
    "begin_stop", "status='stopping', cancel_generation=?, cancel_id=?, updated_at=?",
    "status IN ('running', 'indeterminate') AND cancel_generation=?")
_COMPLETE_STOP_SQL = _task_update(
    "complete_stop", "status='cancelled', terminal_at=?, updated_at=?",
    "status='stopping' AND cancel_id=? AND cancel_generation=?")
_MARK_INDETERMINATE = _generation_update(
    "mark_indeterminate", "status='indeterminate', indeterminate_at=?, updated_at=?", "running")

# Lease-first recovery transitions: name -> (fenced status, UPDATE, generation-guard stale message, row stale message).
_INDETERMINATE_STALE = "indeterminate task generation changed"
_GENERATION_TRANSITIONS: dict[str, tuple[str, str, str, str]] = {
    name: (status, _generation_update(name, set_clause, status), generation_stale, stale)
    for name, (status, set_clause, generation_stale, stale) in {
        "resolve": ("indeterminate", _SETTLE_SET, _INDETERMINATE_STALE,
                    "indeterminate task changed during reconciliation"),
        "resolve_cancel": ("indeterminate", _CANCEL_SET, "indeterminate cancellation proof is stale",
                           "indeterminate cancellation proof lost its fence"),
        "requeue": ("indeterminate", f"{_REQUEUE_SET}, started_at=NULL, indeterminate_at=NULL, updated_at=?",
                    _INDETERMINATE_STALE, "indeterminate task changed during requeue"),
        "defer": ("indeterminate", "status='deferred', result_json=?, terminal_at=?, updated_at=?",
                  _INDETERMINATE_STALE, "indeterminate task changed during deferral"),
        "defer_stopping": ("stopping", "status='deferred', result_json=?, terminal_at=?, updated_at=?",
                           "stopping task generation changed", "stopping task changed during deferral"),
        "reopen_deferred": (
            "deferred",
            "status='indeterminate', result_json=NULL, terminal_at=NULL, started_at=?, indeterminate_at=?, updated_at=?",
            "deferred task generation changed", "deferred task changed during reopen"),
        "requeue_deferred": (
            "deferred",
            f"{_REQUEUE_SET}, result_json=NULL, started_at=NULL, terminal_at=NULL, indeterminate_at=NULL, updated_at=?",
            "deferred task generation changed", "deferred task changed during requeue"),
    }.items()}

_FOREIGN_RUNNING = f"room_id=? AND status='running' AND NOT ({_RUN_FENCE})"
_FOREIGN_RUNNING_ROWS = _q("recover.foreign", "hot read",
                           f"SELECT 1 FROM hosted_room_driver_tasks WHERE {_FOREIGN_RUNNING} LIMIT 1")
_RECOVER = _q("recover.mark", "hot write", f"""UPDATE hosted_room_driver_tasks
    SET status='indeterminate', indeterminate_at=?, updated_at=? WHERE {_FOREIGN_RUNNING}""")
_PUBLISHED_TERMINAL = _q("prune.published", "maintenance", """SELECT t.task_id, t.terminal_at
    FROM hosted_room_driver_tasks t
    WHERE t.room_id=? AND t.status IN ('settled', 'failed', 'cancelled')
      AND EXISTS (SELECT 1 FROM hosted_room_policy_publications p
                  WHERE p.room_id=t.room_id AND p.task_id=t.task_id
                    AND p.kind IN ('turn.settled', 'turn.failed', 'turn.cancelled'))
    ORDER BY t.terminal_at DESC, t.task_id ASC""",
                         reason="one room's published terminal tasks, which this prune keeps near its retention bound",
                         expect="TEMP B-TREE FOR ORDER BY")
_PRUNE = _q("prune.delete", "maintenance", "DELETE FROM hosted_room_driver_tasks WHERE room_id=? AND task_id=?")
_STATUS_COUNTS = _q("summary.counts", "user read", """SELECT status, COUNT(*) FROM hosted_room_driver_tasks
    WHERE room_id=? GROUP BY status""")
_SUMMARY_ROWS = _q("summary.rows", "user read",
                   f"SELECT * FROM hosted_room_driver_tasks WHERE room_id=? AND {_IN_STATUSES} {_TASK_ORDER}",
                   reason=f"{_ONE_ROOM_TASKS}, in the caller's statuses; json_each holds at most the eight statuses",
                   expect="TEMP B-TREE FOR ORDER BY")
# Every live room with its tasks in the shown statuses: one row per task, or one per room without any.
_CHANGE_ROWS = _q("change_rows", "user read", f"""SELECT r.room_id, r.next_seq, r.revision,
    t.task_id, t.status, t.execution_generation, t.cancel_generation
    FROM hosted_rooms AS r LEFT JOIN hosted_room_driver_tasks AS t
      ON t.room_id=r.room_id AND t.{_IN_STATUSES}
    WHERE r.disbanded_at IS NULL ORDER BY r.rowid, +t.task_id""",
                  reason="the file's live rooms (MAX_ACTIVE_ROOMS) in table order with each room's tasks in the shown "
                         "statuses, sorted by task_id (TEXT NOT NULL and unique per room: binary order is Python's "
                         "order of the task tuples); the unary + keeps the status index, so the sort is of the shown "
                         "tasks and no walk of the room's retained ones through the primary key",
                  expect="SCAN r")
_CHANGE_ROWS_ONE = _q("change_rows.one", "user read", f"""SELECT r.room_id, r.next_seq, r.revision,
    t.task_id, t.status, t.execution_generation, t.cancel_generation
    FROM hosted_rooms AS r LEFT JOIN hosted_room_driver_tasks AS t
      ON t.room_id=r.room_id AND t.{_IN_STATUSES}
    WHERE r.room_id=? AND r.disbanded_at IS NULL ORDER BY +t.task_id""",
                      reason=f"{_ONE_ROOM_TASKS}, in the shown statuses, sorted by task_id",
                      expect="TEMP B-TREE FOR ORDER BY")
_UNPUBLISHED_TASKS = _q(
    "unpublished", "user read",
    f"""SELECT t.* FROM hosted_room_driver_tasks t
    WHERE t.room_id=? AND t.status IN ('deferred', 'settled', 'failed', 'cancelled')
      AND NOT EXISTS (
          SELECT 1 FROM hosted_room_policy_publications p
          WHERE p.room_id=t.room_id AND p.task_id=t.task_id
            AND ((t.status='deferred' AND p.kind='turn.deferred'
                  AND p.execution_generation=t.execution_generation)
              OR (t.status!='deferred' AND p.kind IN ('turn.settled', 'turn.failed', 'turn.cancelled'))))
    {_TASK_ORDER}""",
    reason=_ONE_ROOM_TASKS,
    expect="TEMP B-TREE FOR ORDER BY",
)
_UNPUBLISHED_TASKS_NO_PUB = _q(
    "unpublished.no_pub", "user read",
    f"""SELECT t.* FROM hosted_room_driver_tasks t
    WHERE t.room_id=? AND t.status IN ('deferred', 'settled', 'failed', 'cancelled')
    {_TASK_ORDER}""",
    reason=_ONE_ROOM_TASKS,
    expect="TEMP B-TREE FOR ORDER BY",
)


# ------------------------------------------------------------------ row helpers

def _lease_from_row(row: HostedRow | Mapping[str, Any], *, reclaimed: bool = False) -> DriverLease:
    return DriverLease(
        room_id=row["room_id"], gateway_id=row["gateway_id"], authority_epoch=int(row["authority_epoch"]),
        process_generation=row["process_generation"], lease_generation=int(row["lease_generation"]),
        expires_at=float(row["expires_at"]), reclaimed=reclaimed)


def _identity_of(row: HostedRow) -> HostedTaskIdentity:
    return HostedTaskIdentity(
        room_id=row["room_id"], task_id=row["task_id"], thread_id=row["thread_id"], turn_id=row["turn_id"])


Replay = Callable[[HostedRow], Optional[dict[str, Any]]]


@overload
def _load_task(conn: HostedConnection, identity: HostedTaskIdentity, *,
               required: Literal[True] = True) -> HostedRow: ...


@overload
def _load_task(conn: HostedConnection, identity: HostedTaskIdentity, *,
               required: Literal[False]) -> Optional[HostedRow]: ...


def _load_task(conn: HostedConnection, identity: HostedTaskIdentity, *, required: bool = True) -> Optional[HostedRow]:
    """The stored task of ``identity``; refuses a task id bound to another turn, and a missing task when ``required``."""
    row = conn.execute(_SELECT_TASK, (identity.room_id, identity.task_id)).fetchone()
    if row is None:
        if required:
            raise TaskConflictError("task does not exist")
        return None
    if _identity_of(row) != identity:
        raise TaskConflictError("task_id is already bound to a different turn")
    return row


def _tasks_in_order(conn: HostedConnection, room_id: str, status: Optional[str] = None) -> list[HostedRow]:
    """The room's tasks, optionally of one status, in event order."""
    if status is None:
        return conn.execute(_TASKS, (room_id,)).fetchall()
    return conn.execute(_TASKS_OF_STATUS, (room_id, status)).fetchall()


def _load_active_room(conn: HostedConnection, room_id: str) -> HostedRow:
    """The room row; refuses a missing or disbanded room."""
    row = conn.execute(_ACTIVE_ROOM, (room_id,)).fetchone()
    if row is None or row["disbanded_at"] is not None:
        raise RoomUnavailableError("hosted room does not exist" if row is None else "hosted room is disbanded")
    return row


def _require_room_authority(conn: HostedConnection, room_id: str, gateway_id: str, epoch: int) -> HostedRow:
    room = _load_active_room(conn, room_id)
    if room["authority_gateway_id"] != gateway_id or int(room["authority_epoch"]) != epoch:
        raise StaleLeaseError("hosted room authority changed")
    return room


def _run_fence(lease: DriverLease) -> tuple[str, str, int]:
    """The ``_RUN_FENCE`` bind order: (gateway_id, process_generation, lease_generation)."""
    return lease.gateway_id, lease.process_generation, lease.lease_generation


def _lease_row_matches(row: Optional[HostedRow], lease: DriverLease) -> TypeGuard[HostedRow]:
    return row is not None and (
        row["gateway_id"], int(row["authority_epoch"]), row["process_generation"], int(row["lease_generation"])
    ) == (lease.gateway_id, lease.authority_epoch, lease.process_generation, lease.lease_generation)


def _require_active_lease(conn: HostedConnection, lease: DriverLease, *, now: float,
                          allow_expired: bool = False) -> HostedRow:
    """The lease row; refuses a changed room authority or a lease that is stale, released or (unless
    ``allow_expired``) expired."""
    _require_room_authority(conn, lease.room_id, lease.gateway_id, lease.authority_epoch)
    row = conn.execute(_SELECT_LEASE, (lease.room_id,)).fetchone()
    if not _lease_row_matches(row, lease) or row["released_at"] is not None or (
            not allow_expired and float(row["expires_at"]) <= now):
        raise StaleLeaseError("driver lease is stale or expired")
    return row


def _settlement(settlement_id: str, status: str, result: JsonValue, now: float) -> tuple[Replay, tuple[Any, ...]]:
    """(replay predicate, ``_SETTLE_SET`` params) of one settlement the caller has checked; the replay treats an
    identical committed settlement as idempotent and a different one as a conflict."""
    result_json = compact_json(result)

    def replay(row: HostedRow) -> Optional[dict[str, Any]]:
        if row["settlement_id"] is None:
            return None
        if (row["settlement_id"], row["settlement_status"], row["result_json"]) == (settlement_id, status, result_json):
            return task_from_row(row, idempotent=True)
        raise TaskConflictError("task already has a different terminal settlement")
    return replay, (status, settlement_id, status, result_json, now, now)


def _cancel_replay(cancel_id: str, status: str = "cancelled") -> Replay:
    """Replay predicate: same cancel_id already committed in ``status``."""
    return lambda row: (
        task_from_row(row, idempotent=True) if row["status"] == status and row["cancel_id"] == cancel_id else None)


def _generations_match(row: HostedRow, status: str, execution_generation: int, cancel_generation: int) -> bool:
    return (row["status"], int(row["execution_generation"]), int(row["cancel_generation"])) == (
        status, execution_generation, cancel_generation)


def _require_cancel_generation(row: HostedRow, expected_cancel_generation: int) -> None:
    if int(row["cancel_generation"]) != expected_cancel_generation:
        raise StaleTaskError("task cancellation generation changed")


def _statuses_json(statuses: Collection[str]) -> str:
    return json.dumps(sorted(set(statuses)))


# ------------------------------------------------------------------ the repository

class SQLiteV2HostedRoomDriverRepository:
    """Driver leases, task transitions and task reads on either hosted-room file."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store
        self._files = HostedFiles(store)

    def _write(self, placement: HostedPlacement, fn: Callable[[HostedConnection], Any]) -> Any:
        with translated():
            return self._files.write(placement, fn)

    def _read(self, placement: HostedPlacement, fn: Callable[[HostedConnection], Any], *, snapshot: bool = True) -> Any:
        with translated():
            return self._files.read(placement, fn, snapshot=snapshot)

    def _transition(
        self, placement: HostedPlacement, identity: HostedTaskIdentity, *, sql: str, set_params: tuple[Any, ...],
        fence_params: tuple[Any, ...], stale: str, now: float, lease: Optional[DriverLease] = None,
        lease_first: bool = True, replay: Optional[Replay] = None,
        guard: Optional[Callable[[HostedRow], None]] = None, allow_expired_lease: bool = False,
    ) -> dict[str, Any]:
        """Run one fenced task transition: load -> idempotent replay -> lease/fence guard -> UPDATE -> capture.

        ``sql`` binds ``(*set_params, room_id, task_id, *fence_params)`` and must hit exactly one row or ``stale`` is
        raised. ``lease_first`` checks the lease before the row load (recovery paths) instead of after the replay
        (settlement paths: an identical replay still succeeds after the lease moved on); ``allow_expired_lease``
        relaxes only that post-replay check and never the lease-first one."""
        params = (*set_params, identity.room_id, identity.task_id, *fence_params)

        def txn(conn: HostedConnection) -> dict[str, Any]:
            if lease is not None and lease_first:
                _require_active_lease(conn, lease, now=now)
            row = _load_task(conn, identity)
            if replay is not None and (replayed := replay(row)) is not None:
                return replayed
            if lease is not None and not lease_first:
                _require_active_lease(conn, lease, now=now, allow_expired=allow_expired_lease)
            if guard is not None:
                guard(row)
            fenced_update(conn, sql, params, StaleTaskError(stale))
            capture_transition_locked(conn, identity.room_id)
            return task_from_row(_load_task(conn, identity))
        return self._write(placement, txn)

    def _generation_transition(
        self, placement: HostedPlacement, identity: HostedTaskIdentity, lease: DriverLease, name: str,
        execution_generation: int, cancel_generation: int, *, now: float, set_params: tuple[Any, ...],
        replay: Optional[Replay] = None,
    ) -> dict[str, Any]:
        """Lease-first transition from ``_GENERATION_TRANSITIONS`` fenced on status + both generations."""
        status, sql, generation_stale, stale = _GENERATION_TRANSITIONS[name]

        def guard(row: HostedRow) -> None:
            if not _generations_match(row, status, execution_generation, cancel_generation):
                raise StaleTaskError(generation_stale)
        return self._transition(
            placement, identity, lease=lease, now=now, replay=replay, guard=guard, sql=sql, set_params=set_params,
            fence_params=(execution_generation, cancel_generation), stale=stale)

    def _run_fence_transition(
        self, placement: HostedPlacement, attempt: TaskAttempt, *, guard_stale: str,
        lease_generation: Callable[[Any], int] = int, **transition: Any,
    ) -> dict[str, Any]:
        """Transition fenced on this attempt's running generation under its exact lease (row guard + SQL fence).
        ``lease_generation`` casts the stored run_lease_generation: ``int`` raises on NULL, ``int(v or 0)`` reads 0."""
        lease = attempt.lease

        def guard(row: HostedRow) -> None:
            if not _generations_match(row, "running", attempt.execution_generation, attempt.cancel_generation) or (
                row["run_gateway_id"], row["run_process_generation"], lease_generation(row["run_lease_generation"])
            ) != _run_fence(lease):
                raise StaleTaskError(guard_stale)
        return self._transition(
            placement, attempt.identity, lease=lease, guard=guard,
            fence_params=(attempt.execution_generation, attempt.cancel_generation, *_run_fence(lease)), **transition)

    # ── writes ──────────────────────────────────────────────────────────────

    def acquire_lease(self, *, placement: HostedPlacement, room_id: str, gateway_id: str, authority_epoch: int,
                      process_generation: str, ttl_seconds: float, now: Optional[float] = None) -> DriverLease:
        """Take or extend the room's lease for this process generation, reclaiming one that is expired, released or
        held under another authority."""
        now = clock(now)
        expires_at = now + float(ttl_seconds)

        def txn(conn: HostedConnection) -> DriverLease:
            _require_room_authority(conn, room_id, gateway_id, authority_epoch)
            row = conn.execute(_SELECT_LEASE, (room_id,)).fetchone()
            if row is None:
                conn.execute(_INSERT_LEASE, (room_id, gateway_id, authority_epoch, process_generation, expires_at,
                                             now, now))
                return _lease_from_row(conn.execute(_SELECT_LEASE, (room_id,)).one())
            same_authority = row["gateway_id"] == gateway_id and int(row["authority_epoch"]) == authority_epoch
            live = row["released_at"] is None and float(row["expires_at"]) > now
            if same_authority and row["process_generation"] == process_generation and live:
                renewed_expiry = max(float(row["expires_at"]), expires_at)
                conn.execute(_EXTEND_LEASE, (renewed_expiry, now, room_id, int(row["lease_generation"])))
                return _lease_from_row({**dict(row), "expires_at": renewed_expiry})
            if same_authority and live:
                raise LeaseHeldError("room driver lease is held by another generation")
            fenced_update(conn, _RECLAIM_LEASE, (
                gateway_id, authority_epoch, process_generation, expires_at, now, now, room_id,
                int(row["lease_generation"]), gateway_id, authority_epoch, now),
                LeaseHeldError("room driver lease changed during acquisition"))
            return _lease_from_row(conn.execute(_SELECT_LEASE, (room_id,)).one(), reclaimed=True)
        return self._write(placement, txn)

    def renew_lease(self, lease: DriverLease, *, placement: HostedPlacement, ttl_seconds: float,
                    now: Optional[float] = None) -> DriverLease:
        """Extend a live lease; its expiry never moves backwards."""
        now = clock(now)
        requested_expiry = now + float(ttl_seconds)

        def txn(conn: HostedConnection) -> DriverLease:
            current = _require_active_lease(conn, lease, now=now)
            expires_at = max(float(current["expires_at"]), requested_expiry)
            fenced_update(conn, _RENEW_LEASE, (expires_at, now, lease.room_id, *_run_fence(lease), now),
                          StaleLeaseError("driver lease changed during renewal"))
            return dataclasses.replace(lease, expires_at=expires_at, reclaimed=False)
        return self._write(placement, txn)

    def release_lease(self, lease: DriverLease, *, placement: HostedPlacement,
                      now: Optional[float] = None) -> LeaseRelease:
        """Release the lease unless a task is running; releasing it again replays."""
        now = clock(now)

        def txn(conn: HostedConnection) -> LeaseRelease:
            _require_room_authority(conn, lease.room_id, lease.gateway_id, lease.authority_epoch)
            row = conn.execute(_SELECT_LEASE, (lease.room_id,)).fetchone()
            if not _lease_row_matches(row, lease):
                raise StaleLeaseError("driver lease is stale")
            if row["released_at"] is not None:
                return LeaseRelease(lease=_lease_from_row(row), idempotent=True)
            if float(row["expires_at"]) <= now:
                raise StaleLeaseError("driver lease expired before release")
            if conn.execute(_RUNNING, (lease.room_id,)).fetchone() is not None:
                raise InvalidTaskTransitionError("cannot release a room lease while tasks are running")
            conn.execute(_RELEASE_LEASE, (now, now, now, lease.room_id, lease.lease_generation))
            return LeaseRelease(
                lease=_lease_from_row({**dict(row), "expires_at": now, "updated_at": now, "released_at": now}),
                idempotent=False)
        return self._write(placement, txn)

    def admit_task(self, identity: HostedTaskIdentity, *, placement: HostedPlacement, payload: Mapping[str, JsonValue],
                   now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Queue a task in a live room; the same task with the same payload replays."""
        normalized_payload, payload_json, payload_digest = normalize_task_payload(dict(payload))
        now = clock(now)

        def txn(conn: HostedConnection) -> dict[str, Any]:
            _load_active_room(conn, identity.room_id)
            existing = _load_task(conn, identity, required=False)
            if existing is not None:
                if existing["payload_digest"] != payload_digest or existing["payload_json"] != payload_json:
                    raise TaskConflictError("task_id is already bound to a different payload")
                return task_from_row(existing, idempotent=True)
            if conn.execute(_TASK_FOR_TURN, (identity.room_id, identity.thread_id,
                                             identity.turn_id)).fetchone() is not None:
                raise TaskConflictError("thread_id and turn_id are already bound to a task")
            conn.execute(_ADMIT, (*dataclasses.astuple(identity), normalized_payload["source_event_seq"], payload_json,
                                  payload_digest, now, now))
            capture_transition_locked(conn, identity.room_id)
            return task_from_row(_load_task(conn, identity))
        return self._write(placement, txn)

    def start_task(self, identity: HostedTaskIdentity, lease: DriverLease, *, placement: HostedPlacement,
                   expected_cancel_generation: int, now: Optional[float] = None) -> TaskAttempt:
        """Start the next queued task in event order under the lease, once no earlier task awaits recovery."""
        now = clock(now)

        def txn(conn: HostedConnection) -> TaskAttempt:
            _require_active_lease(conn, lease, now=now)
            row = _load_task(conn, identity)
            _require_cancel_generation(row, expected_cancel_generation)
            if row["status"] != "queued":
                raise InvalidTaskTransitionError(f"cannot start task in state '{row['status']}'")
            if conn.execute(_BLOCKING, (identity.room_id,)).fetchone() is not None:
                raise InvalidTaskTransitionError("room recovery must resolve the prior task before starting new work")
            next_queued = conn.execute(_NEXT_QUEUED, (identity.room_id,)).fetchone()
            if next_queued is None or next_queued["task_id"] != identity.task_id:
                raise InvalidTaskTransitionError("task is not next in the hosted room event order")
            execution_generation = int(row["execution_generation"]) + 1
            fenced_update(conn, _START, (execution_generation, *_run_fence(lease), now, now, identity.room_id,
                                         identity.task_id, expected_cancel_generation),
                          StaleTaskError("task changed during start"))
            capture_transition_locked(conn, identity.room_id)
            return TaskAttempt(identity=identity, lease=lease, execution_generation=execution_generation,
                               cancel_generation=expected_cancel_generation)
        return self._write(placement, txn)

    def settle_task(self, attempt: TaskAttempt, *, placement: HostedPlacement, settlement_id: str,
                    status: TerminalStatus, result: JsonValue, now: Optional[float] = None,
                    allow_expired_lease: bool = False) -> Mapping[str, JsonValue]:
        """Settle a running attempt; the replay check comes before the lease check, so an identical settlement
        replays. ``allow_expired_lease`` (the live in-process settle) drops only that check's expiry term."""
        now = clock(now)
        replay, set_params = _settlement(settlement_id, status, result, now)
        return self._run_fence_transition(
            placement, attempt, guard_stale="task attempt is stale or cancelled", lease_first=False, now=now,
            replay=replay, sql=_SETTLE_RUNNING_SQL, set_params=set_params, stale="task changed during settlement",
            allow_expired_lease=allow_expired_lease)

    def settle_stopping_task(self, identity: HostedTaskIdentity, lease: DriverLease, *, placement: HostedPlacement,
                             expected_execution_generation: int, expected_cancel_generation: int, settlement_id: str,
                             status: TerminalStatus, result: JsonValue,
                             now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Settle a stopping task; the replay check comes before the lease check."""
        now = clock(now)
        replay, set_params = _settlement(settlement_id, status, result, now)
        return self._transition(
            placement, identity, lease=lease, lease_first=False, now=now, replay=replay, sql=_SETTLE_STOPPING_SQL,
            set_params=set_params, fence_params=(expected_execution_generation, expected_cancel_generation),
            stale="task completion lost the stop race")

    def resolve_indeterminate_task(self, identity: HostedTaskIdentity, lease: DriverLease, *,
                                   placement: HostedPlacement, expected_execution_generation: int,
                                   expected_cancel_generation: int, settlement_id: str, status: TerminalStatus,
                                   result: JsonValue, now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Settle an indeterminate task under the lease."""
        now = clock(now)
        replay, set_params = _settlement(settlement_id, status, result, now)
        return self._generation_transition(
            placement, identity, lease, "resolve", expected_execution_generation, expected_cancel_generation, now=now,
            replay=replay, set_params=set_params)

    def resolve_indeterminate_cancellation(self, identity: HostedTaskIdentity, lease: DriverLease, *,
                                           placement: HostedPlacement, expected_execution_generation: int,
                                           expected_cancel_generation: int, cancel_id: str,
                                           now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Cancel an indeterminate task under the lease."""
        now = clock(now)
        return self._generation_transition(
            placement, identity, lease, "resolve_cancel", expected_execution_generation, expected_cancel_generation,
            now=now, replay=_cancel_replay(cancel_id), set_params=(expected_cancel_generation + 1, cancel_id, now, now))

    def requeue_indeterminate_task(self, identity: HostedTaskIdentity, lease: DriverLease, *,
                                   placement: HostedPlacement, expected_execution_generation: int,
                                   expected_cancel_generation: int,
                                   now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Return an indeterminate task to the queue under the lease."""
        now = clock(now)
        return self._generation_transition(
            placement, identity, lease, "requeue", expected_execution_generation, expected_cancel_generation, now=now,
            set_params=(now,))

    def defer_indeterminate_task(self, identity: HostedTaskIdentity, lease: DriverLease, *, placement: HostedPlacement,
                                 expected_execution_generation: int, expected_cancel_generation: int, reason: str,
                                 now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Defer an indeterminate task with a retryable reason; the same deferral replays."""
        return self._defer(placement, identity, lease, "defer", expected_execution_generation,
                           expected_cancel_generation, reason=reason, now=now)

    def defer_unconfirmed_stop(self, identity: HostedTaskIdentity, lease: DriverLease, *, placement: HostedPlacement,
                               expected_execution_generation: int, expected_cancel_generation: int, reason: str,
                               now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Defer a stopping task whose Stop its member never confirmed; the same deferral replays."""
        return self._defer(placement, identity, lease, "defer_stopping", expected_execution_generation,
                           expected_cancel_generation, reason=reason, now=now)

    def _defer(self, placement: HostedPlacement, identity: HostedTaskIdentity, lease: DriverLease, name: str,
               expected_execution_generation: int, expected_cancel_generation: int, *, reason: str,
               now: Optional[float]) -> dict[str, Any]:
        result_json = compact_json({"reason": reason, "retryable": True})
        now = clock(now)

        def replay(row: HostedRow) -> Optional[dict[str, Any]]:
            deferred = _generations_match(row, "deferred", expected_execution_generation, expected_cancel_generation)
            return task_from_row(row, idempotent=True) if deferred and row["result_json"] == result_json else None
        return self._generation_transition(
            placement, identity, lease, name, expected_execution_generation, expected_cancel_generation, now=now,
            replay=replay, set_params=(result_json, now, now))

    def requeue_deferred_task(self, identity: HostedTaskIdentity, lease: DriverLease, *, placement: HostedPlacement,
                              expected_execution_generation: int, expected_cancel_generation: int,
                              now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Return a deferred task to the queue under the lease."""
        now = clock(now)
        return self._generation_transition(
            placement, identity, lease, "requeue_deferred", expected_execution_generation, expected_cancel_generation,
            now=now, set_params=(now,))

    def reopen_deferred_task(self, identity: HostedTaskIdentity, lease: DriverLease, *, placement: HostedPlacement,
                             expected_execution_generation: int, expected_cancel_generation: int,
                             now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Return a deferred task to indeterminate at its same generations under the lease; its attempt clock
        restarts."""
        now = clock(now)
        return self._generation_transition(
            placement, identity, lease, "reopen_deferred", expected_execution_generation, expected_cancel_generation,
            now=now, set_params=(now, now, now))

    def requeue_not_admitted_task(self, attempt: TaskAttempt, *, placement: HostedPlacement,
                                  now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Requeue a running attempt that was not admitted, under its exact lease; a NULL run lease generation reads
        0."""
        now = clock(now)

        def replay(row: HostedRow) -> Optional[dict[str, Any]]:
            requeued = _generations_match(row, "queued", attempt.execution_generation, attempt.cancel_generation) and (
                row["run_gateway_id"], row["run_process_generation"], row["run_lease_generation"]) == (None, None, None)
            return task_from_row(row, idempotent=True) if requeued else None
        return self._run_fence_transition(
            placement, attempt, guard_stale="not-admitted task attempt lost its fence",
            lease_generation=lambda value: int(value or 0), now=now, replay=replay, sql=_REQUEUE_RUNNING_SQL,
            set_params=(now,), stale="not-admitted task changed during requeue")

    def cancel_task(self, identity: HostedTaskIdentity, *, placement: HostedPlacement, cancel_id: str,
                    expected_cancel_generation: int, now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Cancel a queued or deferred task; running work goes through ``begin_task_cancel``."""
        now = clock(now)

        def guard(row: HostedRow) -> None:
            if row["status"] in TERMINAL_STATUSES:
                raise InvalidTaskTransitionError(f"cannot cancel task in state '{row['status']}'")
            if row["status"] not in {"queued", "deferred"}:
                raise InvalidTaskTransitionError("running work requires acknowledged two-phase cancellation")
            _require_cancel_generation(row, expected_cancel_generation)
        return self._transition(
            placement, identity, now=now, replay=_cancel_replay(cancel_id), guard=guard, sql=_CANCEL_QUEUED_SQL,
            set_params=(expected_cancel_generation + 1, cancel_id, now, now), fence_params=(expected_cancel_generation,),
            stale="task changed during cancellation")

    def begin_task_cancel(self, identity: HostedTaskIdentity, *, placement: HostedPlacement, cancel_id: str,
                          expected_cancel_generation: int, now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Move a running or indeterminate task to ``stopping`` under the next cancel generation."""
        now = clock(now)

        def guard(row: HostedRow) -> None:
            if row["status"] in TERMINAL_STATUSES or row["status"] == "queued":
                raise InvalidTaskTransitionError(f"cannot request remote stop in state '{row['status']}'")
            _require_cancel_generation(row, expected_cancel_generation)
        return self._transition(
            placement, identity, now=now, replay=_cancel_replay(cancel_id, "stopping"), guard=guard,
            sql=_BEGIN_STOP_SQL, set_params=(expected_cancel_generation + 1, cancel_id, now),
            fence_params=(expected_cancel_generation,), stale="task changed during stop request")

    def complete_task_cancel(self, identity: HostedTaskIdentity, *, placement: HostedPlacement, cancel_id: str,
                             expected_cancel_generation: int, now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Cancel a stopping task once its stop is acknowledged."""
        now = clock(now)

        def guard(row: HostedRow) -> None:
            if (row["status"], row["cancel_id"], int(row["cancel_generation"])) != (
                    "stopping", cancel_id, expected_cancel_generation):
                raise StaleTaskError("task stop acknowledgement is stale")
        return self._transition(
            placement, identity, now=now, replay=_cancel_replay(cancel_id), guard=guard, sql=_COMPLETE_STOP_SQL,
            set_params=(now, now), fence_params=(cancel_id, expected_cancel_generation),
            stale="task changed during stop acknowledgement")

    def mark_attempt_indeterminate(self, attempt: TaskAttempt, lease: DriverLease, *, placement: HostedPlacement,
                                   now: Optional[float] = None) -> None:
        """Mark exactly this running attempt indeterminate under an active lease of the room, whichever lease ran
        it; an attempt no longer running at its generations is left as it is."""
        now = clock(now)
        identity = attempt.identity

        def txn(conn: HostedConnection) -> None:
            _require_active_lease(conn, lease, now=now)
            row = _load_task(conn, identity)
            if not _generations_match(row, "running", attempt.execution_generation, attempt.cancel_generation):
                return
            conn.execute(_MARK_INDETERMINATE, (now, now, identity.room_id, identity.task_id,
                                               attempt.execution_generation, attempt.cancel_generation))
            capture_transition_locked(conn, lease.room_id)
        self._write(placement, txn)

    def recover_room(self, lease: DriverLease, *, placement: HostedPlacement,
                     now: Optional[float] = None) -> RoomRecovery:
        """Mark running tasks of other leases indeterminate and list the room's queued and indeterminate tasks."""
        now = clock(now)
        fence = (lease.room_id, *_run_fence(lease))

        def txn(conn: HostedConnection) -> RoomRecovery:
            _require_active_lease(conn, lease, now=now)
            if conn.execute(_FOREIGN_RUNNING_ROWS, fence).fetchone() is not None:
                conn.execute(_RECOVER, (now, now, *fence))
            capture_transition_locked(conn, lease.room_id)
            queued, indeterminate = (
                tuple(_identity_of(row) for row in _tasks_in_order(conn, lease.room_id, status))
                for status in ("queued", "indeterminate"))
            return RoomRecovery(queued=queued, indeterminate=indeterminate)
        return self._write(placement, txn)

    def prune_published_terminal_tasks(self, *, placement: HostedPlacement, room_id: str, now: Optional[float] = None,
                                       retention_seconds: float = TERMINAL_TASK_RETENTION_SECONDS,
                                       retain: int = MAX_RETAINED_TERMINAL_TASKS) -> int:
        """Delete published terminal tasks past retention or beyond the newest ``retain``, at most one batch."""
        now = clock(now)
        cutoff = now - float(retention_seconds)

        def txn(conn: HostedConnection) -> int:
            rows = conn.execute(_PUBLISHED_TERMINAL, (room_id,)).fetchall()
            candidates = [
                str(row["task_id"]) for index, row in enumerate(rows)
                if index >= retain or (row["terminal_at"] is not None and float(row["terminal_at"]) <= cutoff)
            ][:MAX_TASK_PRUNE_BATCH]
            if not candidates:
                return 0
            return max(0, conn.executemany(_PRUNE, ((room_id, task_id) for task_id in candidates)).rowcount)
        return self._write(placement, txn)

    # ── reads ───────────────────────────────────────────────────────────────

    def get_task(self, identity: HostedTaskIdentity, *, placement: HostedPlacement) -> Mapping[str, JsonValue]:
        return self._read(placement, lambda conn: task_from_row(_load_task(conn, identity)))

    def list_tasks(self, *, placement: HostedPlacement, room_id: str,
                   status: Optional[TaskStatus] = None) -> tuple[Mapping[str, JsonValue], ...]:
        return self._read(placement, lambda conn: tuple(
            task_from_row(row) for row in _tasks_in_order(conn, room_id, status)), snapshot=False)

    def task_by_id(self, *, placement: HostedPlacement, room_id: str,
                   task_id: str) -> Optional[Mapping[str, JsonValue]]:
        def read(conn: HostedConnection) -> Optional[dict[str, Any]]:
            row = conn.execute(_SELECT_TASK, (room_id, task_id)).fetchone()
            return task_from_row(row) if row is not None else None
        return self._read(placement, read)

    def unpublished_tasks(self, *, placement: HostedPlacement,
                          room_id: str) -> tuple[Mapping[str, JsonValue], ...]:
        def read(conn: HostedConnection) -> tuple[dict[str, Any], ...]:
            has_pub = conn.execute(TABLE_PRESENT, ("hosted_room_policy_publications",)).fetchone() is not None
            stmt = _UNPUBLISHED_TASKS if has_pub else _UNPUBLISHED_TASKS_NO_PUB
            return tuple(task_from_row(row) for row in conn.execute(stmt, (room_id,)))
        return self._read(placement, read)

    def room_task_summary(self, *, placement: HostedPlacement, room_id: str,
                          statuses: Collection[str]) -> tuple[Mapping[str, int], tuple[Mapping[str, JsonValue], ...]]:
        """Counts per status and the tasks in ``statuses``, from one read snapshot."""
        statuses = tuple(statuses)

        def read(conn: HostedConnection) -> tuple[dict[str, int], list[HostedRow]]:
            counts = {str(status): int(count) for status, count in conn.execute(_STATUS_COUNTS, (room_id,))}
            rows = conn.execute(_SUMMARY_ROWS, (room_id, _statuses_json(statuses))).fetchall() if statuses else []
            return counts, rows
        counts, rows = self._read(placement, read)
        return counts, tuple(task_from_row(row) for row in rows)

    def room_change_rows(self, *, placement: HostedPlacement,
                         statuses: Collection[str] = SHOWN_TASK_STATUSES,
                         room_id: Optional[str] = None) -> Mapping[str, RoomChangeRows]:
        """Every live room's ``(next_seq, revision)`` with its tasks in ``statuses`` as sorted
        ``(task_id, status, execution_generation, cancel_generation)``."""
        statuses_json = _statuses_json(statuses)

        def read(conn: HostedConnection) -> dict[str, RoomChangeRows]:
            # A read-only handle sets nothing up: a file without the room tables holds no rooms.
            if self._store.read_only and conn.execute(TABLE_PRESENT, ("hosted_rooms",)).fetchone() is None:
                return {}
            rooms: dict[str, tuple[int, int, list[tuple[Any, ...]]]] = {}
            rows = (conn.execute(_CHANGE_ROWS, (statuses_json,)) if room_id is None
                    else conn.execute(_CHANGE_ROWS_ONE, (statuses_json, room_id)))
            for row in rows:
                _, _, tasks = rooms.setdefault(row[0], (row[1], row[2], []))
                if row[3] is not None:
                    tasks.append(tuple(row)[3:])
            return {rid: RoomChangeRows(next_seq, revision, tuple(tasks))  # sorted by _CHANGE_ROWS (V2GC-N3)
                    for rid, (next_seq, revision, tasks) in rooms.items()}
        if self._store.read_only and placement == "shared" and not self._files.path(placement).is_file():
            return {}
        return self._read(placement, read)

    def get_task_for_turn(self, identity: HostedTaskIdentity, *,
                          placement: HostedPlacement) -> Optional[Mapping[str, JsonValue]]:
        """The task bound to this thread and turn, or None."""
        def read(conn: HostedConnection) -> Optional[dict[str, Any]]:
            row = conn.execute(_TASK_FOR_TURN, (identity.room_id, identity.thread_id, identity.turn_id)).fetchone()
            return task_from_row(row) if row is not None else None
        return self._read(placement, read)


register_repository("hosted_room_driver", SQLiteV2HostedRoomDriverRepository)
