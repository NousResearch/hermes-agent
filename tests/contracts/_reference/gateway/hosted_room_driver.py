"""In-memory reference ``HostedRoomDriverRepository``: room driver leases and tasks over the placement's hosted-room tables.

Leases are ``hosted_room_driver_leases`` rows keyed by ``room_id``; tasks are ``hosted_room_driver_tasks`` rows under ``[room_id][task_id]``, both in ``hosted_room_tables``. Every write is one ``write_tables`` block, so any refusal leaves both tables as they were; the task transitions live in ``hosted_room_driver_tasks``. The caller-side validators (identifiers, generations, TTL and clock windows, settlement shapes, the payload normalization before ``admit_task``) stay with the caller; the reference re-derives the stored payload JSON and digest with the same normalization and encodes results and deferral reasons as compact JSON. Every write that changes a task runs the work-record capture (``hosted_room_work``) after its update.

Reference limits: ``prune_published_terminal_tasks`` reads ``hosted_room_policy_publications``, which the reference creates on first touch, so the absent-table case (it returns 0) never arises. A fence the guard before it already proved (the ``... changed during ...`` refusals after a matching guard) cannot fail in one atomic step; the fences without a guard (``settle_stopping_task``, ``begin_task_cancel`` on a ``deferred`` or ``stopping`` row) refuse on the fenced update itself.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Collection, Mapping
from typing import Any

from persistence import JsonValue
from persistence.gateway.hosted_rooms import (
    SHOWN_TASK_STATUSES,
    DriverLease,
    HostedPlacement,
    HostedTaskIdentity,
    InvalidTaskTransitionError,
    LeaseHeldError,
    LeaseRelease,
    RoomChangeRows,
    RoomRecovery,
    StaleLeaseError,
    TaskStatus,
)
from session_rules.hosted_tasks import MAX_TASK_PRUNE_BATCH

from ..backend import register_repository
from . import hosted_room_rules as rules
from .hosted_room_driver_tasks import (
    DriverTaskMixin,
    Row,
    followup_fenced,
    lease_row_matches,
    load_task,
    require_active_lease,
    require_room_authority,
    run_fence,
    tasks_in_order,
)
from .hosted_room_tables import event_from_row, read_tables, task_view, write_tables
from .hosted_room_work import capture_transition_locked

__all__ = ["InMemoryHostedRoomDriverRepository"]

# Terminal-task retention: age and count.
TERMINAL_TASK_RETENTION_SECONDS = 30 * 24 * 60 * 60
MAX_RETAINED_TERMINAL_TASKS = 2048
_TERMINAL_PUBLICATIONS = frozenset({"turn.settled", "turn.failed", "turn.cancelled"})


def _lease_from_row(row: Row, *, reclaimed: bool = False) -> DriverLease:
    """The lease record of a lease row."""
    return DriverLease(
        room_id=row["room_id"], gateway_id=row["gateway_id"], authority_epoch=int(row["authority_epoch"]),
        process_generation=row["process_generation"], lease_generation=int(row["lease_generation"]),
        expires_at=float(row["expires_at"]), reclaimed=reclaimed)


def _taken_over(row: Row, *, gateway_id: str, authority_epoch: int, now: float) -> bool:
    """The takeover fence of ``acquire_lease``: another authority, or a released or expired lease."""
    return (row["gateway_id"] != gateway_id or int(row["authority_epoch"]) != authority_epoch
            or row["released_at"] is not None or float(row["expires_at"]) <= now)


class InMemoryHostedRoomDriverRepository(DriverTaskMixin):
    """Driver leases, task transitions and task reads on either placement."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def acquire_lease(self, *, placement: HostedPlacement, room_id: str, gateway_id: str, authority_epoch: int, process_generation: str, ttl_seconds: float, now: float | None = None) -> DriverLease:
        now = rules.clock(now)
        expires_at = now + float(ttl_seconds)
        with write_tables(self._store, placement) as tables:
            require_room_authority(tables, room_id, gateway_id, authority_epoch)
            leases = tables["hosted_room_driver_leases"]
            row = leases.get(room_id)
            if row is None:
                leases[room_id] = {
                    "room_id": room_id, "gateway_id": gateway_id, "authority_epoch": authority_epoch,
                    "process_generation": process_generation, "lease_generation": 1, "expires_at": expires_at,
                    "acquired_at": now, "updated_at": now, "released_at": None}
                return _lease_from_row(leases[room_id])
            same_authority = row["gateway_id"] == gateway_id and int(row["authority_epoch"]) == authority_epoch
            live = row["released_at"] is None and float(row["expires_at"]) > now
            if same_authority and row["process_generation"] == process_generation and live:
                row.update(expires_at=max(float(row["expires_at"]), expires_at), updated_at=now)
                return _lease_from_row(row)
            if same_authority and live:
                raise LeaseHeldError("room driver lease is held by another generation")
            if not _taken_over(row, gateway_id=gateway_id, authority_epoch=authority_epoch, now=now):
                raise LeaseHeldError("room driver lease changed during acquisition")
            row.update(
                gateway_id=gateway_id, authority_epoch=authority_epoch, process_generation=process_generation,
                lease_generation=int(row["lease_generation"]) + 1, expires_at=expires_at, acquired_at=now, updated_at=now,
                released_at=None)
            return _lease_from_row(row, reclaimed=True)

    def renew_lease(self, lease: DriverLease, *, placement: HostedPlacement, ttl_seconds: float, now: float | None = None) -> DriverLease:
        now = rules.clock(now)
        requested = now + float(ttl_seconds)
        with write_tables(self._store, placement) as tables:
            current = require_active_lease(tables, lease, now=now)
            expires_at = max(float(current["expires_at"]), requested)
            if ((current["gateway_id"], current["process_generation"], int(current["lease_generation"])) != run_fence(lease)
                    or current["released_at"] is not None or float(current["expires_at"]) <= now):
                raise StaleLeaseError("driver lease changed during renewal")
            current.update(expires_at=expires_at, updated_at=now)
            return dataclasses.replace(lease, expires_at=expires_at, reclaimed=False)

    def release_lease(self, lease: DriverLease, *, placement: HostedPlacement, now: float | None = None) -> LeaseRelease:
        now = rules.clock(now)
        with write_tables(self._store, placement) as tables:
            require_room_authority(tables, lease.room_id, lease.gateway_id, lease.authority_epoch)
            row = tables["hosted_room_driver_leases"].get(lease.room_id)
            if row is None or not lease_row_matches(row, lease):
                raise StaleLeaseError("driver lease is stale")
            if row["released_at"] is not None:
                return LeaseRelease(lease=_lease_from_row(row), idempotent=True)
            if float(row["expires_at"]) <= now:
                raise StaleLeaseError("driver lease expired before release")
            if any(task["status"] == "running" for task in tables["hosted_room_driver_tasks"].get(lease.room_id, {}).values()):
                raise InvalidTaskTransitionError("cannot release a room lease while tasks are running")
            row.update(expires_at=now, updated_at=now, released_at=now)
            return LeaseRelease(lease=_lease_from_row(row), idempotent=False)

    def recover_room(self, lease: DriverLease, *, placement: HostedPlacement, now: float | None = None) -> RoomRecovery:
        now = rules.clock(now)
        with write_tables(self._store, placement) as tables:
            require_active_lease(tables, lease, now=now)
            fence = run_fence(lease)
            for row in tasks_in_order(tables, lease.room_id, "running"):
                # NOT (run fence equals this lease's): a stored NULL makes the comparison unknown, so only a differing stored value selects the row.
                if any(stored is not None and stored != expected for stored, expected in zip((row["run_gateway_id"], row["run_process_generation"], row["run_lease_generation"]), fence, strict=True)):
                    row.update(status="indeterminate", indeterminate_at=now, updated_at=now)
            capture_transition_locked(tables, lease.room_id)
            queued, indeterminate = (
                tuple(HostedTaskIdentity(row["room_id"], row["task_id"], row["thread_id"], row["turn_id"]) for row in tasks_in_order(tables, lease.room_id, status))
                for status in ("queued", "indeterminate"))
            return RoomRecovery(queued=queued, indeterminate=indeterminate)

    def prune_published_terminal_tasks(self, *, placement: HostedPlacement, room_id: str, now: float | None = None, retention_seconds: float = TERMINAL_TASK_RETENTION_SECONDS, retain: int = MAX_RETAINED_TERMINAL_TASKS) -> int:
        now = rules.clock(now)
        with write_tables(self._store, placement) as tables:
            published = {key[0] for key in tables["hosted_room_policy_publications"].get(room_id, {}) if key[1] in _TERMINAL_PUBLICATIONS}
            all_rows = tables["hosted_room_driver_tasks"].get(room_id, {}).values()
            def batch(row):
                payload = task_view(row)["payload"]
                members = payload.get("parallel_members")
                return (row["thread_id"], row["source_event_seq"], tuple(members)) if members else None
            unfinished = {batch(row) for row in all_rows if row["status"] in {"queued", "running", "indeterminate", "stopping", "deferred"}}
            unfinished.discard(None)
            referenced = {ref["task_id"] for row in all_rows
                          if (ref := task_view(row)["payload"].get("room_followup"))}
            rows = [row for row in all_rows
                    if row["status"] in {"settled", "failed", "cancelled"} and row["task_id"] in published
                    and row["task_id"] not in tables["hosted_room_followups"].get(room_id, {})
                    and row["task_id"] not in referenced and batch(row) not in unfinished]
            # ORDER BY terminal_at DESC, task_id ASC: SQLite sorts NULL below every number, so a NULL terminal_at comes last.
            rows.sort(key=lambda row: (row["terminal_at"] is None, -float(row["terminal_at"] or 0.0), row["task_id"]))
            cutoff = now - float(retention_seconds)
            candidates = [
                str(row["task_id"]) for index, row in enumerate(rows)
                if index >= retain or (row["terminal_at"] is not None and float(row["terminal_at"]) <= cutoff)][:MAX_TASK_PRUNE_BATCH]
            tasks = tables["hosted_room_driver_tasks"].get(room_id, {})
            for task_id in candidates:
                del tasks[task_id]
            return len(candidates)

    def pending_followups(self, *, placement, room_id):
        tables = read_tables(self._store, placement)
        owed = tables["hosted_room_followups"].get(room_id, {})
        if not owed:
            return ()
        room = tables["hosted_rooms"][room_id]
        events = [event_from_row(row) for _, row in sorted(tables["hosted_room_events"][room_id].items())]
        pending = []
        rows = tables["hosted_room_driver_tasks"][room_id]
        for row in tasks_in_order(tables, room_id):
            if row["task_id"] not in owed:
                continue
            generation, epoch = owed[row["task_id"]]
            if row["execution_generation"] != generation:
                continue
            parent = task_view(row)
            source = next(e for e in events if e["seq"] == row["source_event_seq"] and e["kind"] == "message.user")
            current = next((e for e in reversed(events) if e["seq"] > source["seq"] and e["kind"] == "message.user"
                            and e["payload"]["thread_id"] == row["thread_id"]), source)
            discussion = [e for e in events if e["payload"].get("discussion_event_id") == current["event_id"]]
            latest = next((e for e in reversed(discussion) if e["kind"] in {"room.activity", "room.continued"}), None)
            depth, link = 1, parent
            while ref := link["payload"].get("room_followup"):
                bound = rows.get(ref["task_id"])
                if not bound or bound["execution_generation"] != ref["execution_generation"]:
                    break
                depth += 1
                link = task_view(bound)
            pending.append({"task": parent, "source": source, "discussion": current, "chain_depth": depth,
                            "stopped": followup_fenced(tables, row, epoch, parent["payload"]["target_member_id"]),
                            "cursor": room["next_seq"] - 1,
                            "messages": sum(e["kind"] == "message.member" for e in discussion),
                            "continues": sum(e["kind"] == "room.continued" for e in discussion),
                            "discussion_status": latest["payload"].get("status") if latest else None})
        return tuple(pending)

    def delegation_activity_attempts(self, *, placement, room_id, member_id):
        tables = read_tables(self._store, placement)
        tasks = [task_view(row) for row in tables["hosted_room_driver_tasks"].get(room_id, {}).values()]
        eligible = [t for t in tasks if t["payload"].get("target_member_id") == member_id and t["execution_generation"] > 0 and t["started_at"] is not None
                    and (t["status"] == "running" or "room_followup" in t["payload"]
                         or isinstance(t["result"], dict) and "room_followup" in t["result"])]
        ordered = sorted(eligible, key=lambda t: (-t["started_at"], t["identity"].task_id))
        owed = tables["hosted_room_followups"].get(room_id, {})
        outstanding = [t for t in ordered if t["identity"].task_id in owed][:3]
        return tuple(outstanding + [t for t in ordered[:3] if t not in outstanding])

    def dismiss_followup(self, identity, *, placement, execution_generation):
        with write_tables(self._store, placement) as tables:
            owed = tables.rows("hosted_room_followups", identity.room_id)
            if identity.task_id in owed and owed[identity.task_id][0] == execution_generation:
                del owed[identity.task_id]

    def get_task(self, identity: HostedTaskIdentity, *, placement: HostedPlacement) -> Mapping[str, JsonValue]:
        row = load_task(read_tables(self._store, placement), identity)
        assert row is not None
        return task_view(row)

    def list_tasks(self, *, placement: HostedPlacement, room_id: str, status: TaskStatus | None = None) -> tuple[Mapping[str, JsonValue], ...]:
        return tuple(task_view(row) for row in tasks_in_order(read_tables(self._store, placement), room_id, status))

    def room_task_summary(self, *, placement: HostedPlacement, room_id: str, statuses: Collection[str]) -> tuple[Mapping[str, int], tuple[Mapping[str, JsonValue], ...]]:
        tables = read_tables(self._store, placement)
        counts = Counter(str(row["status"]) for row in tables["hosted_room_driver_tasks"].get(room_id, {}).values())
        wanted = frozenset(statuses)
        return dict(counts), tuple(task_view(row) for row in tasks_in_order(tables, room_id) if row["status"] in wanted)

    def room_change_rows(self, *, placement: HostedPlacement, statuses: Collection[str] = SHOWN_TASK_STATUSES) -> Mapping[str, RoomChangeRows]:
        tables = read_tables(self._store, placement)
        wanted = frozenset(statuses)
        return {
            room_id: RoomChangeRows(int(room["next_seq"]), int(room["revision"]), tuple(sorted(
                (str(row["task_id"]), str(row["status"]), int(row["execution_generation"]), int(row["cancel_generation"]))
                for row in tables["hosted_room_driver_tasks"].get(room_id, {}).values() if row["status"] in wanted)))
            for room_id, room in tables["hosted_rooms"].items() if room["disbanded_at"] is None}

    def get_task_for_turn(self, identity: HostedTaskIdentity, *, placement: HostedPlacement) -> Mapping[str, JsonValue] | None:
        rows = read_tables(self._store, placement)["hosted_room_driver_tasks"].get(identity.room_id, {}).values()
        row = next((row for row in rows if (row["thread_id"], row["turn_id"]) == (identity.thread_id, identity.turn_id)), None)
        return task_view(row) if row is not None else None


register_repository("hosted_room_driver", InMemoryHostedRoomDriverRepository)
