"""Independent room assignments and owed follow-up reports for hosted rooms.

Only the driver records decide when an assignment is done. A member can finish its turn while
its children still run; the reporting turn then owns that seat until its own children are done.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from gateway import hosted_room_discussion as discussion
from gateway import hosted_room_driver as driver
from gateway import hosted_rooms
from gateway.hosted_room_handoffs import followup_plan
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import (
    AuthorityConflictError, DriverStateError, EventCursorConflictError, InvalidTaskTransitionError,
    StaleTaskError, TaskConflictError)
from session_rules.hosted_tasks import followup_receipt
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError


def lock_target(profile, task, transport):
    route = getattr(transport, "route", None)
    if task["payload"].get("parallel_members") and route is not None:
        # Two installations may both have a profile named "interactive".
        return "peer-" + hashlib.sha256(f"{route.target_install_id}\0{profile}".encode()).hexdigest()[:32]
    return profile


def _same_batch(first, task):
    return (source(first) == source(task)
            and first["payload"]["parallel_members"] == task["payload"].get("parallel_members"))


def execute(runtime, binding, lease, queued, unresolved):
    """Launch the first complete cohort under the room lease. A retry on another thread keeps its place."""
    first = queued[0]
    if any(not _same_batch(first, task) for task in unresolved):
        return
    pending = [task for task in queued if _same_batch(first, task)]
    with ThreadPoolExecutor(max_workers=len(pending), thread_name_prefix="room-broadcast") as workers:
        futures = []
        for task in pending:
            if runtime._stop.is_set():
                break
            retry = runtime._unavailable_route_retries.get((binding.room_id, task["payload"]["target_member_id"]))
            if retry and runtime.clock() < retry["next_attempt_at"]:
                continue
            lease = runtime._renew_lease_if_needed(lease)
            try:
                if runtime._held_for_offline_member(binding, task, lease):
                    continue
                attempt = driver.start_task(runtime.store, task["identity"], lease, placement=runtime.placement,
                                            expected_cancel_generation=task["cancel_generation"], clock=runtime.clock)
            except (InvalidTaskTransitionError, StaleTaskError):
                continue  # Stop, Retry or another reconciler may have won this exact seat.
            futures.append(workers.submit(copy_context().run, runtime._execute_attempt, binding, task, attempt))
        for future in futures:
            future.result()


def admit_assignment(service, plans, *, cursor):
    def admitted(plan):
        return driver.get_task_for_turn(service.store, plan.identity, placement=service.placement) or driver.task_by_id(
            service.store, placement=service.placement, room_id=plan.identity.room_id, task_id=plan.identity.task_id)

    first = admitted(plans[0])
    if first is not None:
        # A renamed room can change the planned prompt and task ID. The durable turn coordinate
        # still owns that seat; a replay must never mix old seats with fresh admissions.
        existing = [first, *(admitted(plan) for plan in plans[1:])]
        binding_fields = ("target_member_id", "target_profile", "source_event_seq", "host_assignment", "parallel_members")
        for plan, task in zip(plans, existing, strict=True):
            if task is None:
                raise TaskConflictError("host assignment cannot replay with missing seats")
            if any(task["payload"].get(key) != plan.payload.get(key) for key in binding_fields):
                raise TaskConflictError("thread_id and turn_id are already bound to a task")
        return
    try:
        service.store.hosted_room_driver.admit_assignment(
            [(plan.identity, plan.payload) for plan in plans], placement=service.placement,
            expected_latest_seq=cursor, now=service.runtime.clock())
    except StaleTaskError:
        pass  # The room changed since the assignment was planned.


def cancel_superseded_work(service, binding, live, snapshot):
    """New chat supersedes pending host work. Stop also fences already owed reports."""
    superseded = {}
    for task in live:
        payload = task["payload"]
        followup = payload.get("room_followup")
        if task["status"] != "queued" or not (payload.get("host_assignment") or followup):
            continue
        identity = task["identity"]
        seq = payload["source_event_seq"]
        stopped = snapshot.stopped_through_seq > seq
        key = identity.thread_id, seq
        if not stopped and not followup and key not in superseded:
            events = service.policy_checkpoint.events_for_task(
                room_id=binding.room_id, source_event_seq=seq, input_context=payload["input_context"],
                task_id=identity.task_id)
            superseded[key] = _newer_chat(events, identity.thread_id, seq)
        if stopped or (not followup and superseded[key]):
            service.runtime.cancel(identity, cancel_id="superseded:" + identity.task_id, acknowledge=False)


def _newer_chat(events, thread_id, seq):
    return any(e["kind"] == "message.user" and e["seq"] > seq and e["payload"].get("thread_id") == thread_id
               for e in events)


def _ordinary_mode(task, snapshot):
    payload = task["payload"]
    if (task["status"] != "deferred" and payload.get("room_followup")
            and snapshot.stopped_through_seq > payload["source_event_seq"]):
        return "cancel"
    return "normal"


def source(task):
    marker = task["payload"].get("host_assignment") or {}
    return task["identity"].thread_id, task["payload"]["source_event_seq"], marker.get("seq") if marker.get("phase") == "member" else 0


def chain_roots(tasks):
    """Index by exact source, identity and execution generation, including recursive reports."""
    originals, reports = {}, {}
    for task in tasks:
        payload = task["payload"]
        if payload.get("parallel_members") and not payload.get("room_followup"):
            originals[(source(task), payload["target_member_id"])] = task
        if ref := payload.get("room_followup"):
            reports[(source(task), payload["target_member_id"], ref["task_id"], ref["execution_generation"])] = task
    chains = {}
    for key, first in originals.items():
        chain, seen, current = [], set(), first
        while current and current["identity"].task_id not in seen:
            chain.append(current)
            seen.add(current["identity"].task_id)
            current = reports.get((*key, current["identity"].task_id, current["execution_generation"]))
        chains[key] = chain
    return chains


def _cohort_publishable(root, src, chains, pending_ids, owed, waiting_sources):
    staged, deferred, complete = [], [], True
    for member in root["payload"]["parallel_members"]:
        chain = chains.get((src, member), ())
        if not chain:
            complete = False
            continue
        leaf = chain[-1]
        if leaf["status"] not in ("settled", "failed", "cancelled"):
            complete = False
            if leaf["status"] == "deferred" and leaf["identity"].task_id in pending_ids:
                deferred.append((leaf, "normal"))
            continue
        delegated = leaf["status"] == "settled" and (leaf.get("result") or {}).get("room_followup")
        if delegated and leaf["identity"].task_id in owed:
            if waiting_sources is not None:
                waiting_sources.add(src[1])
            complete = False
            continue
        staged.extend((t, "silent") for t in chain[:-1] if t["identity"].task_id in pending_ids)
        if leaf["identity"].task_id in pending_ids:
            staged.append((leaf, "lost" if delegated else "normal"))
    return deferred + (staged if complete else [])


def publishable(service, room, pending, snapshot, *, waiting_sources=None):
    """Return (task, mode) only for unpublished work. Deferred attempts immediately expose their controls."""
    if not any(t["payload"].get("parallel_members") or t["payload"].get("room_followup") for t in pending):
        return [(t, "normal") for t in pending]
    if snapshot is None:
        snapshot = service._policy_snapshot(room)
    room_id = room["room_id"]
    chains = chain_roots(driver.list_tasks(service.store, placement=service.placement, room_id=room_id))
    cohorts = {k[0] for k in chains}
    ready = [(t, _ordinary_mode(t, snapshot)) for t in pending if source(t) not in cohorts]
    if not cohorts:
        return ready
    pending_ids = {t["identity"].task_id for t in pending}
    owed = {o["task"]["identity"].task_id for o in service.store.hosted_room_driver.pending_followups(
        placement=service.placement, room_id=room_id)}
    for src in sorted(cohorts, key=lambda k: (k[1], k[2])):
        active = [t for t in pending if source(t) == src]
        if not active:
            continue
        root = next(chain[0] for (key, _), chain in chains.items() if key == src)
        events = service.policy_checkpoint.events_for_task(
            room_id=room_id, source_event_seq=src[1],
            input_context=root["payload"].get("input_context"), task_id=root["identity"].task_id)
        stopped = snapshot.stopped_through_seq > src[1]
        if stopped or _newer_chat(events, src[0], src[1]):
            # A newer request supersedes the old host's dispatch and aggregate, while a completed
            # child's already owed report can still answer the user on that thread.
            for task in active:
                retain_report = not stopped and task["payload"].get("room_followup")
                ready.append((task, "normal" if task["status"] == "deferred" or retain_report else "cancel"))
            continue
        ready.extend(_cohort_publishable(root, src, chains, pending_ids, owed, waiting_sources))
    return ready


def _observe_ready(service, binding, task, ref):
    # The exact run is already admitted on the member. Polling never recovers admission or changes routing.
    try:
        transport = service._resolve_member_transport(binding, task, observe_only=True)
        obs = transport.room_observe(
            task_id=ref["task_id"], execution_generation=ref["execution_generation"],
            thread_id=ref["thread_id"], turn_id=ref["turn_id"])
    except AuthorityRefusal as exc:
        return False if exc.reason in {"permission_denied", "not_found", "stale_epoch", "stale_generation"} else None
    except PeerRunsHTTPError as exc:
        return False if exc.needs_reauthorization or exc.error_code in {"permission_denied", "run_not_found"} else None
    except (ConnectionError, TimeoutError, RuntimeError):
        return None
    if not isinstance(obs, Mapping):
        return False
    cohort = followup_receipt(obs.get("room_followup"))
    if cohort is None or cohort["delegation_ids"] != ref["delegation_ids"]:
        return False
    return True if cohort["ready"] else None


def _waiting_cohort(task, source_event, current):
    assignment = task["payload"].get("host_assignment") or {}
    return assignment.get("phase") == "member" and source_event["seq"] == current["seq"]


def _stopped(room, events, task, followup_epoch):
    member_id = task["payload"].get("target_member_id")
    if not member_id or (followup_epoch, task["run_gateway_id"]) != (room["authority_epoch"], room["authority_gateway_id"]):
        return True
    source_seq = int(task["payload"]["source_event_seq"])
    return any(
        int(e["seq"]) > source_seq and (
            e["kind"] == "room.stop_requested"
            or (e["kind"] == "room.members_changed"
                and member_id not in {m["member_id"] for m in e["payload"]["members"]}))
        for e in events)


def _chain_depth(tasks_by_id, task):
    """Count every ancestor, including turns that passed without a public message."""
    depth, current, seen = 1, task, {task["identity"].task_id}
    while ref := current["payload"].get("room_followup"):
        parent = tasks_by_id.get(ref["task_id"])
        if not parent or parent["execution_generation"] != ref["execution_generation"] or parent["identity"].task_id in seen:
            break
        seen.add(parent["identity"].task_id)
        depth += 1
        current = parent
    return depth


def _discussion_policy(events, source_event, thread_id):
    # Keep the run reference on its original event. A nudge may own the thread's
    # current foreground work and Continue budget while the child is pending.
    source_seq = int(source_event["seq"])
    current = next(
        (e for e in reversed(events)
         if int(e["seq"]) > source_seq and e["kind"] == "message.user"
         and e["payload"].get("thread_id") == thread_id),
        source_event)
    current_seq, current_id = int(current["seq"]), current["event_id"]
    scoped = [e for e in events if int(e["seq"]) > current_seq and e["payload"].get("discussion_event_id") == current_id]
    messages = sum(e["kind"] == "message.member" for e in scoped)
    continues = sum(e["kind"] == "room.continued" for e in scoped)
    latest = next((e for e in reversed(scoped) if e["kind"] in {"room.activity", "room.continued"}), None)
    return current, messages, continues, latest["payload"].get("status") if latest else None


def _budget_reached(limits, chain_depth, messages, continues):
    grants = 1 + continues
    if chain_depth >= limits.max_rounds * grants:
        return "max_rounds"
    if messages >= limits.max_messages * grants:
        return "max_messages"
    return None


def _events_window(service, room_id, since_seq, cursor):
    events, pos = [], since_seq
    while pos < cursor:
        page = hosted_rooms.read_events(
            service.store, placement=service.placement, room_id=room_id,
            since_seq=pos, limit=hosted_rooms.MAX_LOG_LIMIT)
        rows = page.get("events")
        if isinstance(rows, list):
            events.extend(row for row in rows if isinstance(row, dict) and int(row["seq"]) <= cursor)
        next_pos = int(page.get("cursor") or pos)
        if not page.get("has_more") or next_pos >= cursor:
            return events
        if next_pos <= pos:
            raise RuntimeError("hosted room replay cursor did not advance")
        pos = next_pos
    return events


def _room_snapshot(service, repo, room, obligations):
    cursor = int(room["latest_seq"])
    since_seq = max(0, min(int(o["task"]["payload"]["source_event_seq"]) for o in obligations) - 1)
    events = _events_window(service, room["room_id"], since_seq, cursor)
    events_by_seq = {int(e["seq"]): e for e in events}
    tasks_by_id = {t["identity"].task_id: t for t in repo.list_tasks(placement=service.placement, room_id=room["room_id"])}
    return cursor, events, events_by_seq, tasks_by_id


def prepare_followups(service, binding) -> bool:
    """Return whether the room needs another pass without waiting for a new room event."""
    repo = service.store.hosted_room_driver
    obligations = repo.pending_followups(placement=service.placement, room_id=binding.room_id)
    if not obligations:
        return False
    room = service._room(binding.room_id)
    if (room["authority_gateway_id"], room["authority_epoch"]) != (binding.gateway_id, binding.authority_epoch):
        return False
    cursor, events, events_by_seq, tasks_by_id = _room_snapshot(service, repo, room, obligations)
    waiting = False
    for obligation in obligations:
        task = obligation["task"]

        def dismiss():
            repo.dismiss_followup(task["identity"], placement=service.placement, execution_generation=task["execution_generation"])

        source_event = events_by_seq.get(int(task["payload"]["source_event_seq"]))
        if source_event is None or source_event["kind"] != "message.user":
            raise DriverStateError("follow-up lost its originating room message")
        if _stopped(room, events, task, obligation["authority_epoch"]):
            dismiss()
            continue
        current, messages, continues, status = _discussion_policy(events, source_event, task["identity"].thread_id)
        # A cohort cannot settle until its members report. A newer discussion owns the foreground
        # slot and must settle normally before an earlier thread's background reply is scheduled.
        if status != "settled" and not (status is None and _waiting_cohort(task, source_event, current)):
            continue
        plan = followup_plan(room, source_event, task, local_profiles=service.room_profiles(room))
        if plan is None:
            dismiss()
            continue
        reached = _budget_reached(service.discussion_limits, _chain_depth(tasks_by_id, task), messages, continues)
        if reached:
            try:
                service._append_room_status(room, discussion.DiscussionDecision(
                    "bounded", reached, current["event_id"], current["seq"], plan.identity.thread_id,
                    continues=continues), expected_latest_seq=cursor)
            except (EventCursorConflictError, AuthorityConflictError):
                return True  # Stop or Send changed which discussion may use the room.
            continue
        if not task["result"]["room_followup"]["ready"]:
            ready = _observe_ready(service, binding, task, plan.payload["room_followup"])
            if ready is False:
                dismiss()
                continue
            if ready is None:
                waiting = True
                continue
        # Peer I/O runs outside the policy lock. The write fences the read's cursor and authority.
        try:
            repo.admit_task(plan.identity, placement=service.placement, payload=plan.payload, now=service.runtime.clock(),
                            expected_latest_seq=cursor)
        except (StaleTaskError, AuthorityConflictError):
            pass  # A racing poll, Stop or Send won. The next cycle reads its committed state.
        return True
    return waiting
