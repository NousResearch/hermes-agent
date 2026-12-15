"""Independent room assignments publish one final answer per seat, in the caller's roster order.

Only the driver records decide when an assignment is done. A member can finish its turn while
its children still run; the reporting turn then owns that seat until its own children are done.
"""

from gateway import hosted_room_driver as driver
from persistence.gateway.hosted_rooms import StaleTaskError, TaskConflictError


def admit_assignment(service, plans, *, cursor):
    first = driver.get_task_for_turn(service.store, plans[0].identity, placement=service.placement)
    if first is not None:
        # A renamed room can change the planned prompt and task ID. The durable turn coordinate
        # still owns that seat; a replay must never mix old seats with fresh admissions.
        existing = [first, *(driver.get_task_for_turn(service.store, plan.identity, placement=service.placement)
                            for plan in plans[1:])]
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
            reports[
                (
                    source(task),
                    payload["target_member_id"],
                    ref["task_id"],
                    ref["execution_generation"],
                )
            ] = task
    chains = {}
    for key, first in originals.items():
        chain, seen = [], set()
        current = first
        while current and current["identity"].task_id not in seen:
            chain.append(current)
            seen.add(current["identity"].task_id)
            current = reports.get(
                (*key, current["identity"].task_id, current["execution_generation"])
            )
        chains[key] = chain
    return chains


def _published(service, task):
    return service.policy_checkpoint.publication_exists(
        room_id=task["identity"].room_id,
        task_id=task["identity"].task_id,
        status=task["status"],
        execution_generation=task["execution_generation"],
    )


def publishable(service, room, terminals, snapshot, *, waiting_sources=None):
    """Return (task, mode) only for unpublished work. Deferred attempts immediately expose their controls."""
    pending = [t for t in terminals if not _published(service, t)]
    if not any(
        t["payload"].get("parallel_members") or t["payload"].get("room_followup")
        for t in pending
    ):
        return [(t, "normal") for t in pending]
    room_id = room["room_id"]
    all_tasks = driver.list_tasks(
        service.store, placement=service.placement, room_id=room_id
    )
    chains = chain_roots(all_tasks)
    cohorts = {k[0] for k in chains}
    ready = [(t, _ordinary_mode(t, snapshot)) for t in pending if source(t) not in cohorts]
    if not cohorts:
        return ready
    pending_ids = {t["identity"].task_id for t in pending}
    owed = {
        o["task"]["identity"].task_id
        for o in service.store.hosted_room_driver.pending_followups(
            placement=service.placement, room_id=room_id
        )
    }
    for src in sorted(cohorts, key=lambda k: (k[1],k[2])):
        active = [t for t in pending if source(t) == src]
        if not active:
            continue
        root = next(chain[0] for (key, _), chain in chains.items() if key == src)
        events = service.policy_checkpoint.events_for_task(
            room_id=room_id,
            source_event_seq=src[1],
            input_context=root["payload"].get("input_context"),
            task_id=root["identity"].task_id,
        )
        stopped = snapshot.stopped_through_seq > src[1]
        if stopped or _newer_chat(events, src[0], src[1]):
            # A newer request supersedes the old host's dispatch and aggregate, while a completed
            # child's already owed report can still answer the user on that thread.
            for task in active:
                retain_report = not stopped and task["payload"].get("room_followup")
                mode = "normal" if task["status"] == "deferred" or retain_report else "cancel"
                ready.append((task, mode))
            continue
        staged, complete = [], True
        for member in root["payload"]["parallel_members"]:
            chain = chains.get((src, member), ())
            if not chain:
                complete = False
                continue
            leaf = chain[-1]
            if leaf["status"] not in ("settled", "failed", "cancelled"):
                complete = False
                if (
                    leaf["status"] == "deferred"
                    and leaf["identity"].task_id in pending_ids
                ):
                    ready.append((leaf, "normal"))
                continue
            delegated = leaf["status"] == "settled" and (leaf.get("result") or {}).get(
                "room_followup"
            )
            if delegated and leaf["identity"].task_id in owed:
                if waiting_sources is not None:
                    waiting_sources.add(src[1])
                complete = False
                continue
            staged.extend(
                (t, "silent")
                for t in chain[:-1]
                if t["identity"].task_id in pending_ids
            )
            if leaf["identity"].task_id in pending_ids:
                staged.append((leaf, "lost" if delegated else "normal"))
        if complete:
            ready.extend(staged)
    return ready
