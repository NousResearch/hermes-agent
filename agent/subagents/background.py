#!/usr/bin/env python3
"""Async (background) delegation registry behind ``delegate_task(background=true)``.

The parent dispatches a subagent on a module-level daemon executor and returns a handle
immediately. On completion a ``type="async_delegation"`` event (self-contained task-source
block) is pushed onto the SHARED ``process_registry.completion_queue`` the CLI/gateway drain
while idle, so results surface as a NEW turn (never mid-turn) and inherit its de-dup and
crash-recovery wiring. Only the async lifecycle lives here; the child run is an injected ``runner``."""

from __future__ import annotations

import collections
import contextvars
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from collections.abc import Collection
from typing import Any, Callable, Dict, List, Optional

from approval import notify_lease
from hermes_cli import backend_retirement
from hermes_constants import get_hermes_home, hermes_home_key
from persistence import AuthorityRefusal
from persistence.authority.coordination import (
    DELEGATION_CLAIM_STALE_SECONDS, DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_ORPHAN_STALE_SECONDS,
    DELEGATION_REPLAY_MAX_AGE_SECONDS, DELEGATION_TASK_FIELDS, OwnerStamp,
)
from agent.daemon_pool import DaemonThreadPoolExecutor
from storage_user_copy import error_type_name
from tools.context import propagate_context_to_thread
from agent.subagents.auto_resume import waiting_on_resume
from agent.subagents.live_log import show_transcript_paths
from agent.subagents.worker_ledger import worker_ledger, require_ledger_owner
from agent.subagents.progress import SUBAGENT_FAILURE_STATUSES
from agent.subagents.receipts import mark_shared_workspace
from agent.subagents.redaction import redact_child_result, redact_completion_event

logger = logging.getLogger(__name__)

# ── Module-level state ──────────────────────────────────────────────────────
# Persistent daemon executor (never a `with ThreadPoolExecutor()` block, which
# would join on exit and defeat async); daemon workers can't hang a hard exit.
_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()
_executor_max_workers: int = 0
# Units of one call (one ``slot_key``) past its child concurrency wait in that call's lane without a worker thread
# and are submitted in dispatch order as earlier units release theirs, so a many-group call holds at most
# ``max_concurrent_children`` threads. ``_submitted`` counts futures not yet done (stuck ones included): the pool
# grows only to that demand, never to a call's unit count.
_lanes_lock = threading.Lock()
_lanes: dict[str, dict[str, Any]] = {}  # slot_key -> {"limit", "running": set of ids, "waiting": deque of (id, start)}
_lane_of: dict[str, str] = {}  # delegation_id -> slot_key, while it occupies or waits in a lane
_submitted = 0

_records_lock = threading.Lock()
# delegation_id -> record dict; kept for the run plus a short completed tail.
_records: dict[str, dict[str, Any]] = {}
# A closed session's token -> the (field, value) selectors a new dispatch is refused for (``refuse_for_session``),
# and each selector -> the tokens refusing it, so a dispatch checks its own selectors, not every fence.
_refused: dict[Any, frozenset] = {}
_refused_by: dict[tuple, set] = {}
_FENCED_FIELDS = ("session_key", "parent_session_id")

ADMISSION_FAILED = "admission_failed"
ADMISSION_ERROR = ("Failed to schedule async delegation: could not confirm durable registration. "
                   "Background work was not started.")
ADMISSION_CONFLICT_ERROR = ("Failed to schedule async delegation: its delegation ID is already recorded. "
                            "Background work was not started.")
# The backend is retiring: no background work is admitted, so the caller may still run it inline.
RETIRING = "retiring"
_DEFAULT_MAX_ASYNC_CHILDREN = 3
# The ledger refused the dispatch (``delegation_capacity``): too many child reports are still owed.
REPORTS_FULL = "reports_full"
_REPORTS_FULL_ERROR = ("Async delegation refused: this profile has reached its limit for outstanding background "
                       "reports, including work still running in other chats. Delivering those reports frees slots; "
                       "or run this task synchronously (background=false).")
# Completed records retained (in memory and in the ledger) for status queries.
_MAX_RETAINED_COMPLETED = 50
# Cap retried deliveries so an unroutable row converges to terminal 'dropped'.
_MAX_DELIVERY_ATTEMPTS = DELEGATION_MAX_DELIVERY_ATTEMPTS
# Pending completions older than this are dropped on restart replay instead of
# re-run as a full-context turn; 48h keeps weekend results deliverable.
_MAX_COMPLETION_REPLAY_AGE_S = DELEGATION_REPLAY_MAX_AGE_SECONDS
# A delivery claim older than this is abandoned and may be re-claimed.
_CLAIM_LEASE_S = DELEGATION_CLAIM_STALE_SECONDS
_DB_LOCK = threading.Lock()

# ── Orphaned-completion sweep ────────────────────────────────────────────────
# Startup replay runs once per process, so a completion whose owner died while THIS process was
# already running (a desktop reload) would wait for the next restart (#97202). Delivery loops (gateway
# watcher, TUI poller) sweep each home they serve at most once per interval.
ORPHAN_SWEEP_INTERVAL_S = 30.0
# Idle time before a dead owner's pending row is re-offered; keeps the sweep off a row just touched.
_ORPHAN_STALE_S = DELEGATION_ORPHAN_STALE_SECONDS
_orphan_lock = threading.Lock()
# (home key, delegation_id) put on this process's queue by replay or sweep and not re-offered while
# that copy is alive. A consumer that discards its copy with the row still pending hands it back
# (``return_completion_offer``); the delivery claim stays the only thing that settles the row.
_offered: set = set()
# Delegation ids this process first offered from its startup replay. Their copies carry
# ``startup_replay`` on the sweep's later re-offers too, so a refused one stays gated.
_startup_replayed: set = set()
_last_orphan_sweep: dict[str, float] = {}
# (home key, delegation_id) -> when the sweep last re-offered a lost copy. A consumer that keeps
# handing the copy back would otherwise be re-offered every tick: re-offering touches no ledger
# column, so each re-offer gets its own ``_CLAIM_LEASE_S`` here, and only the first one warns.
_reoffered_at: dict[tuple[str, str], float] = {}
# delegation_id -> number of copies a consumer holds off-queue (``mark_copy_held``). The sweep counts
# them as live alongside the queued ones, so it never adds a duplicate beside a held copy.
_held_copies: collections.Counter = collections.Counter()
_held_lock = threading.Lock()  # taken after a queue's mutex, never before

# ── Stale-delegation detection (progress-based, on by default) ──────────────
# A runner wedged before returning never reaches its finalizer, so it would show
# "dispatched" forever. No wall-clock timeout (heavy work must never be killed for
# taking long): one monitor thread samples per-dispatch PROGRESS via an injected
# ``progress_fn``; a frozen child is interrupted, given a grace window to unwind via
# the normal finalize path, and only force-finalized (terminal ``stalled`` event) if
# it never returns. Thresholds mirror child_run's sync heartbeat monitor.
_STALE_CHECK_INTERVAL = 30.0
_STALE_IDLE_SECONDS = 450.0
_STALE_IN_TOOL_SECONDS = 1200.0
_STALL_GRACE_SECONDS = 120.0

_monitor_lock = threading.Lock()
_monitor_thread: Optional[threading.Thread] = None
_monitor_stop = threading.Event()

_LIVE_STATES = {"running", "stalling", "finalizing"}
_ACTIVE_STATES = ("running", "stalling")
# Routing origin persisted at dispatch so a restart-recovered completion can
# reconstruct a full SessionSource (scope_id drives relay tenant egress).
_ROUTING_KEYS = ("scope_id", "user_id", "user_name")
# Structured stall metadata — additive, present only on stall finalizations.
_STALL_META_KEYS = ("stalled_after_quiet_seconds", "stall_threshold_seconds", "stall_phase", "stall_grace_seconds")
# Private stall bookkeeping on the record -> public field in list_async_delegations().
_STALL_FIELD_MAP = (("_stall_quiet_seconds", "stalled_after_quiet_seconds"),
                    ("_stall_threshold_seconds", "stall_threshold_seconds"), ("_stall_in_tool", "stall_in_tool"))


# ── Durable ledger (the profile store's async_delegations) ──────────────────
def _scope(home: Optional[Path] = None):
    from persistence_assembly import profile_scope
    return profile_scope(home=home) if home is not None else profile_scope()


def _ledger_exists(home: Optional[Path] = None):
    """Whether the ledger's store exists yet; a read or a sweep never creates it."""
    from persistence_assembly import store_exists
    return store_exists(_scope() if home is None else _scope(home))


def _ledger(home: Optional[Path] = None):
    """A handle on the ledger's store through the profile's registered writer; the caller closes it."""
    from agent.runtime_session_store import WorkerPersistenceError, is_worker_process
    if is_worker_process():
        raise WorkerPersistenceError('worker_delegation_ledger_unavailable')
    from persistence_assembly import open_persistence
    return open_persistence(_scope() if home is None else _scope(home))


def _ledger_reader():
    """A read-only handle on the ledger's store, which opens no store writer; the caller closes it."""
    from persistence_assembly import open_persistence_reader
    return open_persistence_reader(_scope().profile_dir)


def _capture_routing_origin() -> dict[str, Any]:
    """Snapshot scope_id/user_id/user_name on the PARENT thread (the daemon worker
    has no contextvars) so a restart-replayed completion can rebuild a SessionSource.
    Best-effort: empty values are omitted."""
    try:
        from gateway.session_context import get_session_env
        return {k: v for k in _ROUTING_KEYS if (v := get_session_env(f"HERMES_SESSION_{k.upper()}", ""))}
    except Exception:
        return {}


def _dispatch_task(record: dict[str, Any]) -> dict[str, Any]:
    fields = (*DELEGATION_TASK_FIELDS, "task_transcripts", "hide_transcript_paths", *_ROUTING_KEYS)
    task = {key: record[key] for key in fields if key in record}
    task["registration_id"] = record["_registration_id"] = uuid.uuid4().hex
    try:
        task["owner_cwd"] = os.getcwd()
    except OSError:
        pass
    return task


def _persist_dispatch(record: dict[str, Any], *siblings: dict[str, Any]) -> None:
    if remote := worker_ledger():
        return remote.dispatch(record, siblings)
    try:
        from gateway.status import get_process_start_time
        owner_started_at = get_process_start_time(os.getpid())
    except Exception:
        owner_started_at = None
    task_payload = _dispatch_task(record)
    others = [(item["delegation_id"], _dispatch_task(item)) for item in siblings]
    with _DB_LOCK, _ledger() as store:
        store.coordination.record_delegation_dispatch(
            delegation_id=record["delegation_id"], origin_session=record.get("session_key", ""),
            origin_ui_session_id=record.get("origin_ui_session_id", ""),
            parent_session_id=record.get("parent_session_id"), dispatched_at=record["dispatched_at"],
            owner=OwnerStamp(pid=os.getpid(), started_at=owner_started_at), task=task_payload, siblings=others,
            origin_session_id=record.get("origin_session_id", ""))
    try:
        _prune_durable_records()
    except Exception:  # health: allow BLE001 -- cleanup cannot invalidate a committed dispatch
        logger.warning("Failed to prune delegation history after admitting %s", record["delegation_id"], exc_info=True)


def _prune_durable_records() -> None:
    """Bound settled history, preferring delivered records for deletion; pending promises are never pruned."""
    require_ledger_owner()
    with _DB_LOCK, _ledger() as store:
        store.coordination.prune_delegation_ledger()


def _persist_completion(event: dict[str, Any], result: dict[str, Any], *, delivery: str = "pending") -> Optional[str]:
    """*delivery* ``delivered``: a unit whose every child waits on a promised automatic resume is recorded but never
    offered (restart recovery must not resurrect it)."""
    event, result = redact_completion_event(event), redact_child_result(result)
    if remote := worker_ledger():
        return remote.complete(event, result, delivery)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.record_delegation_completion(
            delegation_id=event["delegation_id"], state=event.get("status", "completed"),
            completed_at=event.get("completed_at", time.time()), event=event, result=result, delivery=delivery)


def record_unit_child(delegation_id: str, entry: dict[str, Any]) -> Optional[str]:
    """Durably record ONE finished child of a still-running multi-child unit on the unit's own row, so a crash before
    the unit joins loses only the children that had not finished. Stored in ``result_json`` (overwritten by the real
    result at finalize); ``recover_abandoned_delegations`` replays it. Best-effort: a failed write costs recovery
    fidelity, never the live result."""
    entry = redact_child_result(entry)
    if isinstance(entry.get("task_index"), int):  # a stall or runner crash keeps it (``_keep_finished_children``)
        with _records_lock:
            if (record := _records.get(delegation_id)) is not None and record.get("status") in _ACTIVE_STATES:
                record.setdefault("_finished_children", {})[entry["task_index"]] = entry
    if remote := worker_ledger():
        return remote.child(delegation_id, entry)
    try:
        with _DB_LOCK, _ledger() as store:
            return store.coordination.record_unit_child(delegation_id=delegation_id, entry=entry)
    except Exception:
        logger.warning("Async delegation %s: could not record finished child %s", delegation_id, entry.get("task_index"), exc_info=True)


def _recovered_results(task: dict[str, Any], stored: Any, error: str) -> Optional[list[dict[str, Any]]]:
    """Per-task results for an abandoned unit: recorded children as they finished, the rest ``unknown``."""
    partial = stored if isinstance(stored, dict) else {}
    children = partial.get("results") if partial.get("partial") else None
    if not task.get("is_batch") or not (children or task.get("task_keys")):
        return None
    recorded = {r["task_index"]: r for r in children or () if isinstance(r.get("task_index"), int)}
    indexes = task.get("task_indexes") or list(range(len(task.get("goals") or [])))
    results = [recorded.get(i) or _unfinished_entry(task, i, "unknown", error) for i in indexes]
    mark_shared_workspace(results)
    return results


def _unfinished_entry(task: dict[str, Any], i: int, status: str, error: Any) -> dict[str, Any]:
    """The stand-in result of task *i* that never reported, still carrying the caller's manifest key."""
    key = (task.get("task_keys") or {}).get(str(i))
    return {"task_index": i, **({"key": key} if key else {}), "status": status, "summary": None, "error": error}


def _owner_liveness() -> Optional[Callable[[Any, Any], bool]]:
    """``alive(owner_pid, owner_started_at)`` over the shared drift-tolerant start-time comparator,
    or None when the liveness probes cannot be imported."""
    try:
        from gateway.status import _pid_exists, get_process_start_time, start_time_fingerprints_match
    except Exception:
        return None

    def alive(pid, started) -> bool:
        return bool(pid) and _pid_exists(int(pid)) and (
            started is None or start_time_fingerprints_match(started, get_process_start_time(int(pid)) or 0))
    return alive


def recover_abandoned_delegations() -> int:
    """Classify records whose owning process disappeared as outcome unknown; children a multi-child unit had already
    recorded (``record_unit_child``) are replayed with their real results."""
    require_ledger_owner()
    alive = _owner_liveness()
    if alive is None:
        return 0
    if not _ledger_exists():
        return 0  # nothing to recover; a recovery must not create the ledger
    from agent.subagents.resumable import _limits, recovered_records, recovery_plan, subagent_recoveries
    # Everything is read and built before the one recovery write (the plan's git probes first, holding no lock); a
    # ledger with nothing abandoned is never opened for writing. The write lands each record and row only while it
    # is still the one read here.
    with _ledger_reader() as reader:
        recovered = recovered_records(recovery_plan(reader.coordination.list_inflight_subagents(), alive))
        recoveries, promised = _recoveries(reader.coordination, alive, recovered)
    if not (recoveries or recovered):
        return 0
    with _DB_LOCK, _ledger() as store:
        return store.coordination.recover_abandoned_delegations(
            recoveries=recoveries, subagent_recoveries=subagent_recoveries(recovered, promised), limits=_limits())


def _recoveries(ledger, alive: Callable[[Any, Any], bool], recovered: dict[str, Any]) -> tuple[list[Any], set[str]]:
    """``(recoveries, promised ids)``: the ``unknown`` outcome of every ``running`` unit whose owner
    is gone, and the subagents among *recovered* the scheduler will report on (``boot_notice``)."""
    from persistence import DelegationId
    from persistence.authority.coordination import DelegationRecovery
    from agent.subagents.resumable import continuable_of
    now = time.time()
    recoveries, promised_ids = [], set()
    # Expiry ends manual continuation, not the scheduler's obligation to report once.
    owed: dict[str, dict[str, Any]] = {}
    for child in ledger.list_auto_resume_candidates(owed_only=True):
        unit = child.document.get("unit_id")
        if isinstance(unit, str):
            owed.setdefault(unit, {})[child.subagent_id] = child.document
    for row in ledger.list_inflight_delegations():
        if alive(row.owner_pid, row.owner_started_at):
            continue
        delegation_id, last_state = row.delegation_id, row.state
        task = row.task if isinstance(row.task, dict) else {}
        error = "Delegation owner exited before recording a terminal result; outcome unknown."
        recovered_results = _recovered_results(task, row.result, error)
        if recovered_results:
            done = sum(1 for r in recovered_results if r.get("status") != "unknown")
            error = (f"Delegation owner exited before the unit finished; {done}/{len(recovered_results)} child "
                     "results were recorded and are included below, the rest are unknown.")
        cancelled_error = error + " Parent session stopped."
        diagnostics = {"last_known_status": last_state, "task_transcripts": task.get("task_transcripts") or {}}
        if task.get("hide_transcript_paths"):
            diagnostics["hide_transcript_paths"] = True
        # Verbatim transcript tails + a git snapshot of the owner's cwd, so the parent can
        # continue or re-dispatch from the event alone instead of opening files (#116000).
        from agent.subagents.recovery_hints import git_state_hint, transcript_tails
        if tails := transcript_tails(diagnostics["task_transcripts"]):
            diagnostics["transcript_tails"] = tails
        if hint := git_state_hint(task.get("owner_cwd")):
            diagnostics["git_state_hint"] = hint
        silent = False
        promised = {}
        if records := continuable_of(ledger, delegation_id, recovered):
            continuable = list(records)
            diagnostics["resumable_subagent_ids"] = continuable
            from agent.subagents.auto_resume import boot_notice
            notice, promised = boot_notice(records, recovered)
            promised_ids.update(promised)
            error += notice or (
                " Its subagents can be continued on their own conversation and worktree: "
                "delegate_task(action='continue', subagent_id=..., message=...); check git state and the "
                "last tool before re-running side effects.")
        reports = {**owed.get(delegation_id, {}), **{sid: records[sid] for sid in promised}}
        if reports:
            # A child still running at owner exit has no partial to identify its slot.
            slots = {r["task_index"]: r for r in recovered_results or () if r.get("status") == "unknown"}
            for sid, record in reports.items():
                if entry := slots.get(record.get("task_index")):
                    entry.update(subagent_id=sid, waiting_to_resume=True)
                    if auto := promised.get(sid):
                        entry["auto_resume"] = auto
            n_tasks = len(task.get("task_indexes") or task.get("goals") or [0])
            finished = any(r.get("status") != "unknown" and not waiting_on_resume(r) for r in recovered_results or ())
            silent = len(reports) >= n_tasks and not finished  # the scheduler reports each child: no wake
            diagnostics.update({"waiting_to_resume": list(reports)} if silent else {})
        event = {
            "type": "async_delegation", "delegation_id": delegation_id, "session_key": row.origin_session,
            "origin_ui_session_id": row.origin_ui_session_id, "origin_session_id": row.origin_session_id or "",
            "parent_session_id": row.parent_session_id, "goal": task.get("goal", ""), "goals": task.get("goals"),
            "context": task.get("context"), "toolsets": task.get("toolsets"), "role": task.get("role"),
            "model": task.get("model"), "is_batch": bool(task.get("is_batch")),
            "status": "unknown", "summary": None, "error": error, **diagnostics,
            **({"results": recovered_results} if recovered_results else {}),
            "dispatched_at": row.dispatched_at, "completed_at": now,
            **{k: task[k] for k in _ROUTING_KEYS if task.get(k)}}
        result = {"status": "unknown", "summary": None, "error": event["error"], **diagnostics,
                  **({"results": recovered_results} if recovered_results else {})}
        # A concurrent session stop needs the original outcomes, not the notice's waiting labels.
        if recovered_results:
            visible = [r for r in recovered_results
                       if not waiting_on_resume(r) or not r.get("subagent_id") or r["subagent_id"] in promised]
            # Removing a dismissed or already reported child must not wake the parent just to announce waits.
            silent = silent or all(waiting_on_resume(r) for r in visible)
            event["results"] = [{**r, "status": "waiting_to_resume"} if waiting_on_resume(r) else r for r in visible]
        event, result = redact_completion_event(event), redact_child_result(result)
        recoveries.append(DelegationRecovery(
            delegation_id=DelegationId(delegation_id), expected_state=last_state, expected_updated_at=row.updated_at,
            completed_at=now, event=event, result=result, delivery="delivered" if silent else "pending",
            cancelled_error=cancelled_error))
    return recoveries, promised_ids


def restore_undelivered_completions(target_queue) -> int:
    """Enqueue durable pending completions as fresh turns after process start.

    Past the replay window, leave a live claim to its consumer and drop other pending events.

    Every restored event is stamped ``restored=True`` (in-memory only — the stamp is added after the durable
    payload is deserialized and is never persisted). Restored events originate from a *previous* process, so
    no consumer in THIS process implicitly owns them: drain paths that run without an ownership filter (the
    legacy single-session behavior) must leave them queued for a consumer that can positively prove
    ownership, otherwise a brand-new session adopts a dead session's delegation results seconds after boot
    (#64484).
    """
    from agent.runtime_session_store import is_worker_process
    if is_worker_process():
        # The ordinary owner restores delivery-only results; a compute import
        # must neither reap that owner's ledger nor steal its delivery queue.
        return 0
    if not _ledger_exists():
        return 0  # nothing to replay; a replay must not create (or migrate) the ledger (#123265)
    recover_abandoned_delegations()
    with _ledger_reader() as reader:
        if not reader.coordination.has_replayable_completions():
            return 0
    with _DB_LOCK, _ledger() as store:
        return _offer_pending(store.coordination.take_replayable_completions(), target_queue, startup=True)


def _offer_pending(completions, target_queue, *, startup: bool = False) -> int:
    """Put each pending completion's event on ``target_queue`` stamped ``restored``.

    Records the offer so the orphan sweep skips the row until the copy is handed back (``return_completion_offer``).
    """
    home, restored = hermes_home_key(get_hermes_home()), 0
    for completion in completions:
        delegation_id = completion.delegation_id
        with _orphan_lock:
            if (home, delegation_id) in _offered:
                # The owner's explicit startup replay and the first-consume replay
                # (process_registry.restore_completions) may both run: offer once.
                continue
        evt = completion.event
        if isinstance(evt, dict):
            evt = redact_completion_event(evt)
        with _orphan_lock:
            if startup:
                _startup_replayed.add(delegation_id)
            if isinstance(evt, dict):
                evt["restored"] = True
                if delegation_id in _startup_replayed:
                    evt["startup_replay"] = True
        target_queue.put(evt)
        with _orphan_lock:
            _offered.add((home, delegation_id))
        restored += 1
    return restored


def completion_copy_id(evt: Any) -> str:
    """The delegation id ``evt`` is the final-result copy of, or "" (other events, interim notices)."""
    if not isinstance(evt, dict) or evt.get("type") != "async_delegation" or is_interim_delegation_event(evt):
        return ""
    return str(evt.get("delegation_id") or "")


def mark_copy_held(delegation_id: str) -> None:
    """Record that a consumer holds a copy of ``delegation_id`` off every queue (a poller between dequeue and
    requeue, a parked copy). The orphan sweep treats a held copy like a queued one. A holder that moves a copy
    onto a queue marks before it dequeues, or under the queue's mutex, and unmarks only after any requeue, so
    the sweep never sees the copy as neither queued nor held. Pair every call with ``unmark_copy_held``."""
    if delegation_id:
        with _held_lock:
            _held_copies[delegation_id] += 1


def unmark_copy_held(delegation_id: str) -> None:
    """End one ``mark_copy_held`` hold on ``delegation_id``."""
    if delegation_id:
        with _held_lock:
            _held_copies[delegation_id] -= 1
            if _held_copies[delegation_id] <= 0:
                del _held_copies[delegation_id]


def _queued_completion_ids(*queues) -> Optional[set]:
    """Delegation ids with a final-result copy sitting in any of ``queues`` or held off-queue by a consumer
    (``mark_copy_held``), or None when a queue cannot be inspected. Each queue is read under its own mutex
    (the lock ``put``/``get`` and ``take_ready`` take) with the held ids read inside it, so a copy moving
    between a queue and a hold is always seen in one of them. Interim per-task notices share their batch's
    id but are not the result, so they never count as its copy."""
    ids: set = set()
    for q in {id(q): q for q in queues if q is not None}.values():
        mutex, items = getattr(q, "mutex", None), getattr(q, "queue", None)
        if mutex is None or items is None:
            return None
        with mutex:
            snapshot = list(items)
            with _held_lock:
                ids.update(_held_copies)
        ids.update(completion_copy_id(evt) for evt in snapshot)
    ids.discard("")
    return ids


def _copy_may_be_live(delegation_id: str, pid, updated_at: float, live_ids: set, home: str,
                      offered: set, now: float) -> bool:
    """For a row whose copy this process made (it owns the row or offered it): whether that copy may still be
    delivered, so the sweep must not add another. Live = queued or held (``live_ids``), or the row or this
    process's last re-offer was touched within a claim lease, the span after which a silent claim counts as
    abandoned. A row owned by ANOTHER live process is left to it: its queue is out of sight."""
    if not (delegation_id in offered or int(pid) == os.getpid()):
        return True
    if delegation_id in live_ids or updated_at >= now - _CLAIM_LEASE_S:
        return True
    with _orphan_lock:
        return _reoffered_at.get((home, delegation_id), float("-inf")) >= now - _CLAIM_LEASE_S


def _note_reoffers(home: str, lost: list, now: float) -> None:
    """Start each lost copy's re-offer lease and log it: WARNING the first time a row is re-offered, DEBUG
    after that (a consumer that keeps handing the copy back would otherwise warn once per lease)."""
    with _orphan_lock:
        first = [d for d in lost if (home, d) not in _reoffered_at]
        for key in [k for k, at in _reoffered_at.items() if now - at > _MAX_COMPLETION_REPLAY_AGE_S]:
            del _reoffered_at[key]  # its row is past the replay cap, so it was dropped
        _reoffered_at.update({(home, d): now for d in lost})
        _offered.difference_update({(home, d) for d in lost})
    log = logger.warning if first else logger.debug
    log("Re-offering %d pending async completion(s) whose in-memory copy was lost while this process ran: %s",
        len(lost), ", ".join(lost))


def sweep_orphaned_completions(target_queue, *, now: Optional[float] = None) -> int:
    """Re-offer this home's pending completions that no live in-memory copy will deliver (#97202, #140718).

    Startup replay (``restore_undelivered_completions``) covers owners that died before the process
    started; this covers the rest while it runs. Abandoned in-flight rows are first classified by
    ``recover_abandoned_delegations``. A terminal row qualifies when it is pending with an event, idle
    past ``_ORPHAN_STALE_S`` and not under a live delivery claim, and then:

    - its owner is dead and this process has not offered it yet; or
    - its owner is THIS process, or this process already offered it, the row has been idle for a whole
      ``_CLAIM_LEASE_S`` and no copy of it sits in ``target_queue`` or the producers'
      ``completion_queue``: the one in-memory copy was lost (a consumer discarded it, or it went onto
      a queue no delivery loop drains), and without this the row would stay pending with zero
      attempts until a restart (#144563).

    The sweep never adds a copy beside a live one: queued, held off-queue by a consumer
    (``mark_copy_held``), under a claim lease (filtered above), or touched within a lease (a claim, defer
    or release refreshes ``updated_at``). Each re-offer starts its own lease, so a consumer that keeps
    handing the copy back sees it at most once per lease, and only the first re-offer warns. A row owned
    by ANOTHER live process is left to that process, whose queue this one cannot see. The consumer's
    ``claim_completion_delivery`` stays the atomic cross-process gate, so a duplicate copy can never
    deliver twice. Rows past the delivery budget or the replay age converge to ``dropped``. Reads the
    current profile's ledger: callers bind the owning profile first."""
    alive = _owner_liveness()
    if alive is None or not _ledger_exists():
        return 0  # never create a ledger just to sweep it
    recover_abandoned_delegations()
    now = time.time() if now is None else now
    home = hermes_home_key(get_hermes_home())
    from terminal_backends.process_registry import process_registry
    live = _queued_completion_ids(target_queue, process_registry.completion_queue)
    with _orphan_lock:
        offered = frozenset(delegation_id for key, delegation_id in _offered if key == home)
    with _DB_LOCK, _ledger() as store:
        # Owners are probed and lost copies judged between the candidate read and the sweep's write; the store
        # drops rows past the delivery budget or the replay age. The offers go out before that write commits,
        # so a crash between them leaves every candidate pending.
        candidates = store.coordination.list_orphan_completions(now=now)
        dead = frozenset(item.owner for item in candidates if not alive(item.owner.pid, item.owner.started_at))
        lost = frozenset(item.delegation_id for item in candidates
                         if (item.owner not in dead or item.delegation_id in offered) and live is not None
                         and not _copy_may_be_live(item.delegation_id, item.owner.pid, item.updated_at, live, home,
                                                   offered, now))
        sweep = dict(now=now, exclude_ids=offered, dead_owners=dead, lost_ids=lost)
        orphans = store.coordination.list_orphan_completion_offers(**sweep)
        reoffered = [item.delegation_id for item in orphans if item.delegation_id in lost]
        if reoffered:
            _note_reoffers(home, reoffered, now)
        restored = _offer_pending(orphans, target_queue)
        store.coordination.sweep_orphaned_completions(**sweep)
        return restored


def maybe_sweep_orphaned_completions(target_queue, *, now: Optional[float] = None) -> int:
    """``sweep_orphaned_completions`` at most once per ``ORPHAN_SWEEP_INTERVAL_S`` per home (``now`` is
    monotonic), for delivery loops that tick far more often. Never raises into the loop."""
    home = hermes_home_key(get_hermes_home())
    now = time.monotonic() if now is None else now
    with _orphan_lock:
        last = _last_orphan_sweep.get(home)
        if last is not None and now - last < ORPHAN_SWEEP_INTERVAL_S:
            return 0
        _last_orphan_sweep[home] = now
    try:
        return sweep_orphaned_completions(target_queue)
    except Exception:
        logger.debug("Orphaned async delegation sweep failed", exc_info=True)
        return 0


def claim_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Claim one pending completion across competing consumers/processes."""
    if remote := worker_ledger():
        return remote.claim(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.claim_delivery(delegation_id=delegation_id, claim_id=claim_id)


def is_interim_delegation_event(evt: dict[str, Any]) -> bool:
    """An early per-task notice for a batch that is still running. It shares the batch's
    ``delegation_id`` but is NOT the durable completion: it must never claim, acknowledge or
    dedup against the final result's row (independent review reproduced exactly that loss)."""
    return evt.get("type") == "async_delegation" and bool(evt.get("task_failure_notice"))


def claim_event_delivery(evt: dict[str, Any], consumer: str) -> Optional[str]:
    """Claim a durable delegation event; non-durable events (and interim notices) need no token."""
    if is_interim_delegation_event(evt):
        return ""
    delegation_id = str(evt.get("delegation_id") or "") if evt.get("type") == "async_delegation" else ""
    if not delegation_id:
        return ""
    claim_id = f"{consumer}:{os.getpid()}:{uuid.uuid4().hex}"
    return claim_id if claim_completion_delivery(delegation_id, claim_id) else None


def release_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Release a failed delivery claim so another consumer may retry. Attempts are
    counted at claim time; once the budget is exhausted the row converges to
    terminal ``dropped`` (only pending rows replay on restart)."""
    if remote := worker_ledger():
        return remote.release(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.release_delivery(delegation_id=delegation_id, claim_id=claim_id)


def defer_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Return an unadmitted completion to pending without spending a delivery attempt."""
    if remote := worker_ledger():
        return remote.defer(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.defer_delivery(delegation_id=delegation_id, claim_id=claim_id)


def drop_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Terminally drop a claimed completion whose target is permanently gone (the
    spawning session ended at an explicit user boundary such as /new or reset).
    ``dropped`` — not ``delivered`` — keeps the ack honest; not ``pending`` keeps
    restart recovery from replaying it into a fail-closed drop forever."""
    if remote := worker_ledger():
        return remote.drop(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.drop_delivery(delegation_id=delegation_id, claim_id=claim_id)


def complete_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Acknowledge acceptance for the consumer holding this claim."""
    if remote := worker_ledger():
        return remote.ack(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.complete_delivery(delegation_id=delegation_id, claim_id=claim_id)


def requeue_admitted_completion(delegation_id: str, target_queue) -> bool:
    """Offer an acknowledged completion again when its receiving turn could not confirm the owner.

    The row returns to pending and its event goes back on ``target_queue``, so the next delivery
    re-runs the pre-flight. A row past the delivery budget converges to ``dropped`` instead, which
    bounds the loop; a row without a stored event is left as it is."""
    with _DB_LOCK, _ledger() as store:
        # The copy is offered before the reopen commits, so a crash between them leaves the row delivered; a
        # consumer's claim waits on ``_DB_LOCK`` until the row is pending.
        admitted = store.coordination.get_admitted_completion(delegation_id=delegation_id)
        offered = 0
        if admitted is not None:
            with _orphan_lock:  # an admitted copy already had its consumer: requeue keeps live routing
                _startup_replayed.discard(delegation_id)
            offered = _offer_pending((admitted,), target_queue)
        reopened = store.coordination.reopen_admitted_completion(delegation_id=delegation_id)
        return reopened is not None and offered == 1


def complete_event_delivery(evt: dict[str, Any], claim_id: str) -> None:
    _event_delivery(complete_completion_delivery, evt, claim_id)


def release_event_delivery(evt: dict[str, Any], claim_id: str) -> None:
    """Release a failed claim for a consumer that discards its copy (the TUI poller): the row is pending
    again, so it must stay eligible for the orphan sweep."""
    _event_delivery(release_completion_delivery, evt, claim_id)
    return_completion_offer(evt)


def return_completion_offer(evt: dict[str, Any]) -> None:
    """Hand an offered completion back to the orphan sweep after its in-memory copy was discarded while
    the durable row stays pending, e.g. a TUI session that cannot prove it owns the event drops it (every
    session poller drains one process-wide queue). The next sweep may offer the row again. Delegation ids
    are unique across profiles, so this clears the offer in every home."""
    delegation_id = str(evt.get("delegation_id") or "") if evt.get("type") == "async_delegation" else ""
    if not delegation_id or is_interim_delegation_event(evt):
        return
    with _orphan_lock:
        _offered.difference_update({key for key in _offered if key[1] == delegation_id})


def _event_delivery(fn, evt: dict[str, Any], claim_id: str) -> None:
    if claim_id and evt.get("type") == "async_delegation":
        fn(str(evt.get("delegation_id") or ""), claim_id)


def get_durable_delegation(delegation_id: str, *, home: Optional[Path] = None) -> Optional[dict[str, Any]]:
    if remote := worker_ledger():
        saved = remote.read(delegation_id)
        if saved is not None and saved.get("result") is not None:
            return {**saved, "result": redact_child_result(saved["result"])}
        return saved
    with _DB_LOCK, (_ledger() if home is None else _ledger(home)) as store:
        record = store.coordination.get_delegation(delegation_id=delegation_id)
    return None if record is None else {
        "delegation_id": delegation_id, "origin_session": record.origin_session, "state": record.state,
        "dispatched_at": record.dispatched_at, "completed_at": record.completed_at,
        "result": redact_child_result(record.result) if record.result is not None else None,
        "delivery_state": record.delivery_state.value, "delivery_attempts": record.delivery_attempts,
        "origin_session_id": record.origin_session_id}


# ``cancelled``: a task a fail-fast group or the spend ceiling never started; its work is undone like a failure's.
_FAILED_TASK_STATES = SUBAGENT_FAILURE_STATUSES | {"stalled", "unknown", "interrupted", "cancelled"}


def failed_delegations_for_session(
    origin_ui_session_id: str = "", parent_session_id: str = "", *, limit: int = 20, now: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Recently failed async delegation tasks owned by a session, newest first.

    The live roster forgets a child once it ends and does not survive a renderer reload, so a failed
    delegation had nowhere to show (#97202). This reads the durable row instead: one entry per failed
    task (a batch unit that "completed" can still carry failed tasks) with ``delegation_id``,
    ``task_index``, ``goal``, ``status``, ``error``, ``dispatched_at`` and ``completed_at``. Either selector claims a row:
    the UI session id at dispatch, or the spawner's durable session id (survives a reload re-mint)."""
    rows = _finished_rows(origin_ui_session_id, parent_session_id, limit, now)
    return _failed_tasks(rows, limit)


# Finished unit rows ``delegation_outcomes_for_session`` reads; only calls wholly inside the read are returned.
_OUTCOME_ROW_LIMIT = 512


def delegation_outcomes_for_session(
    origin_ui_session_id: str = "", parent_session_id: str = "", *, failed_limit: int = 20,
    now: Optional[float] = None, parent_session_ids: Collection[str] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(failed, outcomes)`` from ONE durable read. ``failed`` is exactly ``failed_delegations_for_session``.
    ``outcomes`` is every finished task of the session's recent calls as ``{delegation_id, task_index, status}``,
    so a fan-out card can settle after a process reload emptied the live roster. Oldest finished unit first,
    the order a client's history appends live completions in, so a client bounding it by recency drops the
    oldest calls. A call is never cut (``_uncut_calls``): no per-task cap, and a call whose unit was pruned or
    finished outside the read is left out whole; one whose other units still run keeps its finished tasks.
    *parent_session_ids*: more stored ids of the same conversation (a caller's trusted compression lineage),
    read in that one newest-first bounded read, so calls dispatched before a rotating compression still settle."""
    read = partial(_finished_rows, origin_ui_session_id, parent_session_id, _OUTCOME_ROW_LIMIT, now, parent_session_ids)
    rows = read()
    if _missing_tasks(rows):
        # A unit can finish between two reads. Rows only move inflight -> finished, so the running units read
        # BEFORE a fresh finished read cover every unit that read misses; the other order hides the whole call.
        running = _running_task_indexes()
        rows = read()
        rows = _uncut_calls(rows, running)
    failed = _failed_tasks(rows[:failed_limit], failed_limit)
    outcomes = [{"delegation_id": row.delegation_id, "task_index": index, "status": status}
                for row in reversed(rows) for index, status, _entry, _result in _finished_tasks(row)]
    return failed, outcomes


def _missing_tasks(rows) -> dict[str, set[int]]:
    """Per call: the expected tasks no finished row of *rows* covers."""
    covered: dict[str, set[int]] = {}
    expected: dict[str, set[int]] = {}
    for row in rows:
        call = _call_key(row.delegation_id)
        covered.setdefault(call, set()).update(_task_indexes(row.task, "task_indexes"))
        expected.setdefault(call, set()).update(_task_indexes(row.task, "call_task_indexes"))
    return {call: want - covered[call] for call, want in expected.items() if want - covered[call]}


def _uncut_calls(rows, running: dict[str, set[int]]) -> tuple:
    """The rows of each call that is whole or still ongoing. A call expects the tasks it handed to units
    (``call_task_indexes``; absent: every goal): a refused task never ran and is not expected, and a unit that
    fell back inline records a row of its own (``persist_inline_unit``). A call missing an expected task is
    ongoing when its running units hold every missing task, else truncated (a unit was pruned by the ledger's
    terminal cap or finished outside the read window) and left out whole."""
    missing = _missing_tasks(rows)
    cut = {call for call, gap in missing.items() if not gap <= running.get(call, set())}
    return tuple(row for row in rows if _call_key(row.delegation_id) not in cut)


def _task_indexes(task: dict[str, Any], key: str) -> set[int]:
    """The task indexes a payload names under *key*; absent: every task of the call (its ``goals``)."""
    indexes = task.get(key)
    if isinstance(indexes, list):
        return set(indexes)
    goals = task.get("goals")
    return set(range(len(goals) if isinstance(goals, list) and goals else 1))


def _running_task_indexes() -> dict[str, set[int]]:
    """Task indexes held by still-running units, by call."""
    with _DB_LOCK, _ledger() as store:
        inflight = store.coordination.list_inflight_delegations()
    held: dict[str, set[int]] = {}
    for row in inflight:
        held.setdefault(_call_key(row.delegation_id), set()).update(_task_indexes(row.task, "task_indexes"))
    return held


def _call_key(delegation_id: str) -> str:
    """The delegate_task call a unit row belongs to: split units are ``<call id>-<k>``."""
    return re.sub(r"-\d+$", "", str(delegation_id))


def _finished_rows(origin_ui_session_id: str, parent_session_id: str, limit: int, now: Optional[float],
                   parent_session_ids: Collection[str] = ()):
    if not (origin_ui_session_id or parent_session_id or any(parent_session_ids)):
        return ()
    with _DB_LOCK, _ledger() as store:
        return store.coordination.list_finished_delegations(
            origin_ui_session_id=origin_ui_session_id, parent_session_id=parent_session_id, limit=limit, now=now,
            parent_session_ids=tuple(parent_session_ids))


def _finished_tasks(row) -> list[tuple[int, str, dict[str, Any], dict[str, Any]]]:
    """``(task_index, status, entry, result)`` per settled task of one unit row; a task still waiting on its
    automatic resume is not settled."""
    task, result = row.task, redact_child_result(row.result)
    tasks = result["results"] if isinstance(result.get("results"), list) else [] if task.get("is_batch") else [result]
    if waiting_on_resume(result):  # every child waits on its automatic resume (or its one give-up failure)
        return []
    if not tasks and str(row.state).lower() in _FAILED_TASK_STATES:  # crash, stall or owner exit: no per-task rows
        tasks = [{"task_index": i, "error": result.get("error")} for i in sorted(_task_indexes(task, "task_indexes"))]
    if task.get("is_batch"):
        tasks = _indexed_entries(task, tasks)
    settled = []
    for entry in tasks:
        if waiting_on_resume(entry):
            continue
        raw_index = entry.get("task_index")
        index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else 0
        settled.append((index, str(entry.get("status") or row.state or "").lower(), entry, result))
    return settled


def _valid_index(entry: Any) -> bool:
    index = entry.get("task_index") if isinstance(entry, dict) else None
    return isinstance(index, int) and not isinstance(index, bool)


def _indexed_entries(task: dict[str, Any], entries: list) -> list:
    """A batch row's entries, an entry that lost its ``task_index`` (corrupt or foreign row) dropped and every task
    no readable entry covers then reported ``unknown`` (as ``_recovered_results`` does), never as task 0's."""
    if all(_valid_index(e) for e in entries):
        return entries
    readable = [e for e in entries if _valid_index(e)]
    covered = {e["task_index"] for e in readable}
    lost = [_unfinished_entry(task, i, "unknown", "its result entry was unreadable (no valid task_index)")
            for i in sorted(_task_indexes(task, "task_indexes") - covered)]
    return sorted([*readable, *lost], key=lambda e: e["task_index"])


def _failed_tasks(rows, limit: int) -> list[dict[str, Any]]:
    failed: list[dict[str, Any]] = []
    for row in rows:
        task = row.task
        if task.get("inline"):  # ran inside the tool call: its failures were returned there
            continue
        goals = task.get("goals") if isinstance(task.get("goals"), list) and task["goals"] else [task.get("goal") or ""]
        for index, status, entry, result in _finished_tasks(row):
            if status not in _FAILED_TASK_STATES:
                continue
            error = entry.get("error") or result.get("error")
            failed.append({
                "delegation_id": row.delegation_id, "task_index": index, "status": status,
                # ``goals`` is the whole call's list (split units store it too); task_index indexes it.
                "goal": str((goals[index] if 0 <= index < len(goals) else goals[0]) or ""),
                "error": str(error) if error else None,
                "dispatched_at": row.dispatched_at, "completed_at": row.completed_at})
    return failed[:limit]


# ── In-memory registry queries ──────────────────────────────────────────────
def _get_executor(max_workers: int) -> ThreadPoolExecutor:
    """Lazily create (or grow in place, never shrink) the shared daemon executor. Raising
    ``_max_workers`` is enough: the next ``submit`` spawns threads up to the new cap."""
    global _executor, _executor_max_workers
    with _executor_lock:
        if _executor is None:
            _executor = DaemonThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="async-delegate")
            _executor_max_workers = max_workers
        elif max_workers > _executor_max_workers:
            _executor._max_workers = max_workers
            _executor_max_workers = max_workers
        return _executor


def _submit_counted(job: Callable[[], None], max_async_children: int):
    """Submit ``job`` on the shared pool sized to the futures actually outstanding (never below the slot count)."""
    global _submitted
    with _lanes_lock:
        _submitted += 1
        demand = _submitted
    try:
        return _get_executor(max(max_async_children, demand)).submit(job)
    except BaseException:
        _uncount()
        raise


def _uncount() -> None:
    global _submitted
    with _lanes_lock:
        _submitted = max(0, _submitted - 1)


def _join_lane(slot: str, limit: Optional[int], delegation_id: str, start: Callable[[bool], None],
               cancel: Optional[Callable[[str], None]] = None) -> bool:
    """Run ``start(False)`` now when the call's lane has room (True), else queue it until a unit of the call releases
    its place and run ``start(True)`` then. An ungated unit (``limit`` None) never waits. A start run now raises to
    its caller; a waited one must settle its own unit on failure."""
    if limit is None:
        start(False)
        return True
    with _lanes_lock:
        lane = _lanes.setdefault(slot, {"limit": max(1, limit), "running": set(), "waiting": collections.deque()})
        _lane_of[delegation_id] = slot
        if len(lane["running"]) >= lane["limit"]:
            lane["waiting"].append((delegation_id, start, cancel))
            return False
        lane["running"].add(delegation_id)
    try:
        start(False)
    except BaseException:
        _leave_lane(delegation_id, start_next=False)
        raise
    return True


def _leave_lane(delegation_id: str, *, start_next: bool = True) -> None:
    """Release ``delegation_id``'s lane place (idempotent) and start the call's next waiting units in order. A
    refused start releases its place in this same loop, not a nested call: a long run of refusals (a shut-down
    executor) must not grow the stack."""
    leaving = collections.deque([delegation_id])
    while leaving:
        starts: list[tuple[str, Callable[[bool], None]]] = []
        with _lanes_lock:
            left = leaving.popleft()
            slot = _lane_of.pop(left, None)
            lane = _lanes.get(slot) if slot is not None else None
            if slot is None or lane is None:
                continue
            lane["running"].discard(left)
            while start_next and lane["waiting"] and len(lane["running"]) < lane["limit"]:
                next_id, start, _cancel = lane["waiting"].popleft()
                lane["running"].add(next_id)
                starts.append((next_id, start))
            if not lane["running"] and not lane["waiting"]:
                del _lanes[slot]
        for next_id, start in starts:
            try:
                start(True)
            except Exception:  # health: allow BLE001 -- start() settled the unit; keep draining the call's lane
                logger.warning("Async delegation %s could not start after waiting for its call's lane", next_id,
                               exc_info=True)
                leaving.append(next_id)


def _withdraw_waiting(delegation_id: Optional[str]) -> Optional[Callable[[str], None]]:
    """Take a unit still waiting in its call's lane out of the lane; its settle hook, or None once it was started
    (or never waited). Exactly one of a lane start and a withdrawal wins: both pop under ``_lanes_lock``."""
    if not delegation_id:
        return None
    with _lanes_lock:
        slot = _lane_of.get(delegation_id)
        if slot is None or (lane := _lanes.get(slot)) is None:
            return None
        for entry in lane["waiting"]:
            if entry[0] == delegation_id:
                lane["waiting"].remove(entry)
                del _lane_of[delegation_id]
                if not lane["running"] and not lane["waiting"]:
                    del _lanes[slot]
                return entry[2]
    return None


STOPPED_WAITING = "Stopped before it started: it was still waiting for a free slot."


def _settle_waiting(delegation_id: Optional[str], why: str = STOPPED_WAITING) -> bool:
    """Settle a stopped unit that is still waiting in its call's lane now (cancelled, never started) instead of when
    an earlier unit of the call leaves. False when it is no longer waiting."""
    cancel = _withdraw_waiting(delegation_id)
    if cancel is None:
        return False
    cancel(why)
    return True


# Children a stop took out of a unit still waiting in its call's lane (each released at once, never started), by
# unit. Claimed and taken under ``_lanes_lock``: a claim either lands before the lane starts the unit (its runner, or
# its never-started settle, skips the child) or finds the unit started (its poll loop cancels the child instead).
_withdrawn: dict[str, list[Any]] = {}


def _withdraw_waiting_child(delegation_id: str, agent: Any) -> bool:
    """Claim one child of a unit still waiting in its call's lane; False once the unit left the lane (or it was
    claimed already)."""
    with _lanes_lock:
        lane = _lanes.get(_lane_of.get(delegation_id))
        if lane is None or not any(entry[0] == delegation_id for entry in lane["waiting"]):
            return False
        taken = _withdrawn.setdefault(delegation_id, [])
        if any(c is agent for c in taken):
            return False
        taken.append(agent)
        return True


def withdrawn_children(delegation_id: Optional[str]) -> tuple:
    """Take the children a stop withdrew while the unit waited (already released): once, by its runner or its
    never-started settle, which both run only after the unit left its lane."""
    with _lanes_lock:
        return tuple(_withdrawn.pop(delegation_id, ())) if delegation_id else ()


def settle_stopped_waiting(agent: Any) -> bool:
    """Stop by id of a child that never started, in a unit still waiting in its call's lane: once every child of the
    unit is stopped, settle the unit now; else withdraw only this child now (released, its cancelled entry recorded
    on the unit's row) and the unit runs the rest when it starts."""
    with _records_lock:
        hits = [(r["delegation_id"], r.get("_release_child"), r.get("_context"),
                 all(getattr(c, "_delegate_stop_requested", False) is True for c in r["_children"]))
                for r in _records.values()
                if r.get("status") in _LIVE_STATES and any(c is agent for c in r.get("_children") or ())]
    settled = False
    for did, release, context, whole in hits:
        if whole:
            settled = _settle_waiting(did) or settled
        elif release is not None and _withdraw_waiting_child(did, agent):
            # Under the dispatcher's Context: the release hands a durable claim back to that profile's store.
            (context.copy().run if context is not None else lambda fn, *a: fn(*a))(release, agent)
            settled = True
    return settled


def active_count(*, home: Optional[Path] = None) -> int:
    """Number of live async delegation UNITS (one per completion message: a task group or an ungrouped task);
    *home*: only the ones that profile dispatched."""
    key = hermes_home_key(home) if home is not None else None
    with _records_lock:
        return sum(1 for r in _records.values() if r.get("status") in _LIVE_STATES
                   and (key is None or r.get("_home") == key))


def active_task_count() -> int:
    """Number of running child subagents (a batch of N contributes N; a batch with
    no goal list counts 1) — the truthful observability figure, unlike slots."""
    with _records_lock:
        return sum(
            len(r.get("task_indexes") or r["goals"])
            if r.get("is_batch") and isinstance(r.get("goals"), (list, tuple)) and r["goals"] else 1
            for r in _records.values() if r.get("status") in {"running", "finalizing"})


def _session_records(statuses, session_key: str, origin_ui_session_id: str, parent_session_id: str) -> list:
    """Records in ``statuses`` owned by a session: any non-empty selector claims the
    record — ``origin_ui_session_id`` (TUI tab), ``session_key`` (routing key at
    dispatch), or ``parent_session_id`` (spawner's durable id — the right one for
    gateway chats, whose session_key survives ``/new`` while the session id rotates)."""
    selectors = [(field, wanted) for field, wanted in (
        ("origin_ui_session_id", origin_ui_session_id), ("session_key", session_key),
        ("parent_session_id", parent_session_id)) if wanted]
    if not selectors:
        return []
    with _records_lock:
        return [r for r in _records.values() if r.get("status") in statuses
                and any(str(r.get(field) or "") == wanted for field, wanted in selectors)]


def owed_result_count(session_key: str = "", origin_ui_session_id: str = "", parent_session_id: str = "") -> int:
    """Live units of a session whose completion has NOT yet been handed to the delivery queue. A
    ``finalizing`` record stays live until its status flips, which lands just AFTER the publish; a
    parent turn that consumed that result must not count it (it would wait for a wake already spent)."""
    return sum(1 for r in _session_records(_LIVE_STATES, session_key, origin_ui_session_id, parent_session_id)
               if not r.get("_result_published"))


def has_live_for_session(session_key: str = "", origin_ui_session_id: str = "", parent_session_id: str = "") -> bool:
    """Whether a session still owns any live (running/stalling/finalizing) delegation."""
    return bool(_session_records(_LIVE_STATES, session_key, origin_ui_session_id, parent_session_id))


def _new_delegation_id() -> str:
    return f"deleg_{uuid.uuid4().hex[:8]}"


def _prune_completed_locked() -> None:
    """Drop the oldest completed records beyond the cap. Caller holds ``_records_lock``.
    ``stalling``/``finalizing`` are still live: evicting one makes the late runner return hit
    ``_finalize``'s missing-record path and silently drop a real result."""
    completed = [(rid, r) for rid, r in _records.items() if r.get("status") not in _LIVE_STATES]
    completed.sort(key=lambda kv: kv[1].get("completed_at") or kv[1].get("dispatched_at") or 0)
    for rid, _ in completed[: max(0, len(completed) - _MAX_RETAINED_COMPLETED)]:
        _records.pop(rid, None)


def _current_origin_session_id() -> str:
    """Raw session id of the ORIGINATING api_server request, or ``""``. ``HERMES_SESSION_ID``
    is unsafe here: building the child agent calls ``set_current_session_id(child.session_id)``
    just before dispatch, so the wake would self-post into the subagent's own session. The
    request-scoped ``HERMES_SESSION_CHAT_ID`` (raw X-Hermes-Session-Id on api_server) survives
    child construction; on push platforms chat_id is a chat, not a session => ``""``."""
    try:
        from gateway.session_context import get_session_env
        is_api = get_session_env("HERMES_SESSION_PLATFORM", "") == "api_server"
        return (get_session_env("HERMES_SESSION_CHAT_ID", "") or "") if is_api else ""
    except Exception:
        return ""


# ── Dispatch ────────────────────────────────────────────────────────────────
def _single_crash(error: str, duration: float) -> dict[str, Any]:
    return {"status": "error", "summary": None, "error": error, "api_calls": 0, "duration_seconds": duration}


def _batch_crash(error: str, duration: float) -> dict[str, Any]:
    return {"results": [], "error": error, "total_duration_seconds": duration}


def _batch_status(combined: dict[str, Any]) -> str:
    """Batch status: completed unless every child errored/was interrupted."""
    child_results = combined.get("results") or []
    return "error" if child_results and all(r.get("status") != "completed" for r in child_results) else "completed"


def _drop_unsubmitted(record: dict[str, Any], *, confirmed: bool) -> bool:
    """Undo a record inserted BEFORE its worker was submitted: release its capacity slot, then retract only
    this registration's durable row. A failed persist (a full disk) may leave no row to retract, so a
    retraction failure is not an error — the leaked slot it would otherwise pin is. False when a retraction
    it attempted failed: the row may remain and still holds the ID."""
    delegation_id = record["delegation_id"]
    with _records_lock:
        if _records.get(delegation_id) is not record:
            return True
        del _records[delegation_id]
    try:
        if registration_id := record.get("_registration_id"):
            with _DB_LOCK, _ledger() as store:
                store.coordination.delete_unscheduled_delegation(
                    delegation_id=delegation_id, registration_id=registration_id)
        elif confirmed and (remote := worker_ledger()):
            remote.unscheduled(delegation_id)
    except Exception:  # health: allow BLE001 -- best-effort retraction; the slot is already free
        logger.debug("Async delegation %s: could not retract its unsubmitted ledger row", delegation_id, exc_info=True)
        return False
    return True


@contextmanager
def registered_dispatches(units, *, max_async_children, capacity_error, unwithdrawn=None):
    """Register every unit passed in, in ONE durable write before any of them starts, then yield
    ``submit(delegation_id, runner)``. A refused registration yields a ``submit`` that answers that refusal;
    on exit every registered unit that was not submitted is withdrawn, and the ID of each withdrawal that
    failed is appended to ``unwithdrawn``: its row may remain, so registering it again would be refused."""
    with backend_retirement.retirement.work() as admitted:
        if not admitted:
            retiring = {"status": "rejected", "reason": RETIRING, "error": "backend is retiring; reconnect to continue"}
            yield lambda _delegation_id, _runner: retiring
            return
        now = time.time()
        records = [_dispatch_record(dispatched_at=now, **fields) for fields in units]
        live_units, refusal = _register_dispatch(records, max_async_children, capacity_error)
        if refusal is not None:
            yield lambda _delegation_id, _runner: refusal
            return
        pending = {record["delegation_id"]: record for record in records}

        def submit(delegation_id, runner):
            record = pending.pop(delegation_id)
            with _records_lock:
                if _records.get(delegation_id) is not record:
                    return {"status": "rejected", "reason": ADMISSION_FAILED, "error": ADMISSION_ERROR}
            # Units of one call share a slot, so units can exceed slots: size the pool by units or a
            # unit queues behind a full pool and the stale monitor kills it before its child ever starts.
            handle = _submit_dispatch(record, runner, max(max_async_children, live_units))
            if handle["status"] == "dispatched":
                _log_dispatched(record)
            return handle

        try:
            yield submit
        finally:
            for record in pending.values():
                if not _drop_unsubmitted(record, confirmed=True) and unwithdrawn is not None:
                    unwithdrawn.append(record["delegation_id"])


def _log_dispatched(record: dict[str, Any]) -> None:
    delegation_id, session_key = record["delegation_id"], record["session_key"] or "<cli>"
    if record.get("is_batch"):
        tasks = record.get("task_indexes") or record["goals"]
        logger.info("Dispatched async delegation batch %s (%d task(s), session_key=%s)",
                    delegation_id, len(tasks), session_key)
    else:
        logger.info("Dispatched async delegation %s (session_key=%s): %s",
                    delegation_id, session_key, (record["goal"] or "")[:80])


def _dispatch(*, runner, max_async_children, capacity_error, **kwargs) -> dict[str, Any]:
    with registered_dispatches([kwargs], max_async_children=max_async_children, capacity_error=capacity_error) as submit:
        return submit(kwargs["delegation_id"], runner)


def _register_dispatch(
    records: list[dict[str, Any]], max_async_children: int, capacity_error: str,
) -> tuple[int, Optional[dict[str, str]]]:
    """Capacity check + insert of every record happen under ONE lock hold so concurrent dispatches can't both
    pass the check and exceed the cap. At capacity the call is REJECTED (never queued) so a runaway model can't
    pile up unbounded background work. The first record's ``slot_key`` names the pool slot the call occupies;
    the units of one delegate_task call share it, so splitting a call takes no extra slot while that slot is
    held. A later registration round of the call (after an inline fallback) needs a slot of its own once the
    slot's first unit finished. One durable write then records them all."""
    record = records[0]
    additions = {r["delegation_id"]: r for r in records}
    delegation_id = record["delegation_id"]
    failed = {"status": "rejected", "reason": ADMISSION_FAILED, "error": ADMISSION_ERROR}
    try:
        worker_ledger()  # refuse unbound workers before publishing a live record
        with _records_lock:
            if any((field, record[field]) in _refused_by for field in _FENCED_FIELDS):
                return 0, {"status": "rejected", "error": "This session was closed (exit or /new): no new background work."}
            if len(additions) != len(records) or any(did in _records for did in additions):
                logger.warning("Async delegation %s refused: an ID of the call is repeated or already in use in this process", delegation_id)
                return 0, {**failed, "error": ADMISSION_CONFLICT_ERROR}
            active_slots = {r.get("slot_key") or r["delegation_id"] for r in _records.values()
                            if r.get("status") in _ACTIVE_STATES}
            if record["slot_key"] not in active_slots and len(active_slots) >= max_async_children:
                return 0, {"status": "rejected", "error": capacity_error}
            _records.update(additions)
            live_units = sum(1 for r in _records.values() if r.get("status") in _LIVE_STATES)
        _persist_dispatch(*records)
    except BaseException as exc:
        # A full disk (or any storage failure) after the capacity insert must release the slot:
        # a leaked slot permanently narrows the pool for every later delegation. A worker RPC can fail
        # after commit, so an unconfirmed worker row is never withdrawn.
        for item in records:
            _drop_unsubmitted(item, confirmed=False)
        if not isinstance(exc, Exception):
            raise
        if isinstance(exc, AuthorityRefusal) and exc.reason == "admission_conflict":
            logger.warning("Async delegation %s refused: an ID of the call is already recorded", delegation_id)
            return 0, {**failed, "error": ADMISSION_CONFLICT_ERROR}
        if isinstance(exc, AuthorityRefusal) and exc.reason == "delegation_capacity":
            # ``reason``: no pool setting frees a report slot, so the caller says so.
            logger.warning("Async delegation %s refused: too many child reports are still owed", delegation_id)
            return 0, {"status": "rejected", "reason": REPORTS_FULL, "error": _REPORTS_FULL_ERROR}
        logger.exception("Could not register background delegation %s", delegation_id)
        return 0, failed
    return live_units, None


def _dispatch_record(
    *, delegation_id: str, goal: str, goals: Optional[list[str]], context: Optional[str],
    toolsets: Optional[list[str]], role: str, model: Optional[str], session_key: str,
    parent_session_id: Optional[str], dispatched_at: float, origin_ui_session_id: str,
    origin_session_id: str, interrupt_fn: Optional[Callable[[], None]],
    progress_fn: Optional[Callable[[], tuple]], slot_key: Optional[str] = None,
    task_indexes: Optional[list[int]] = None, call_task_indexes: Optional[list[int]] = None,
    task_transcripts: Optional[dict[str, str]] = None, unit_limit: Optional[int] = None,
    task_keys: Optional[dict[str, str]] = None,
    never_started: Optional[Callable[[str], dict[str, Any]]] = None,
    abandon_fn: Optional[Callable[[], None]] = None, children: tuple = (),
    release_child: Optional[Callable[[Any], None]] = None,
) -> dict[str, Any]:
    """The in-memory record of one single (``goals is None``) or batch unit. ``unit_limit``: at most this many of the
    slot's units hold a worker thread; the rest wait in its lane. ``never_started(why)``: the result of a unit that was
    handed out but whose runner never ran (its waited submit failed, or its future was cancelled); it releases what the
    runner would have and reports each task. A stop that withdrew the unit from its lane calls ``never_started(why,
    "cancelled")``. ``release_child(child)``: releases one of ``children`` that a stop withdrew while the unit waited
    in its lane (``settle_stopped_waiting``). ``abandon_fn``: called once the stale monitor force-finalizes the unit,
    before its lane place is released, so the call's launch control stops waiting on workers that no longer report
    (``waves.WaveGate.abandon``)."""
    is_batch = goals is not None
    return {
        "delegation_id": delegation_id, "goal": goal, **({"goals": list(goals)} if is_batch else {}),
        "context": context, "toolsets": list(toolsets) if toolsets else None, "role": role, "model": model,
        "session_key": session_key, "origin_ui_session_id": origin_ui_session_id,
        "origin_session_id": origin_session_id, "parent_session_id": parent_session_id,
        **_capture_routing_origin(),
        "status": "running", "dispatched_at": dispatched_at, "completed_at": None,
        "interrupt_fn": interrupt_fn, **({"is_batch": True} if is_batch else {}), "progress_fn": progress_fn,
        "slot_key": slot_key or delegation_id,
        # Recovery may run under a different terminal policy from dispatch.
        **({"task_transcripts": dict(task_transcripts), "hide_transcript_paths": not show_transcript_paths()}
           if task_transcripts else {}),
        # Which of the call's ``goals`` this unit runs (None = all of them).
        **({"task_indexes": list(task_indexes)} if task_indexes is not None else {}),
        # Which of the call's tasks its units run (None = all of them): refused tasks never get a unit.
        **({"call_task_indexes": list(call_task_indexes)} if call_task_indexes is not None else {}),
        # The caller's manifest keys by task index: stand-ins for unfinished tasks (stall, crash, recovery) keep them.
        **({"task_keys": dict(task_keys)} if task_keys else {}),
        # The one stale-monitor thread serves every profile and starts with an empty Context;
        # a forced finalization runs under the dispatcher's so it settles the same state.db.
        "_context": contextvars.copy_context(),
        # Stale-monitor bookkeeping (see _stale_monitor_loop).
        "_progress_token": None, "_progress_ts": dispatched_at, "_interrupted_at": None, "_abandon_fn": abandon_fn,
        "_never_started": never_started, "_unit_limit": unit_limit, "_children": tuple(children),
        "_release_child": release_child,
        "_home": hermes_home_key(get_hermes_home())}  # the profile that dispatched it (``active_count(home=...)``)


def _submit_dispatch(record: dict[str, Any], runner: Callable[[], dict[str, Any]], pool_size: int) -> dict[str, Any]:
    delegation_id, dispatched_at = record["delegation_id"], record["dispatched_at"]
    is_batch = record.get("is_batch")
    label = " batch" if is_batch else ""
    classify = _batch_status if is_batch else (lambda r: r.get("status") or "completed")
    crash_result = _batch_crash if is_batch else _single_crash
    never_started, unit_limit = record.get("_never_started"), record.get("_unit_limit")
    try:
        lease = notify_lease.acquire(record["session_key"])
    except Exception as exc:  # health: allow BLE001 -- the slot is released; the caller gets the rejection
        # A lease failure must release the slot too.
        _drop_unsubmitted(record, confirmed=True)
        logger.warning("Async delegation%s %s could not be admitted: %s", label, delegation_id, exc)
        return {"status": "rejected", "error": f"Failed to schedule async delegation{label}: {exc}"}
    with _records_lock:
        record["_approval_lease"] = lease

    def _worker() -> None:
        result: dict[str, Any] = {}
        status = "error"
        with _records_lock:
            rec = _records.get(delegation_id)
            if rec is not None:
                # The stall clock starts when the runner starts; a unit queued behind a full pool is not stalled.
                rec.update(_started=True, _progress_ts=time.time())
        try:
            result = notify_lease.run(lease, runner) or {}
            status = classify(result)
        except Exception as exc:
            logger.exception(f"Async delegation{label} %s crashed", delegation_id)
            result = crash_result(f"{error_type_name(exc)}: {exc}", round(time.time() - dispatched_at, 2))
        finally:
            _finalize(delegation_id, result, status)

    retirement = backend_retirement.retirement

    # The outer dispatch reservation prevents a freeze during this handoff. Retain a worker
    # reservation too: the stall monitor may finalize its registry record before it really exits.
    retirement.acquire()
    job = propagate_context_to_thread(_worker)  # the dispatcher's context, even when a lane starts it later
    dispatch_context = record["_context"]

    def settle_unstarted(why: str, status: str) -> None:
        """Settle a handed-out unit whose runner never ran. Its cleanup and completion run under the dispatcher's
        Context (its profile's store): a lane releaser or pool callback thread carries another unit's, or none."""
        dispatch_context.copy().run(lambda: _finalize(delegation_id, never_ran(why, status), status))

    def never_ran(why: str, status: str = "error") -> dict[str, Any]:
        if never_started is not None:
            try:
                # ``status`` only for a stop: the documented one-argument call stays the scheduler-refusal path.
                return never_started(why, "cancelled") if status == "interrupted" else never_started(why)
            except Exception:  # health: allow BLE001 -- the unit must still settle and emit its completion
                logger.warning("Async delegation%s %s: never-started cleanup failed", label, delegation_id, exc_info=True)
        return crash_result(why, 0)

    def worker_done(completed):
        try:
            lease.release()
            if completed.cancelled():
                settle_unstarted("Worker cancelled before start", "interrupted")
        finally:
            _uncount()
            retirement.release()
            _leave_lane(delegation_id)

    def start(waited: bool) -> None:
        try:
            # Units of one call share a slot, so units can exceed slots: the pool is sized by outstanding
            # submissions (never below the registered units) or a unit queues behind a full pool and the stale
            # monitor kills it before its child ever starts.
            future = _submit_counted(job, pool_size if unit_limit is None else unit_limit)
        except Exception as exc:
            if not waited:
                raise
            # A unit that waited in its call's lane was already handed out: settle it instead of dropping it.
            retirement.release()
            lease.release()
            settle_unstarted(f"Failed to schedule async delegation{label}: {exc}", "error")
            raise
        future.add_done_callback(worker_done)

    def cancel_waiting(why: str) -> None:
        """A stop withdrew the unit from its call's lane before it started: settle it as cancelled."""
        retirement.release()
        lease.release()
        settle_unstarted(why, "interrupted")

    try:
        _join_lane(record["slot_key"], unit_limit, delegation_id, start, cancel_waiting)
    except Exception as exc:
        logger.exception("Executor refused delegation %s", delegation_id)
        retirement.release()
        lease.release()
        _drop_unsubmitted(record, confirmed=True)
        return {"status": "rejected", "error": f"Failed to schedule async delegation{label}: {exc}"}
    if record["progress_fn"] is not None:
        _ensure_stale_monitor()
    return {"status": "dispatched", "delegation_id": delegation_id}


def dispatch_async_delegation(
    *, goal: str, context: Optional[str], toolsets: Optional[list[str]], role: str, model: Optional[str],
    session_key: str, parent_session_id: Optional[str] = None, runner: Callable[[], dict[str, Any]],
    origin_ui_session_id: str = "", origin_session_id: str = "", interrupt_fn: Optional[Callable[[], None]] = None,
    max_async_children: int = _DEFAULT_MAX_ASYNC_CHILDREN, progress_fn: Optional[Callable[[], tuple]] = None,
) -> dict[str, Any]:
    """Spawn ``runner`` on the daemon executor and return a handle immediately.
    ``session_key``/``parent_session_id`` are captured on the parent thread (the worker carries
    no contextvars) and route the completion back to the spawning session.
    ``progress_fn() -> (token, in_tool)`` enables stale monitoring; omitted = unmonitored.
    Returns ``{"status": "dispatched", "delegation_id"}`` or ``{"status": "rejected", "error"}``.
    A rejection with ``reason="admission_failed"`` must not be retried inline."""
    return _dispatch(
        delegation_id=_new_delegation_id(), goal=goal, goals=None, context=context,
        toolsets=toolsets, role=role, model=model, session_key=session_key,
        parent_session_id=parent_session_id, runner=runner,
        origin_ui_session_id=origin_ui_session_id, origin_session_id=origin_session_id,
        interrupt_fn=interrupt_fn, max_async_children=max_async_children, progress_fn=progress_fn,
        capacity_error=(
            f"Async delegation capacity reached ({max_async_children} running). Wait for one to finish "
            "(its result will re-enter the chat), or run this task synchronously (background=false). "
            "Raise delegation.max_concurrent_children in config.yaml to allow more concurrent background subagents."))


def _batch_goal(goals, task_indexes):
    selected = [goals[i] for i in task_indexes] if task_indexes is not None else goals
    return selected[0] if len(selected) == 1 else f"{len(selected)} parallel subagents: " + "; ".join(g[:40] for g in selected)


def registered_batch(units, *, goals, context, role, max_async_children, toolsets=None, slot_key=None,
                     unwithdrawn=None, **routing):
    slot_key = slot_key or units[0]["delegation_id"]
    fields = [dict(**unit, goal=_batch_goal(goals, unit["task_indexes"]), goals=goals, context=context,
                   role=role, toolsets=toolsets, slot_key=slot_key, **routing) for unit in units]
    return registered_dispatches(
        fields, max_async_children=max_async_children, unwithdrawn=unwithdrawn,
        capacity_error=(
            f"Async delegation capacity reached ({max_async_children} running). Wait for one to finish "
            "(its result will re-enter the chat), or raise delegation.max_concurrent_children in "
            "config.yaml to allow more concurrent background units."))


def dispatch_async_delegation_batch(
    *, goals: list[str], context: Optional[str], toolsets: Optional[list[str]], role: str, model: Optional[str],
    session_key: str, parent_session_id: Optional[str] = None, runner: Callable[[], dict[str, Any]],
    origin_ui_session_id: str = "", origin_session_id: str = "", interrupt_fn: Optional[Callable[[], None]] = None,
    max_async_children: int = _DEFAULT_MAX_ASYNC_CHILDREN, delegation_id: Optional[str] = None,
    progress_fn: Optional[Callable[[], tuple]] = None, slot_key: Optional[str] = None,
    task_indexes: Optional[list[int]] = None, call_task_indexes: Optional[list[int]] = None,
    task_transcripts: Optional[dict[str, str]] = None, unit_limit: Optional[int] = None,
    task_keys: Optional[dict[str, str]] = None,
    never_started: Optional[Callable[[str], dict[str, Any]]] = None,
    abandon_fn: Optional[Callable[[], None]] = None, registration: Optional[Callable] = None, children: tuple = (),
    release_child: Optional[Callable[[Any], None]] = None,
) -> dict[str, Any]:
    """Dispatch a fan-out unit (a whole batch, or one ``group`` of a delegate_task call) as ONE
    background unit: ``runner`` runs its tasks and returns the combined ``{"results": [...],
    "total_duration_seconds": N}`` dict. The unit occupies ONE async slot — or joins the slot named
    by ``slot_key`` (in-unit parallelism is bounded separately) — and produces a SINGLE completion
    event carrying per-task ``results``. ``registration`` is the per-unit hand-off seam: the ``submit`` of an
    open ``registered_batch`` that already recorded this unit. With it only ``delegation_id`` and ``runner`` are
    used and every other argument is ignored; without it the unit registers on its own."""
    delegation_id = delegation_id or _new_delegation_id()
    if registration is not None:
        return registration(delegation_id, runner)
    unit = dict(delegation_id=delegation_id, model=model, interrupt_fn=interrupt_fn, progress_fn=progress_fn,
                task_indexes=task_indexes, call_task_indexes=call_task_indexes, task_transcripts=task_transcripts,
                unit_limit=unit_limit, task_keys=task_keys, never_started=never_started, abandon_fn=abandon_fn,
                children=children, release_child=release_child)
    with registered_batch(
        [unit], goals=goals, context=context, toolsets=toolsets, role=role, session_key=session_key,
        parent_session_id=parent_session_id, origin_ui_session_id=origin_ui_session_id, origin_session_id=origin_session_id,
        max_async_children=max_async_children, slot_key=slot_key,
    ) as submit:
        return submit(delegation_id, runner)


def persist_inline_unit(
    *, delegation_id: str, goals: list[str], task_indexes: list[int], call_task_indexes: Optional[list[int]],
    results: list[dict[str, Any]], session_key: str, origin_ui_session_id: str, origin_session_id: str,
    parent_session_id: Optional[str], dispatched_at: float,
) -> None:
    """Record a unit of an admitted call that ran inline (its async dispatch failed) as a delivered row, so the
    call's durable outcomes stay whole. Its results already returned in the tool result: never offered.
    Best-effort: a failed write leaves the call truncated in the outcome read, never a wrong outcome."""
    record = {
        "delegation_id": delegation_id, "goal": goals[task_indexes[0]] if task_indexes else "", "goals": list(goals),
        "is_batch": True, "task_indexes": list(task_indexes), "inline": True, "session_key": session_key,
        "origin_ui_session_id": origin_ui_session_id, "origin_session_id": origin_session_id,
        "parent_session_id": parent_session_id, "dispatched_at": dispatched_at,
        **({"call_task_indexes": list(call_task_indexes)} if call_task_indexes is not None else {})}
    result = {"results": list(results)}
    try:
        _persist_dispatch(record)
        _persist_completion({"type": "async_delegation", "delegation_id": delegation_id, "is_batch": True,
                             "status": _batch_status(result), "completed_at": time.time(), "results": result["results"]},
                            result, delivery="delivered")
    except Exception:  # health: allow BLE001 -- the inline results were already returned to the model
        logger.warning("Async delegation %s: could not record its inline unit", delegation_id, exc_info=True)


# ── Finalization + completion events ────────────────────────────────────────
def _keep_finished_children(record: dict[str, Any], result: Any, status: str) -> Any:
    """A batch unit that stalled or whose runner raised has no per-task results: children that already
    finished (``record_unit_child``) keep theirs, and only the rest take the unit's status."""
    finished = record.get("_finished_children") or {}
    # A keyed unit can stall before its first child reports. Keep the manifest even then.
    if result.get("results") or not (finished or record.get("task_keys")):
        return result
    indexes = record.get("task_indexes") or range(len(record.get("goals") or []))
    results = [finished.get(i) or _unfinished_entry(record, i, status, result.get("error")) for i in indexes]
    mark_shared_workspace(results)  # the unfinished ones may have edited: finished children's checks are not current
    return {**result, "results": results}


def _finalize(delegation_id: str, result: Any, status: str) -> bool:
    """Atomically claim terminal delivery, push the completion event, then mark ``status``.
    ``result`` is a dict or a callable receiving the record snapshot (stall path). The record
    stays active ("finalizing") until durable persistence and queue publication finish; otherwise
    process shutdown can kill this daemon worker after status flips but before SQLite commits.
    A second call for the same id (late runner return after a forced stall) is a no-op (False)."""
    with _records_lock:
        record = _records.get(delegation_id)
        if record is None or record.get("status") not in _ACTIVE_STATES:
            return False
        # Read before the status flips: the stall monitor stopped this unit (``_push_completion_event``).
        record["_stall_stopped"] = record.get("status") == "stalling"
        record["status"] = "finalizing"
        record["completed_at"] = time.time()
        record["interrupt_fn"] = None  # drop the closure; child is done
        record["progress_fn"] = None  # stop stale-monitor sampling
        snapshot = dict(record)
    lease = snapshot.get("_approval_lease")
    if lease is not None:
        lease.release()
    final = result(snapshot) if callable(result) else result
    _push_completion_event(snapshot, _keep_finished_children(snapshot, final, status), status)
    with _records_lock:
        if delegation_id in _records:
            _records[delegation_id]["status"] = status
            # Only an active record is ever force-finalized under its dispatcher's Context; a
            # retained completed one would otherwise pin that turn's agent and history.
            _records[delegation_id].pop("_context", None)
            _records[delegation_id].pop("_finished_children", None)
            _records[delegation_id].pop("_abandon_fn", None)
        _prune_completed_locked()
    return True


def completion_event(record: dict[str, Any], result: dict[str, Any], status: str) -> tuple[dict, dict, bool]:
    """``(event, result, silent)`` for a finished unit: the type='async_delegation' event, the result it carries,
    and whether every child waits on a promised automatic resume (the parent then hears nothing)."""
    result = redact_child_result(result, force=False)
    if record.get("_stall_stopped") and "stall_grace_seconds" not in result:
        # Its runner unwound on the stall monitor's stop inside the grace window: the children read as
        # interrupted, exactly like a user stop. The stall context says which one it was.
        result = {**result, **_stall_meta(record)}
    is_batch = bool(record.get("is_batch"))
    children = result.get("results") or ([] if is_batch else [result])
    waiting = [r for r in children if waiting_on_resume(r)]
    silent = bool(children) and len(waiting) == len(children)  # every child will resume: the parent hears nothing
    dispatched_at = record.get("dispatched_at") or time.time()
    completed_at = record.get("completed_at") or time.time()
    if is_batch:
        # Only the notice projects a promise as waiting. Keep the original outcome if a session stop wins.
        if waiting and not silent:
            children = [{**r, "status": "waiting_to_resume"} if r in waiting else r for r in children]
        payload = {
            "is_batch": True, "results": children,
            "live_transcripts": result.get("live_transcripts"), "error": result.get("error"),
            "total_duration_seconds": result.get("total_duration_seconds"),
            **({"group": result["group"]} if result.get("group") is not None else {}),
            # A fail-fast group's trigger: which task failed and so cancelled the rest (``waves.WaveGate``).
            **({"fail_fast": result["fail_fast"]} if result.get("fail_fast") else {})}
    else:
        # A runner with no measured count (a cron run without a session) omits api_calls: never a fake 0.
        payload = {
            "summary": result.get("summary"), "error": result.get("error"),
            **({"api_calls": result["api_calls"]} if result.get("api_calls") is not None else {}),
            "duration_seconds": result.get("duration_seconds", round(completed_at - dispatched_at, 2))}
    evt = {
        "type": "async_delegation", "delegation_id": record.get("delegation_id"),
        # session_key routes back to the originating gateway session; "" => CLI.
        "session_key": record.get("session_key", ""),
        "origin_ui_session_id": record.get("origin_ui_session_id", ""),
        "origin_session_id": record.get("origin_session_id", ""),
        "parent_session_id": record.get("parent_session_id"),
        "goal": record.get("goal", ""), **({"goals": record.get("goals")} if is_batch else {}),
        "context": record.get("context"), "toolsets": record.get("toolsets"), "role": record.get("role"),
        "model": record.get("model") if is_batch else (result.get("model") or record.get("model")),
        "status": status, **payload, "dispatched_at": dispatched_at, "completed_at": completed_at,
        **({} if is_batch else {"exit_reason": result.get("exit_reason")}),
        **{k: record[k] for k in _ROUTING_KEYS if record.get(k)},
        **{k: result[k] for k in _STALL_META_KEYS if k in result}}
    return evt, result, silent


def _mark_result_published(delegation_id: Optional[str]) -> None:
    with _records_lock:
        if delegation_id in _records:
            _records[delegation_id]["_result_published"] = True


def _push_completion_event(record: dict[str, Any], result: dict[str, Any], status: str) -> None:
    """Push a type='async_delegation' event onto the shared completion queue. Batch records
    (``is_batch``) carry the per-task ``results`` list (plus live transcript paths, the
    full-fidelity record of each child's run) instead of a single summary. Best-effort: failure
    must not crash the worker, but it WOULD mean a silently-lost result, so we log loudly.

    The queued event is the parent's in-process copy and honours ``security.redact_secrets: false``;
    ``_persist_completion`` re-scrubs with force for the durable row (and the worker IPC)."""
    label = " batch" if record.get("is_batch") else ""
    try:
        from terminal_backends.process_registry import process_registry
    except Exception as exc:  # pragma: no cover  # health: allow BLE001 -- a worker thread logs the lost result
        logger.error(f"Async delegation{label} %s finished but process_registry import failed; "
                     "result lost: %s", record.get("delegation_id"), exc)
        return
    evt, result, silent = completion_event(record, result, status)
    try:
        if _persist_completion(evt, result, delivery="delivered" if silent else "pending") == "dropped":
            return
    except Exception as exc:
        logger.error(f"Async delegation{label} %s: durable completion write failed; delivering in-memory "
                     "only (a restart may report this unit as unknown): %s", record.get("delegation_id"), exc)
    if silent:
        logger.info("Async delegation %s: every child waits on an automatic resume; no completion delivered",
                    record.get("delegation_id"))
        return
    _mark_result_published(record.get("delegation_id"))  # before the put: a consumer must never see it owed
    try:
        process_registry.completion_queue.put(evt)
    except Exception as exc:  # pragma: no cover
        logger.error(f"Async delegation{label} %s: failed to enqueue completion event; "
                     "result lost: %s", record.get("delegation_id"), exc)


def push_task_failure_notice(delegation_id: str, entry: dict[str, Any], *, n_tasks: int) -> None:
    """Surface ONE failed child of a still-running detached batch to the parent now, instead of
    when the slowest sibling finishes. In a 1,393-agent run every wave-1 child died in a 401 storm
    at 08:29 and the parent learned of it at 09:36, when the batch's "unknown outcome" block finally
    arrived: 66 minutes of a dead wave with nothing running. The notice rides the same
    ``type="async_delegation"`` event shape as the batch result (so every drain/route/format path
    treats it identically) with ``task_failure_notice=True`` and a single-entry ``results`` list; the
    batch record is NOT finalized and its consolidated result still arrives as before. In-process
    queue only (never persisted), so the parent's copy honours ``security.redact_secrets: false``."""
    entry = redact_child_result(entry, force=False)
    with _records_lock:
        record = _records.get(delegation_id)
        if record is None or record.get("status") not in _ACTIVE_STATES:
            return
        snapshot = dict(record)
    try:
        from terminal_backends.process_registry import process_registry
    except Exception as exc:  # pragma: no cover
        logger.error("Async delegation batch %s: task failure notice dropped (process_registry import): %s", delegation_id, exc)
        return
    evt = {
        "type": "async_delegation", "task_failure_notice": True, "is_batch": True, "n_tasks": n_tasks,
        "delegation_id": delegation_id, "results": [entry],
        "session_key": snapshot.get("session_key", ""),
        "origin_ui_session_id": snapshot.get("origin_ui_session_id", ""),
        "origin_session_id": snapshot.get("origin_session_id", ""),
        "parent_session_id": snapshot.get("parent_session_id"),
        "goal": snapshot.get("goal", ""), "goals": snapshot.get("goals"), "context": snapshot.get("context"),
        "toolsets": snapshot.get("toolsets"), "role": snapshot.get("role"), "model": snapshot.get("model"),
        "status": "running", "dispatched_at": snapshot.get("dispatched_at") or time.time(), "completed_at": time.time(),
        **{k: snapshot[k] for k in _ROUTING_KEYS if snapshot.get(k)}}
    try:
        process_registry.completion_queue.put(evt)
    except Exception as exc:  # pragma: no cover
        logger.error("Async delegation batch %s: failed to enqueue task failure notice: %s", delegation_id, exc)


# ── Stale monitor ───────────────────────────────────────────────────────────
def _ensure_stale_monitor() -> None:
    """Start (once) the stale-delegation monitor thread. One daemon thread serves
    every dispatch; it exits when no monitorable records remain and is restarted
    by the next dispatch with a ``progress_fn``."""
    global _monitor_thread
    with _monitor_lock:
        if _monitor_thread is not None and _monitor_thread.is_alive():
            return
        _monitor_stop.clear()
        _monitor_thread = threading.Thread(
            target=_stale_monitor_loop, name="async-delegate-stale-monitor", daemon=True)
        _monitor_thread.start()


def _sweep_stale_locked(now: float):
    """One monitor pass over ``_records``; caller holds ``_records_lock``. Returns
    ``(stalled, expired, any_monitorable)``: newly-stalling ``(delegation_id, quiet_for, in_tool)``
    tuples, stalling ids past the grace window, and whether anything is left to monitor."""
    stalled, expired, any_monitorable = [], [], False  # (delegation_id, quiet_for, in_tool) / ids past grace
    for record in _records.values():
        status = record.get("status")
        if status == "stalling":
            any_monitorable = True
            if now - (record.get("_interrupted_at") or now) >= _STALL_GRACE_SECONDS:
                expired.append(record["delegation_id"])
            continue
        progress_fn = record.get("progress_fn")
        if status != "running" or progress_fn is None:
            continue
        any_monitorable = True
        if not record.get("_started"):
            continue  # queued behind a full pool: not stalled, but keep the monitor alive for when it starts
        try:
            token, in_tool = progress_fn()
            if token is None:  # A running coordinator can still be waiting for a child slot.
                record.update(_progress_token=None, _progress_ts=now)
                continue
        except Exception:
            # An unreadable child must not look permanently healthy —
            # keep the last timestamp running instead of refreshing it.
            token, in_tool = record.get("_progress_token"), False
        if token != record.get("_progress_token"):
            record.update(_progress_token=token, _progress_ts=now)
            continue
        quiet_for = now - (record.get("_progress_ts") or now)
        limit = _STALE_IN_TOOL_SECONDS if in_tool else _STALE_IDLE_SECONDS
        if quiet_for >= limit:
            # Stall context feeds the terminal event and status listings.
            record.update(
                status="stalling", _interrupted_at=now, _stall_quiet_seconds=round(quiet_for, 2),
                _stall_threshold_seconds=limit, _stall_in_tool=bool(in_tool))
            stalled.append((record["delegation_id"], quiet_for, in_tool))
    return stalled, expired, any_monitorable


def _call_interrupt(fn, msg: str, *args) -> bool:
    """Invoke an ``interrupt_fn``; True on success, else debug-log ``msg`` (+ exc)."""
    if not callable(fn):
        return False
    try:
        fn()
        return True
    except Exception as exc:
        logger.debug(msg, *args, exc)
        return False


def _stale_monitor_loop() -> None:
    """Sweep running delegations for stalled progress. A changed progress token refreshes the
    record's timestamp; a frozen token past the idle/in-tool threshold marks the record
    ``stalling`` and calls ``interrupt_fn``; a ``stalling`` record still unreturned after the
    grace window is force-finalized with a terminal ``stalled`` event."""
    while not _monitor_stop.wait(_STALE_CHECK_INTERVAL):
        now = time.time()
        with _records_lock:
            stalled, expired, any_monitorable = _sweep_stale_locked(now)
        for delegation_id, quiet_for, in_tool in stalled:
            logger.warning("Async delegation %s made no progress for %.0fs "
                           "(in_tool=%s) — interrupting; grace window %.0fs",
                           delegation_id, quiet_for, in_tool, _STALL_GRACE_SECONDS)
            with _records_lock:
                fn = (_records.get(delegation_id) or {}).get("interrupt_fn")
            _call_interrupt(fn, "Async delegation %s stall interrupt failed: %s", delegation_id)
        for delegation_id in expired:
            with _records_lock:
                record = _records.get(delegation_id) or {}
                ctx, abandon = record.get("_context") or contextvars.copy_context(), record.get("_abandon_fn")
            if ctx.run(_finalize, delegation_id, lambda rec, d=delegation_id: _stalled_result(d, rec), "stalled"):
                # Its wedged workers keep their launch slots; the call's waiting children stop waiting on them.
                _call_interrupt(abandon, "Async delegation %s stall abandon failed: %s", delegation_id)
            _leave_lane(delegation_id)  # its wedged thread stays counted; the call's waiting units go on
        if not any_monitorable:
            return


def _stalled_error_text(event_record: dict[str, Any]) -> str:
    """Human wording for a force-finalized stall. This string reaches the user (CLI timeline, Desktop
    async-result card), so it names the task, how long it was silent, and what to do — no issue
    numbers or worker internals (those stay in the log line and the stall_* metadata)."""
    goal = " ".join(str(event_record.get("goal") or "").split())
    label = f'Background task "{goal[:120]}"' if goal else "The background task"
    quiet = float(event_record.get("_stall_quiet_seconds") or 0)
    silence = f" after {round(quiet / 60)} min of no progress" if quiet >= 60 else ""
    return (f"{label} stopped responding{silence} and was cancelled. Nothing else was affected; "
            "ask me to run it again if you still need it.")


def _stall_meta(event_record: dict[str, Any]) -> dict[str, Any]:
    """Structured stall context: lets parents/UIs tell a stall-monitor stop from other outcomes
    without parsing the error string."""
    stall_in_tool = event_record.get("_stall_in_tool")
    return {
        "stalled_after_quiet_seconds": event_record.get("_stall_quiet_seconds"),
        "stall_threshold_seconds": event_record.get("_stall_threshold_seconds"),
        "stall_phase": "in_tool" if stall_in_tool else "idle" if stall_in_tool is not None else None,
        "stall_grace_seconds": _STALL_GRACE_SECONDS}


def _stalled_result(delegation_id: str, event_record: dict[str, Any]) -> dict[str, Any]:
    """Synthetic terminal result for a stalling delegation whose runner never returned."""
    completed_at = event_record.get("completed_at") or time.time()
    duration = round(completed_at - (event_record.get("dispatched_at") or completed_at), 2)
    error = _stalled_error_text(event_record)
    logger.error("Async delegation %s force-finalized as stalled after %.0fs", delegation_id, duration)
    stall_meta = _stall_meta(event_record)
    if event_record.get("is_batch"):
        return {**_batch_crash(error, duration), **stall_meta}
    return {**_single_crash(error, duration), "status": "stalled", "exit_reason": "stalled", **stall_meta}


# ── Observability + control ─────────────────────────────────────────────────
def _children_activity_from_token(token: Any, now: float) -> Optional[list]:
    """Parse a progress token into per-child activity dicts (best-effort): child_run
    emits one ``(api_call_count, current_tool, last_activity_ts)`` tuple per child, a fan-out unit appends the
    child's ``task_index`` (``batch._batch_progress_token``); foreign token shapes degrade to ``None`` entries."""
    try:
        parts = list(token)
    except TypeError:
        return None
    out: list[Optional[dict[str, Any]]] = []
    for part in parts:
        if not (isinstance(part, (list, tuple)) and len(part) >= 2):
            out.append(None)
            continue
        entry: dict[str, Any] = {"api_calls": part[0], "current_tool": part[1]}
        if len(part) >= 3 and isinstance(part[2], (int, float)):
            entry["seconds_since_activity"] = round(max(0.0, now - float(part[2])), 1)
        if len(part) >= 4 and isinstance(part[3], int):
            entry["task_index"] = part[3]
        out.append(entry)
    return out


def list_async_delegations() -> list[dict[str, Any]]:
    """Snapshot of async delegations (running + recently completed) without callables or private
    monitor bookkeeping; adds computed live fields for UIs (``seconds_since_progress``,
    ``children_activity``/``in_tool`` sampled from ``progress_fn``) and stall context once tripped.

    Safe to call from any thread. See #51690.
    """
    now = time.time()
    samplers: dict[str, Callable] = {}
    with _records_lock:
        items = []
        for r in _records.values():
            item = {k: v for k, v in r.items() if k not in {"interrupt_fn", "progress_fn"} and not k.startswith("_")}
            if r.get("_home"):
                item["profile_home"] = r["_home"]
            status = r.get("status")
            if status in _ACTIVE_STATES:
                if r.get("_progress_ts"):
                    item["seconds_since_progress"] = round(now - r["_progress_ts"], 1)
                if callable(r.get("progress_fn")):
                    samplers[r["delegation_id"]] = r["progress_fn"]
            if status in ("stalling", "stalled"):
                for src, dst in _STALL_FIELD_MAP:
                    if r.get(src) is not None:
                        item[dst] = r.get(src)
            items.append(item)
    # Sample OUTSIDE the lock — progress_fn reads child-agent attributes and a
    # slow/broken sampler must not block every dispatch/finalize.
    for item in items:
        fn = samplers.get(item.get("delegation_id"))
        if fn is None:
            continue
        try:
            token, in_tool = fn()
        except Exception:
            continue
        activity = _children_activity_from_token(token, now)
        if activity is not None:
            item["children_activity"] = activity
        item["in_tool"] = bool(in_tool)
    return items


def _interrupt_records(targets: list[dict[str, Any]], caller: str, reason: str, msg: str, *,
                       settle_waiting: bool = True) -> int:
    """Call ``interrupt_fn`` on each record; log ``msg`` once; returns how many succeeded."""
    # A unit still waiting in its call's lane never started: settle it now (cancelled), not when an earlier unit of
    # the call leaves. Its own hook releases its lease and retirement reservation.
    withdrawn = {r.get("delegation_id") for r in targets if settle_waiting and _settle_waiting(r.get("delegation_id"))}
    settled = len(withdrawn)
    targets = [r for r in targets if r.get("delegation_id") not in withdrawn]
    for record in targets:
        lease = record.get("_approval_lease")
        if lease is not None:
            lease.release()
    count = settled + sum(
        _call_interrupt(r.get("interrupt_fn"), "%s: %s interrupt failed: %s", caller, r.get("delegation_id"))
        for r in targets)
    if count:
        logger.info(msg, count, reason)
    return count


def interrupt_all(reason: str = "shutdown", *, resumable: bool = False) -> int:
    """Signal every running async delegation to stop (``/stop``, shutdown). Returns how
    many. The child still emits a completion event (status='interrupted') via the
    normal finalize path. ``resumable`` (gateway shutdown): a restart, not a person, stops
    them, so each child keeps a resumable record (``resumable``)."""
    if resumable:
        from agent.subagents.resumable import note_gateway_shutdown
        note_gateway_shutdown()
    with _records_lock:
        targets = [r for r in _records.values() if r.get("status") in _ACTIVE_STATES]
    # A restart (``resumable``) is not a person's stop: waiting units keep their prior restart handling.
    return _interrupt_records(targets, "interrupt_all", reason, "Interrupted %d async delegation(s) (%s)",
                              settle_waiting=not resumable)


def interrupt_for_session(
    session_key: str = "", origin_ui_session_id: str = "", parent_session_id: str = "", reason: str = "session_end",
) -> int:
    """Signal running async delegations owned by ONE ending session to stop (any
    selector matches, see ``_session_records``). Returns how many."""
    # Cancel pending resumes before reading the live runs. A child that starts during cancellation
    # is already registered, so the interrupt can still reach it.
    from agent.subagents.auto_resume import supersede_for_session
    try:
        supersede_for_session(session_key=session_key, origin_ui_session_id=origin_ui_session_id,
                              parent_session_id=parent_session_id, reason=reason)
    except Exception:  # health: allow BLE001 -- the interrupt itself must still run
        logger.warning("could not cancel automatic resumes for an ending session", exc_info=True)
    targets = _session_records(_ACTIVE_STATES, session_key, origin_ui_session_id, parent_session_id)
    return _interrupt_records(
        targets, "interrupt_for_session", reason, "Interrupted %d async delegation(s) for ending session (%s)")


def refuse_for_session(token: Any, *, session_key: str = "", parent_session_ids=()) -> None:
    """Refuse new dispatches for ONE closing session (any selector matches) until ``allow_for_session``.
    Set before ``interrupt_for_session``: a dispatch registered first is interrupted, a later one refused."""
    fence = {("session_key", session_key)} if session_key else set()
    fence.update(("parent_session_id", parent) for parent in parent_session_ids if parent)
    with _records_lock:
        _unfence(token)
        _refused[token] = frozenset(fence)
        for selector in fence:
            _refused_by.setdefault(selector, set()).add(token)


def refused_for_session(token: Any) -> bool:
    """Whether *token*'s session is closed to new dispatches (``refuse_for_session``, not yet lifted)."""
    with _records_lock:
        return token in _refused


def allow_for_session(token: Any) -> None:
    """Lift ONE session's refusal: a viewer attached again, or the owner retired its live state."""
    with _records_lock:
        _unfence(token)


def _unfence(token: Any) -> None:
    """Drop *token*'s refusal; caller holds ``_records_lock``."""
    for selector in _refused.pop(token, ()):
        tokens = _refused_by[selector]
        tokens.discard(token)
        if not tokens:
            del _refused_by[selector]


def _reset_for_tests() -> None:
    """Test-only: clear all state and tear down the executor + monitor."""
    global _executor, _executor_max_workers, _monitor_thread, _submitted
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False)
        _executor = None
        _executor_max_workers = 0
    with _lanes_lock:
        _lanes.clear()
        _lane_of.clear()
        _submitted = 0
    _monitor_stop.set()
    with _monitor_lock:
        thread, _monitor_thread = _monitor_thread, None
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    with _records_lock:
        _records.clear()
        _refused.clear()
        _refused_by.clear()
    with _orphan_lock:
        _offered.clear()
        _startup_replayed.clear()
        _last_orphan_sweep.clear()
        _reoffered_at.clear()
    with _held_lock:
        _held_copies.clear()
