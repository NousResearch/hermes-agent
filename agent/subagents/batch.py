"""Batch execution + background dispatch for delegate_task: ``delegate_task`` builds a ``_Batch``
(children + origin identity) and hands it to ``_run_batch``, which runs it synchronously or as
detached async units — one per task ``group`` (ungrouped tasks are a unit each), so a finished
review does not wait for the slowest sibling."""

from __future__ import annotations

import contextvars
import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, wait as _cf_wait
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Dict, List, Optional

from hermes_cli.observability.shared_metrics_loop import begin_delegation_run, finish_delegation_unit
from agent.subagents.background import (
    ADMISSION_FAILED, REPORTS_FULL, RETIRING, STOPPED_WAITING, _new_delegation_id, record_unit_child,
    withdrawn_children,
)
from agent.subagents.child_run import (
    _attach_child, _close_child, _detach_child, _fabricated_entry, _register_child, _signal_child_stop,
)
from agent.subagents.config import _get_max_async_children
from agent.subagents.live_log import show_transcript_paths
from agent.subagents.progress import (
    SUBAGENT_FAILURE_STATUSES, _print_completion_line, _quiet, _safe_progress, describe_subagent_failure,
    format_batch_tag,
)
from agent.subagents.registry import _capture_gateway_steer_authority, _forget_queued_subagent
from agent.subagents.results import _finalize_child_results
from agent.subagents.waves import STALLED_NOT_STARTED, WaveGate

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module


@dataclass
class _Batch:
    """One delegate_task call's built children plus everything needed to run them
    and assemble the combined result (shared by the sync path and the background runner)."""

    task_list: list[dict[str, Any]]
    children: list[tuple]
    parent_agent: Any
    creds: dict[str, Any]
    context: Optional[str]
    top_role: str
    max_children: int
    live_deleg_id: Optional[str]
    live_writers: list
    live_paths: list
    origin_wake_sid: str
    origin_ui_session_id: str
    origin_owner_transport: Any
    origin_owner_session_record: Any
    origin_session_history_delivery: bool
    overall_start: float
    # Set on per-group units carved out by ``_dispatch_background``; None for the whole batch / ungrouped units.
    group: Optional[str] = None
    unit_id: Optional[str] = None  # the async registry id this unit runs under (``<call_id>-k`` for split calls)
    live_home: Any = None  # explicit profile home for transcripts/manifest (#91996); None = ambient resolve
    # Result entries of tasks refused before they ran (by their backend, or at admission with the child released):
    # joined into a sync result, listed in a background call's dispatch payload. Units carved for async dispatch
    # never carry them.
    refused: list = field(default_factory=list)
    # The delegation.auto_resume scheduler's continue: refused instead of run inline when it cannot detach (its
    # caller is not a turn, so a joined result would never reach the parent).
    detached_only: bool = False
    # Call-wide rolling window / spend ceiling / fail-fast state (agent.subagents.waves); shared by every unit
    # ``replace()`` carves from this batch. None = the call fits its slots and runs exactly as before.
    waves: Optional[WaveGate] = None
    # Optional dispatch-receipt admission handle; notified once a unit is positively submitted.
    admission: Any = None

    @property
    def unit_key(self) -> tuple:
        """This unit's identity inside the call's wave gate (its fail-fast scope): its task indexes."""
        return tuple(i for i, _, _ in self.children)

    def owner_kwargs(self) -> dict[str, Any]:
        """Steer/stop authority of the originating session, passed to every child run."""
        return {
            "owner_session_id": self.origin_ui_session_id or None, "owner_transport": self.origin_owner_transport,
            "owner_session_record": self.origin_owner_session_record,
        }

    def run_child(self, i: int, task: dict[str, Any], child: Any) -> dict[str, Any]:
        from agent.subagents.spawn import _run_single_child
        return _run_single_child(task_index=i, goal=task["goal"], child=child, parent_agent=self.parent_agent, **self.owner_kwargs())


def _batch_model_label(child_agents: list[Any]) -> Optional[str]:
    """The model every child runs on, ``mixed (see each task)`` when tasks run on different models (per-task
    overrides), None when no child names one."""
    models = list(dict.fromkeys(m for m in (getattr(c, "model", None) for c in child_agents) if isinstance(m, str) and m))
    if len(models) > 1:
        return "mixed (see each task)"
    return models[0] if models else None


def _announce_batch(parent_agent, n_tasks: int, live_deleg_id: Optional[str]) -> None:
    """Announce the batch tag once so interleaved ``[tag n/N]`` lines are attributable."""
    if n_tasks > 1 and live_deleg_id:
        _hdr = f"  🔀 [{format_batch_tag(live_deleg_id, parent_agent)}] delegating {n_tasks} tasks"
        _print_completion_line(parent_agent, getattr(parent_agent, "_delegate_spinner", None), _hdr, console_line=_hdr)

def _capture_origin() -> tuple[str, str, Any, Any, bool]:
    """``(wake_sid, ui_session_id, owner_transport, owner_session_record, session_history_delivery)`` of the
    ORIGINATING session, captured BEFORE building any child: AIAgent construction
    clobbers the HERMES_SESSION_ID ContextVar/os.environ with the subagent's id.  The wake-
    capability flag rides the same request-scoped binding and is captured here for the same
    reason — and fails closed: a binding that never declared it (or a read error) leaves the
    session treated as non-wake-capable (#98619)."""
    from agent.subagents.background import _current_origin_session_id
    _origin_wake_sid = _current_origin_session_id()
    _origin_ui_session_id = ""
    _origin_session_history_delivery = False
    with _quiet(None):
        from gateway.session_context import get_session_env, session_history_delivery_supported
        _origin_ui_session_id = get_session_env("HERMES_UI_SESSION_ID", "")
        _origin_session_history_delivery = session_history_delivery_supported()
    return (_origin_wake_sid, _origin_ui_session_id, *_capture_gateway_steer_authority(_origin_ui_session_id), _origin_session_history_delivery)

def _report_child_done(parent_agent, spinner_ref, entry, tag, task_labels, n_tasks, remaining) -> None:
    """Print one completion line for a finished child and refresh the spinner text. Failed/errored/timed-out children
    say WHY on the same line — a bare ✗ reads as "silently dropped"."""
    idx = entry["task_index"]
    label = task_labels[idx] if idx < len(task_labels) else f"Task {idx}"
    status = entry.get("status", "?")
    _slot = f"{tag} · {idx+1}/{n_tasks}" if tag else f"{idx+1}/{n_tasks}"
    schema_invalid = entry.get("schema_valid") is False and status == "completed"
    icon = "⚠" if schema_invalid else ("✓" if status == "completed" else "✗")
    completion_line = f"{icon} [{_slot}] {label}  ({entry.get('duration_seconds', 0)}s)"
    _err_line = (
        describe_subagent_failure(entry.get("failure_reason"), entry.get("error"), max_chars=120)
        if status in SUBAGENT_FAILURE_STATUSES else "")
    if entry.get("not_started") and isinstance(entry.get("error"), str):  # never ran: say why (waves.py)
        _err_line = entry["error"][:160]
    if schema_invalid:
        _err_line = "output_schema not satisfied — raw text returned (schema_valid=false)"
    if _err_line:
        completion_line += f" — {_err_line}"
    _print_completion_line(parent_agent, spinner_ref, completion_line)
    if spinner_ref and remaining > 0:
        with _quiet("Spinner update_text failed: %s"):
            spinner_ref.update_text(f"🔀 {'[' + tag + '] ' if tag else ''}{remaining} task{'s' if remaining != 1 else ''} remaining")

def _record_finished_child(batch: _Batch, entry: Any, honor_parent_interrupt: bool) -> Optional[str]:
    """Detached (background) unit: durably record a child on the unit's own row the moment it finishes, so an owner
    death before the unit's join — or anywhere before its durable completion write, the whole remaining window for a
    one-child unit — loses only children still running, never finished work (#116000). Best-effort by construction:
    ``record_unit_child`` never raises into the join."""
    if isinstance(entry, dict):
        _stamp_key(batch, entry)  # the durable row and any early failure notice carry it too
    if not honor_parent_interrupt and batch.unit_id and isinstance(entry, dict):
        return record_unit_child(batch.unit_id, entry)
    return None


def _stamp_key(batch: _Batch, entry: dict[str, Any]) -> None:
    """Echo the caller's manifest key on the entry, next to its stable ``task_index``."""
    idx = entry.get("task_index")
    if isinstance(idx, int) and 0 <= idx < len(batch.task_list) and batch.task_list[idx].get("key"):
        entry["key"] = batch.task_list[idx]["key"]


def _waiting_on_resume(entry: dict[str, Any]) -> bool:
    from agent.subagents.auto_resume import waiting_on_resume
    return waiting_on_resume(entry)


def _release_unstarted_child(parent_agent: Any, child: Any, why: str, *, admission_failed: bool = False) -> None:
    """Teardown for a child whose run never started (``_run_single_child``'s finally never runs for it). Its card row
    was announced queued, so it gets the one terminal event a run would have sent, through the child's own relay
    (owner identity stamped) and while it is still attached to its parent."""
    from agent.subagents.resumable import release_unstarted
    _safe_progress(getattr(child, "tool_progress_callback", None), "subagent.complete", preview=why,
                   status="interrupted", summary=why, duration_seconds=0)
    release_unstarted(child, admission_failed=admission_failed)
    _forget_queued_subagent(getattr(child, "_subagent_id", None), child)
    _detach_child(parent_agent, child)
    _close_child(child, "Failed to close a subagent that never started")


def _release_refused_child(batch: _Batch, child: Any, why: str, *, admission_failed: bool = False) -> None:
    """Release a child whose dispatch was refused. The scheduler refunds an automatic continue's refusal against
    its still-claimed row, so a hand-back must not clear that claim first; a recorded stop still ends it."""
    if batch.detached_only and getattr(child, "_delegate_stop_requested", False) is not True:
        child._delegate_claim = None
    _release_unstarted_child(batch.parent_agent, child, why, admission_failed=admission_failed)

def _stopped_pending(child: Any) -> bool:
    """A child stopped (by id, or by its unit's/parent's interrupt) — the stop check both launch gates apply."""
    return (getattr(child, "_delegate_stop_requested", False) is True
            or getattr(child, "_interrupt_requested", False) is True)

def _withdrawn_entry(batch: _Batch, i: int, child: Any) -> dict[str, Any]:
    """The entry of a child a stop cancelled before it started (the same one the wave gate reports)."""
    entry = {**_fabricated_entry(i, "cancelled", STOPPED_WAITING, child), "not_started": True}
    _stamp_key(batch, entry)
    return entry

def _release_pending_child(batch: _Batch, i: int, child: Any) -> None:
    """Teardown of a stopped child that never started, once: the call's wave gate may have claimed it already
    (``WaveGate.abandon``)."""
    if batch.waves is None or batch.waves._claim_release(i):
        _release_unstarted_child(batch.parent_agent, child, STOPPED_WAITING)

def _release_withdrawn_child(unit: _Batch, child: Any) -> None:
    """A stop withdrew ``child`` while its unit still waited in the call's lane: release it now and record its
    cancelled entry on the unit's row (a restart's recovery reports it the same way). The runner skips it."""
    i = next((i for i, _, c in unit.children if c is child), None)
    if i is None:
        return
    _release_pending_child(unit, i, child)
    _record_finished_child(unit, _withdrawn_entry(unit, i, child), False)

def _run_gated(batch: _Batch, gate: Any, honor_parent_interrupt: bool, run: Any, i: int, task: dict[str, Any],
               child: Any) -> dict[str, Any]:
    """``run`` behind the prompt-cache warm-up gate; a child stopped while it waited never starts. A follower waits
    for its leader BEFORE it asks the call's wave gate for a slot (``run`` is the waved start), so followers never
    hold the slots their leaders need, and a leader the wave gate refuses still opens its cohort (``gate.run``'s
    finally). A detached (background) unit ignores the parent's turn interrupt, so only the child's own stop skips it."""
    parent = batch.parent_agent if honor_parent_interrupt else None
    entry = gate.run(child, lambda: run(i, task, child), parent=parent)
    if entry is not None:
        return entry
    if batch.waves is not None:
        # Stopped during the cache wait: the wave gate's own stop check refuses it and releases it exactly once.
        return run(i, task, child)
    why = "Stopped while waiting for the batch's shared prompt cache"
    _release_unstarted_child(batch.parent_agent, child, why)
    return _fabricated_entry(i, "interrupted", why, child)

def _run_waved(batch: _Batch, run: Any, honor_parent_interrupt: bool, i: int, task: dict[str, Any],
               child: Any) -> dict[str, Any]:
    """``run`` once the call's wave gate gives the child a slot (or the entry saying why it never started). The gate
    hands back an unstarted child before it says why, so its teardown waits for the entry's reason."""
    assert batch.waves is not None
    unstarted: list[Any] = []
    entry = batch.waves.run(
        batch.unit_key, i, child, lambda: run(i, task, child),
        parent=batch.parent_agent if honor_parent_interrupt else None,
        release_unstarted=unstarted.append,
    )
    for never_ran in unstarted:
        _release_unstarted_child(batch.parent_agent, never_ran, str(entry.get("error") or "Never started"))
    return entry

def _abandon_unit(unit: _Batch) -> None:
    """The stale monitor force-finalized ``unit``. Children that never got a slot are released now: they may wait in
    the unit's executor queue behind its wedged worker, so no slot gate would ever turn them away."""
    assert unit.waves is not None
    by_index = {i: child for i, _, child in unit.children}
    for i in unit.waves.abandon(unit.unit_key):
        _release_unstarted_child(unit.parent_agent, by_index[i], STALLED_NOT_STARTED)

def _run_children_parallel(batch: _Batch, results: list, *, honor_parent_interrupt: bool,
                           withdrawn: tuple = ()) -> None:
    """Run the batch's children in parallel, appending entries to ``results`` (sorted by task_index on return, one
    completion line printed per child). Polls futures with a short ``wait()`` timeout instead of ``as_completed()``
    so a wedged child cannot block the parent forever after an interrupt; on parent interrupt the still-pending
    children are reported ``interrupted`` and abandoned (they already got the interrupt signal). A child stopped
    while still queued behind the executor's busy workers is cancelled on the next poll (its future never starts),
    not when a worker frees. ``withdrawn``: children a stop released while the unit waited in its lane; never run."""
    # Daemon workers (agent.daemon_pool): the `with` block still joins normally, but if the parent is interrupted
    # while a child is wedged, the abandoned worker must not block interpreter exit.
    from agent.daemon_pool import DaemonThreadPoolExecutor
    parent_agent, n_tasks = batch.parent_agent, len(batch.task_list)
    task_labels = [t["goal"][:40] for t in batch.task_list]
    spinner_ref = getattr(parent_agent, "_delegate_spinner", None)
    _tag = format_batch_tag(batch.live_deleg_id, parent_agent)
    # Fabricated entries for still-pending / raised futures carry the correct _delegate_role.
    _child_by_index = {i: child for (i, _, child) in batch.children}
    n_here = len(batch.children)  # a per-group unit runs a subset; ``n_tasks`` keeps the call-wide ``i/N`` slot

    def _entry_of(future, idx):
        if not future.done():
            return _fabricated_entry(
                idx, "interrupted", "Parent agent interrupted — child did not finish in time", _child_by_index.get(idx),
            )
        try:
            return future.result()
        except Exception as exc:
            return _fabricated_entry(idx, "error", str(exc), _child_by_index.get(idx))

    executor = DaemonThreadPoolExecutor(max_workers=batch.max_children)
    # ``with`` would join every worker on exit, so a child wedged in an
    # uninterruptible call defeats the interrupt fast-path: the poll loop marks
    # it interrupted and returns, then the join hangs forever. Shutdown without
    # waiting on the interrupt path instead (same shape as moa_loop).
    interrupted, futures, cancelled = False, {}, set()

    def _settle(entry):
        results.append(entry)
        # Detached unit: a crash before the join must not lose children that already finished.
        delivery = _record_finished_child(batch, entry, honor_parent_interrupt)
        _report_child_done(parent_agent, spinner_ref, entry, _tag, task_labels, n_tasks, n_here - len(results))
        if (not honor_parent_interrupt and batch.unit_id and entry.get("status") in SUBAGENT_FAILURE_STATUSES
                and delivery != "dropped" and len(results) < n_here and not _waiting_on_resume(entry)
                and (batch.waves is None or batch.waves.trigger_for(batch.unit_key) is None)):
            # Detached unit, a sibling is still running: tell the parent NOW, not when the last one finishes.
            # Non-durable and separate from the unit's final result (which is still delivered once). A child
            # promised an automatic resume is not failed: it reports once, later (auto_resume). A fail-fast
            # group is already cancelling the rest, so its own result is about to land instead.
            with _quiet("task failure notice failed", exc_info=True):
                from agent.subagents.background import push_task_failure_notice
                _i = entry.get("task_index", -1)
                _live = batch.live_paths[_i] if isinstance(_i, int) and 0 <= _i < len(batch.live_paths) else None
                push_task_failure_notice(
                    batch.unit_id, {**entry, **({"live_transcript": _live} if _live else {})}, n_tasks=n_tasks)

    try:
        from agent.subagents.config import _get_prefix_stagger_seconds
        from agent.subagents.prefix_gate import PrefixCacheGate
        skip = {id(c) for c in withdrawn}
        live = [(i, t, c) for i, t, c in batch.children if id(c) not in skip]
        for i, _, child in batch.children:
            if id(child) in skip:  # released and recorded when withdrawn: only its entry joins the result
                results.append(_withdrawn_entry(batch, i, child))
        # Cohorts of the children that run: a withdrawn leader leaves its next member to lead.
        gate = PrefixCacheGate.for_children(live, _get_prefix_stagger_seconds())
        run = batch.run_child
        if batch.waves is not None:
            run = partial(_run_waved, batch, run, honor_parent_interrupt)
        if gate is not None:  # outermost: a cache follower takes no slot while it waits for its leader
            run = partial(_run_gated, batch, gate, honor_parent_interrupt, run)
        futures = {executor.submit(contextvars.copy_context().run, run, i, t, child): i for i, t, child in live}
        pending = set(futures)
        while pending:
            if honor_parent_interrupt and getattr(parent_agent, "_interrupt_requested", False) is True:
                results.extend(_entry_of(f, futures[f]) for f in pending)
                interrupted = True
                break
            for future in [f for f in pending if _stopped_pending(_child_by_index.get(futures[f]))]:
                if not future.cancel():  # its worker already started it: the run's own stop path settles it
                    continue
                # Never started (exactly one of its worker's start and this cancel wins): settle it now.
                pending.discard(future)
                cancelled.add(future)
                idx = futures[future]
                child = _child_by_index.get(idx)
                _release_pending_child(batch, idx, child)
                if gate is not None:
                    gate.never_runs(child)
                _settle(_withdrawn_entry(batch, idx, child))
            if not pending:
                break
            done, pending = _cf_wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                _settle(_entry_of(future, futures[future]))
    finally:
        # Abandoned workers unwind on their own (daemon threads, and the
        # child-run layer already applies the deferred-close transport drain).
        executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
        for future, idx in futures.items() if interrupted else ():
            # Queued behind max_concurrent_children: never started, so never cleaned up (unless a stop already did).
            if future.cancelled() and future not in cancelled:
                _release_unstarted_child(batch.parent_agent, _child_by_index.get(idx), "Parent agent interrupted before this task started")
    results.sort(key=lambda r: r["task_index"])  # match input order

def _execute_and_aggregate(batch: _Batch, *, honor_parent_interrupt: bool = True, withdrawn: tuple = ()) -> dict:
    """Run the batch's built children, join, finalize (hooks + cost rollup), return the combined dict. Shared by the
    sync path and the background runner; a background runner receives a per-group unit (a subset of the call's
    children) so each group JOINS only on itself. Live transcripts are finalized but retained as the full-fidelity
    record (retention pruning happens on future dispatches). ``withdrawn``: children a stop already released while
    the unit waited in its call's lane (never run; a single-child unit is withdrawn whole instead)."""
    from agent.subagents.live_log import update_manifest_statuses
    if batch.live_paths and not show_transcript_paths():
        # Suppress paths for early notices and final results, retaining the host writers.
        batch = replace(batch, live_paths=[])
    results: list = []
    if batch.waves is not None and batch.refused:  # one result message: every refusal is in this group
        batch.waves.seed_refused(batch.unit_key, batch.refused)
    if len(batch.children) == 1:
        run_one = batch.run_child if batch.waves is None else partial(_run_waved, batch, batch.run_child,
                                                                        honor_parent_interrupt)
        results.append(run_one(*batch.children[0]))
        # A one-child unit has no join to wait on, but everything after the child returns — host-owned finalize,
        # transcript, manifest, then the durable write — is still owner-lifetime: record before any of it (#116000).
        _record_finished_child(batch, results[-1], honor_parent_interrupt)
    else:
        _run_children_parallel(batch, results, honor_parent_interrupt=honor_parent_interrupt, withdrawn=withdrawn)

    children_by_index = {i: child for i, _, child in batch.children}
    for entry in results:
        sid = getattr(children_by_index.get(entry.get("task_index")), "_subagent_id", None)
        if isinstance(sid, str) and sid:
            entry["subagent_id"] = sid
    _finalize_child_results(results, batch.task_list, batch.children, batch.parent_agent)
    total_duration = round(time.monotonic() - batch.overall_start, 2)
    for entry in results:
        _idx = entry.get("task_index", -1)
        if isinstance(_idx, int) and 0 <= _idx < len(batch.live_writers) and batch.live_writers[_idx] is not None:
            with _quiet("Live transcript finalize failed", exc_info=True):
                batch.live_writers[_idx].finalize(entry)
            if _idx < len(batch.live_paths):
                entry["live_transcript"] = batch.live_paths[_idx]
    if batch.refused:
        results.extend(batch.refused)
        results.sort(key=lambda r: r["task_index"])
    for entry in results:  # each outcome carries the caller's manifest key (interrupt-abandoned entries too)
        _stamp_key(batch, entry)
    if any(writer is not None for writer in batch.live_writers):  # else the directory is another call's
        update_manifest_statuses(batch.live_deleg_id, results, home=batch.live_home)
    finish_delegation_unit(batch.task_list, results, background=not honor_parent_interrupt)

    combined: dict[str, Any] = {"results": results, "total_duration_seconds": total_duration}
    # The desktop delegate card joins live subagent state by this id; without it
    # a repeated goal string lets an older card claim this call's children (#136532).
    if batch.live_deleg_id:
        combined["delegation_id"] = batch.live_deleg_id
    # Runtime truth about children's background processes, as prose the parent can't miss inside the JSON.
    from agent.completion_notices.rendering import _process_accounting_lines
    process_notes = [line for entry in results for line in _process_accounting_lines(entry)]
    if process_notes:
        combined["process_notes"] = process_notes
    unit_paths = [batch.live_paths[i] for (i, _, _) in batch.children if i < len(batch.live_paths)]
    if unit_paths:
        combined["live_transcripts"] = unit_paths
    if batch.group is not None:
        combined["group"] = batch.group
    trigger = batch.waves.trigger_for(batch.unit_key) if batch.waves is not None else None
    if trigger is not None:
        combined["fail_fast"] = trigger
    return combined

def _never_started_unit(batch: _Batch, why: str, status: str = "error") -> dict:
    """A detached unit handed out whose runner never ran: its children get the unstarted teardown, and each task a
    keyed, not-started entry so the unit's completion still reports it. *status*: ``error`` when its scheduler
    refused the delayed start, ``cancelled`` when a stop withdrew it while it waited for a slot."""
    from agent.subagents.live_log import update_manifest_statuses
    results = []
    withdrawn = {id(c) for c in withdrawn_children(batch.unit_id)}  # released when a stop withdrew them
    for i, _, child in batch.children:
        if id(child) in withdrawn:
            results.append(_withdrawn_entry(batch, i, child))
            continue
        _release_unstarted_child(batch.parent_agent, child, why)
        entry = {**_fabricated_entry(i, status, why, child), "not_started": True}
        _stamp_key(batch, entry)
        results.append(entry)
    with _quiet("Manifest update for a never-started unit failed", exc_info=True):
        update_manifest_statuses(batch.live_deleg_id, results, home=batch.live_home)
    finish_delegation_unit(batch.task_list, results, background=True)
    combined: dict[str, Any] = {"results": results, "error": why,
                                "total_duration_seconds": round(time.monotonic() - batch.overall_start, 2)}
    if batch.live_deleg_id:
        combined["delegation_id"] = batch.live_deleg_id
    if batch.group is not None:
        combined["group"] = batch.group
    return combined

_SYNC_FALLBACK_NOTES = {
    "no_async": (
        "Background delegation is not available in this session — it cannot "
        "receive a detached subagent result after the turn ends (a "
        "finite chat using -Q, --oneshot, or non-TTY stdio, `hermes -z`, a /bg background task, a cron "
        "job, a Kanban worker, or a stateless HTTP endpoint). The subagent(s) ran SYNCHRONOUSLY and the result is included above."
    ),
    RETIRING: "The backend is retiring, so the subagent(s) ran SYNCHRONOUSLY instead of in the background.",
    "at_capacity": (
        "The background delegation pool was at capacity (delegation.max_concurrent_children), so the subagent(s) ran "
        "SYNCHRONOUSLY and the result is included above. Raise "
        "delegation.max_concurrent_children in config.yaml to allow more concurrent background delegations."
    ),
    REPORTS_FULL: (
        "This profile has reached its limit for outstanding background reports, including work still running "
        "in other chats. The subagent(s) ran SYNCHRONOUSLY and the result is included above. Delivering those "
        "reports frees slots; delegation.max_concurrent_children does not change this limit."
    ),
}

def _run_sync_with_note(batch: _Batch, reason: str) -> str:
    """Inline fallback: run the batch now and explain why it was not detached."""
    result = _execute_and_aggregate(batch)
    if isinstance(result, dict):
        result["note"] = _SYNC_FALLBACK_NOTES[reason]
    return json.dumps(result, ensure_ascii=False)

def _resolve_async_wake_sid(
    origin_wake_sid: str, origin_session_history_delivery: bool = False, oneshot_session: bool = False,
) -> Optional[str]:
    """Detached result target: empty for push, a resumable API id, or None for inline.

    API completion only persists a row; this does not authorize a model wake. The
    continuation must read that row, not an authoritative caller-owned snapshot.
    *oneshot_session*: the parent's tools[] froze the one-shot ``delegate_task`` ("joined in this call", no
    list/steer/stop) for the whole session, so a later interactive turn (``chat -q`` then ``--resume``) joins too."""
    from gateway.session_context import get_session_env

    # Finite consumers need the result in this tool round. Owner admission scope
    # wins over legacy standalone launch markers, without changing terminal delivery.
    from gateway.session_finite import finite_turn_required
    finite = finite_turn_required()
    if oneshot_session or finite is True or (finite is None and get_session_env("HERMES_SINGLE_QUERY_SESSION") == "1"):
        return None

    try:
        # Finite sessions cannot route a detached subagent result back to the agent after their turn/process
        # ends. This includes stateless HTTP requests (#10760) and one-shot Kanban workers (#63169). Fall
        # back to SYNCHRONOUS execution so the result returns in this same turn instead of handing out a
        # handle with no durable consumer. Mirrors the pool-at-capacity inline fallback below.
        from gateway.session_context import async_delivery_supported
        if async_delivery_supported():
            return ""
    except Exception:
        return ""
    if origin_wake_sid and origin_session_history_delivery:
        logger.info(
            "delegate_task: session %s resumes server history — detached result will be persisted "
            "for the next client turn (no model wake).", origin_wake_sid,
        )
        return origin_wake_sid
    if origin_wake_sid:
        logger.info(
            "delegate_task: session %s has no declared server-history consumer — running the batch "
            "synchronously so the result returns in this turn.", origin_wake_sid,
        )
    return None

def _resolve_async_session_key(parent_agent: Any, origin_ui_session_id: str) -> tuple[str, str]:
    """``(session_key, origin_ui_session_id)`` the async registry routes completions by.

    Desktop/TUI: the routable key is the durable AIAgent.session_id — compression can rotate it mid-turn before the
    TUI-side dict is re-anchored, and a stale approval-context key would orphan the completion. Gateway chats keep the
    platform conversation key (agent:main:...). The CLI has no bound approval contextvar and no HERMES_SESSION_KEY, so
    the key resolves empty; its drain is a positive-ownership filter on the durable session_id (empty would fail
    closed), so stamp the parent's durable id.
    """
    from approval.context import get_current_session_key
    session_key = get_current_session_key(default="")
    agent_session_id = str(getattr(parent_agent, "session_id", "") or "")
    with _quiet(None):
        from gateway.session_context import get_session_env
        source = get_session_env("HERMES_SESSION_SOURCE", "")
        # Refresh from the task-local source when available, else retain the
        # immutable value captured before child construction.
        origin_ui_session_id = get_session_env("HERMES_UI_SESSION_ID", "") or origin_ui_session_id
        if source == "tui" and agent_session_id:
            session_key = agent_session_id
    return session_key or agent_session_id, origin_ui_session_id

def _batch_progress_token(children: list[tuple[int, Any]]) -> tuple:
    """Progress token for the async registry's stale monitor AND its public ``children_activity``: one
    (api_call_count, current_tool, last_activity_ts, task_index) per ``(task_index, child)`` holding a worker, so a
    changed worker set is progress and /agents labels each row with its own task (never a wrapper tuple).
    last_activity_ts ticks on streamed chunks, tool transitions and API-call start/completion,
    so a child streaming a long response counts as alive; a fully frozen token past the threshold means the batch
    is wedged. ``in_tool`` is True while ANY child is inside a tool so slow tools get the higher ceiling (mirrors
    the sync heartbeat)."""
    # Progress token for the async registry's stale monitor: the combined (api_call_count, current_tool,
    # last_activity_ts) of every child. last_activity_ts is ticked by _touch_activity on every streamed
    # chunk ("receiving stream response"), every tool transition, and every API-call start/completion — so a
    # child streaming a long response is alive even though api_call_count only advances when the call
    # completes (same liveness signal as the compaction inactivity budget, PR #71508).
    parts = []
    in_tool = False
    for i, c in children:
        try:
            summary = c.get_activity_summary()
            tool = summary.get("current_tool")
            parts.append((summary.get("api_call_count", 0), tool, summary.get("last_activity_ts"), i))
            in_tool = in_tool or bool(tool)
        except Exception:
            parts.append(None)
    return tuple(parts), in_tool

_BACKGROUND_NOTES = {
    "one": (
        "Subagent is running in the background; its full result re-enters the conversation as a new message when it "
        "finishes. Results are delivered only after you END YOUR TURN: do anything that does not depend on it, then "
        "stop with a one-line status. Do not poll its transcript or artifacts to wait for it."
    ),
    "many": (
        "{n} subagents are running in parallel in the background as {k} completion unit(s); each unit's results "
        "re-enter the conversation as their own new message when THAT unit finishes. Results are delivered only "
        "after you END YOUR TURN: do anything that does not depend on them, then stop with a one-line status. Do not "
        "poll transcripts or artifacts to wait for them."
    ),
    "control_hint": (
        "While a child runs you can orchestrate it live with this same tool: delegate_task(action='list') to see live "
        "children, action='steer' with subagent_id + message to redirect one, action='stop' with subagent_id to end "
        "one early."
    ),
    "queued": (
        "At most {limit} of these run at once; the rest wait for a free slot. Start order is not guaranteed (tasks "
        "of different groups can start out of task order); each unit's results are listed in task order."
    ),
    "live_transcripts_hint": (
        "Each subagent streams a human-readable transcript of its operations to the file listed above (append-only, "
        "one per task). Read or `tail -f` these paths at any time to watch a child work while it runs."
    ),
}

def _dispatched_payload(batch: _Batch, units: list[tuple[_Batch, str]]) -> dict:
    goals = [t["goal"] for t in batch.task_list]
    dispatched_indexes = {i for unit, _ in units for (i, _, _) in unit.children}
    running = [entry for entry in batch.children if entry[0] in dispatched_indexes]
    n = len(running)
    payload = {
        "status": "dispatched", "mode": "background", "count": n,
        "delegation_id": batch.live_deleg_id or units[0][1], "goals": goals,
        "note": _BACKGROUND_NOTES["one"] if n == 1 else _BACKGROUND_NOTES["many"].format(n=n, k=len(units)),
    }
    if len(units) > 1 or n < len(batch.children):
        payload["units"] = [
            {"delegation_id": uid, "group": unit.group, "task_indexes": [i for (i, _, _) in unit.children]}
            for unit, uid in units
        ]
    sids = [getattr(c, "_subagent_id", None) for (_, _, c) in running]
    if any(isinstance(s, str) and s for s in sids):
        payload["subagent_ids"] = sids
        payload["control_hint"] = _BACKGROUND_NOTES["control_hint"]
    if batch.refused:
        payload["refused"] = batch.refused
    if batch.waves is not None and batch.waves.queues:
        payload["max_running"] = batch.waves.limit
        payload["queue_note"] = _BACKGROUND_NOTES["queued"].format(limit=batch.waves.limit)
    if batch.live_paths and show_transcript_paths():
        payload["live_transcripts"] = list(batch.live_paths)
        payload["live_transcripts_hint"] = _BACKGROUND_NOTES["live_transcripts_hint"]
    return payload

def _units_of(batch: _Batch) -> list[_Batch]:
    """Partition the call's children into async units: one per distinct task ``group`` (first-appearance order) and
    one per ungrouped task. Each unit is a ``_Batch`` sharing the call's task_list/transcripts but owning a subset of
    ``children``, so a unit joins only on itself and its completion re-enters the conversation on its own.

    Off by default (``delegation.independent_completions``): the whole call is ONE unit and returns as one message.
    A per-task flurry of completions (one new turn each) fragmented orchestrators that had no plan for it."""
    from agent.subagents.config import _get_independent_completions
    if not _get_independent_completions():
        return [batch]
    members: dict[Any, list[tuple]] = {}
    for i, t, c in batch.children:
        g = _task_group(t)
        members.setdefault(("g", g) if g is not None else ("i", i), []).append((i, t, c))
    return [replace(batch, children=ch, group=(key[1] if key[0] == "g" else None)) for key, ch in members.items()]

def _task_group(task: dict[str, Any]) -> Optional[str]:
    """The delivery group a task names, or None (an ungrouped task is a unit of its own)."""
    g = task.get("group")
    return str(g) if g not in (None, "") else None

def _unit_fields(unit: _Batch, unit_id: Optional[str], call_task_indexes: Optional[list[int]] = None) -> dict:
    child_agents = [c for (_, _, c) in unit.children]
    def _progress():
        if unit.waves is None or not unit.waves.queues:
            return _batch_progress_token([(i, c) for (i, _, c) in unit.children])
        active = unit.waves.progress_workers(unit.unit_key)
        if active is None:
            return None, False  # no worker has a slot; no idle clock yet
        return _batch_progress_token(list(active))

    def _interrupt():
        for c in child_agents:
            _signal_child_stop(c, "Async delegation cancelled")

    abandon_context = contextvars.copy_context() if unit.waves is not None else None
    return dict(
        # creds["model"] is None when delegation.model is blank (children inherit) or tasks took different routes
        # (per-task model overrides): report what the children run on; each task's own line names a mixed batch's.
        model=unit.creds["model"] or _batch_model_label(child_agents),
        interrupt_fn=_interrupt, delegation_id=unit_id,
        never_started=partial(_never_started_unit, unit),  # a waited start the scheduler refused
        # Bound to the dispatcher's context: a released child hands its durable claim back to this profile's store.
        abandon_fn=(lambda: abandon_context.run(_abandon_unit, unit)) if abandon_context is not None else None,
        # A call queued behind its window holds no more worker threads than it can run children; ungated calls
        # never have more units than children that may run at once.
        unit_limit=unit.waves.limit if unit.waves is not None else None,
        task_indexes=[i for (i, _, _) in unit.children] if len(unit.children) < len(unit.task_list) else None,
        call_task_indexes=call_task_indexes,
        # Persist locators before starting workers; live_paths omits failed writers and can be compressed.
        task_transcripts={str(i): str(unit.live_writers[i].path) for i, _, _ in unit.children
                          if i < len(unit.live_writers) and unit.live_writers[i] is not None
                          and unit.live_writers[i].path is not None},
        task_keys={str(i): t["key"] for i, t, _ in unit.children if t.get("key")},
        progress_fn=_progress, children=tuple(child_agents),
        # A stop withdrew one child while the unit waits in the call's lane (``settle_stopped_waiting``).
        release_child=partial(_release_withdrawn_child, unit),
    )


def _run_registered_unit(unit: _Batch) -> dict:
    # Its durable record names the ledger row recovery reports on. Stamped only once the registered unit runs, so
    # a unit that falls back inline never names (or promises a resume through) a row that was withdrawn.
    for _, _, child in unit.children:
        child._delegation_unit_id = unit.unit_id
    # The lane started the unit, so no stop withdraws another child: take the ones withdrawn while it waited.
    return _execute_and_aggregate(unit, honor_parent_interrupt=False, withdrawn=withdrawn_children(unit.unit_id))

def _restore_parent_cancellation(unit: _Batch) -> None:
    """Rejected children stay owned by the parent: re-attach them (``_attach_child`` replays a stop that
    arrived while async admission had them detached)."""
    for _, _, child in unit.children:
        _attach_child(unit.parent_agent, child)

def _dispatch_background(batch: _Batch) -> str:
    """Dispatch the call as independent async units (see ``_units_of``) and return the tool result JSON. Every unit
    of one call shares ONE pool slot (``slot_key``), so grouping never changes capacity accounting. Falls back to
    running synchronously (with an explanatory ``note``) when the session cannot receive detached completions or the
    async pool is at capacity."""
    wake_sid = _resolve_async_wake_sid(
        batch.origin_wake_sid, batch.origin_session_history_delivery,
        oneshot_session=getattr(batch.parent_agent, "_oneshot_session", None) is True,  # agent_is_oneshot's pin
    )
    if wake_sid is None:  # (a detached-only continue checked this before building its child)
        logger.info("delegate_task: async delivery unsupported on this session runtime; running the batch synchronously instead.")
        return _run_sync_with_note(batch, "no_async")

    parent_agent = batch.parent_agent
    session_key, origin_ui_session_id = _resolve_async_session_key(parent_agent, batch.origin_ui_session_id)
    routing = dict(
        session_key=session_key, origin_ui_session_id=origin_ui_session_id, origin_session_id=wake_sid,
        parent_session_id=getattr(parent_agent, "session_id", None), max_async_children=_get_max_async_children(),
    )

    carved = _units_of(batch)
    if batch.waves is not None and batch.refused:
        # Refusals return in the dispatch handle, not a unit's message, so each one fails the unit of its own task
        # group (the whole call when it is not split) before any unit is admitted.
        for unit in carved:
            batch.waves.seed_refused(unit.unit_key, [
                r for r in batch.refused if unit is batch
                or (unit.group is not None and _task_group(batch.task_list[r["task_index"]]) == unit.group)])
    units = [replace(unit, refused=[]) for unit in carved]
    # The tasks the call's units run, apart from the refused ones: the durable outcome read waits for these.
    expected = sorted(i for unit in units for (i, _, _) in unit.children)
    call_task_indexes = expected if len(expected) < len(batch.task_list) else None
    for k, unit in enumerate(units):
        # One unit keeps the live-transcript directory's id so the returned delegation_id matches
        # cache/delegation/live/<id>/; several units suffix it (-1, -2, ...) and the call keeps the bare id.
        unit_id = batch.live_deleg_id if len(units) == 1 else (f"{batch.live_deleg_id}-{k + 1}" if batch.live_deleg_id else None)
        unit.unit_id = unit_id or _new_delegation_id()

    from agent.subagents.background import registered_batch
    # Call-wide goals: completion formatting indexes them by task_index.
    call = dict(goals=[task["goal"] for task in batch.task_list], context=batch.context,
                toolsets=None,  # metadata for the completion block only; subagents inherit the parent's toolsets
                role=batch.top_role, slot_key=units[0].unit_id, **routing)
    fields = {unit.unit_id: _unit_fields(unit, unit.unit_id, call_task_indexes) for unit in units}
    dispatched: list[tuple[_Batch, str]] = []
    inline_results: list[dict] = []
    unwithdrawn: list[str] = []
    start = 0
    while start < len(units):
        # Registration publishes the whole round as running, so a turn stop from then on must miss its children;
        # a refused unit reattaches them all (``_submit_units``).
        for unit in units[start:]:
            for _, _, child in unit.children:
                _detach_child(parent_agent, child)
        with registered_batch([fields[unit.unit_id] for unit in units[start:]], unwithdrawn=unwithdrawn,
                              **call) as registration:
            sent, fallback, refusal = _submit_units(batch, units, start, partial(_hand_off, call, fields, registration))
        # The registration is closed: unsubmitted units are withdrawn and the retirement fence is free again.
        if refusal is not None:
            return _refused_call(batch, units, refusal)
        dispatched.extend(sent)
        if fallback is None:
            break
        # Later units are still attached to the parent, so a stop during this inline run reaches them as well;
        # they register again only once it ends.
        inline_results.extend(_run_inline_unit(batch, units[fallback], call_task_indexes, routing))
        start = fallback + 1
        if unwithdrawn:
            # A later unit may still hold its row, so a new registration round would refuse it: run the rest inline.
            logger.warning("delegate_task: could not withdraw unit(s) %s; running the remaining %d unit(s) inline.",
                           ", ".join(unwithdrawn), len(units) - start)
            for unit in units[start:]:
                inline_results.extend(_run_inline_unit(batch, unit, call_task_indexes, routing,
                                                       record=unit.unit_id not in unwithdrawn))
            break
    payload = _dispatched_payload(batch, dispatched)
    if inline_results:
        payload["inline_results"] = inline_results
    return json.dumps(payload, ensure_ascii=False)

def _run_inline_unit(batch: _Batch, unit: _Batch, call_task_indexes: Optional[list[int]], routing: dict, *,
                     record: bool = True) -> list:
    """Run a unit of an admitted call inline (its registration was refused or withdrawn) and, unless its row may still
    remain (*record* False), record it so the call's durable outcomes stay whole."""
    started = time.time()
    results = _execute_and_aggregate(unit)["results"]
    if record:
        _record_inline_unit(batch, unit, results, call_task_indexes, routing, started)
    return results


def _record_inline_unit(batch: _Batch, unit: _Batch, results: list, call_task_indexes: Optional[list[int]],
                        routing: dict, started: float) -> None:
    """A unit that ran inline still belongs to the call's durable outcomes; without its row the call reads as
    truncated and its finished siblings drop out after a reload."""
    from agent.subagents.background import persist_inline_unit
    assert unit.unit_id is not None  # assigned before dispatch, including the inline fallback
    persist_inline_unit(
        delegation_id=unit.unit_id, goals=[t["goal"] for t in batch.task_list],
        task_indexes=[i for (i, _, _) in unit.children], call_task_indexes=call_task_indexes, results=results,
        session_key=routing["session_key"], origin_ui_session_id=routing["origin_ui_session_id"],
        origin_session_id=routing["origin_session_id"], parent_session_id=routing["parent_session_id"],
        dispatched_at=started)

def _hand_off(call: dict, fields: dict, registration, unit: _Batch) -> dict:
    """Hand ONE registered unit to the async registry; the runner joins on that unit's children only."""
    from agent.subagents.background import dispatch_async_delegation_batch
    return dispatch_async_delegation_batch(**call, **fields[unit.unit_id], runner=partial(_run_registered_unit, unit),
                                           registration=registration)


def _submit_units(batch: _Batch, units: list[_Batch], start: int,
                  hand_off) -> tuple[list[tuple[_Batch, str]], Optional[int], Optional[dict]]:
    """Submit the registered units from ``start``: ``(dispatched, fallback, refusal)``. ``refusal`` is the first
    unit's, when nothing of the call was dispatched; ``fallback`` indexes a later unit that was refused (a scheduler
    failure or, in a later registration round, a full pool, a retiring backend or a closed session), which the caller
    runs inline once this registration closed, before the units after it are offered."""
    dispatched: list[tuple[_Batch, str]] = []
    if len(units) > 1 and batch.admission is not None:
        try:
            batch.admission.note_split_batch()
        except Exception as exc:
            _refuse_unlaunched(batch, units[start:], str(exc), completed=(start == 0))
            raise
    for k in range(start, len(units)):
        unit = units[k]
        dispatch = hand_off(unit)
        if dispatch.get("status") == "dispatched":
            if batch.admission is not None:
                try:
                    batch.admission.note_submitted(partial=(k + 1 < len(units)))
                except Exception as exc:
                    if k + 1 < len(units):
                        _refuse_unlaunched(batch, units[k + 1:], str(exc), completed=False)
                    raise
            dispatched.append((unit, dispatch["delegation_id"]))
            continue
        # This unit and every one after it stay with the parent: reattaching replays a stop that arrived
        # while they were detached, before any of them runs inline.
        for pending in units[k:]:
            _restore_parent_cancellation(pending)
        if k == 0:
            return [], None, dispatch
        if dispatch.get("reason") == ADMISSION_FAILED:
            _refuse_unlaunched(batch, units[k:], dispatch["error"], completed=False)
            return dispatched, None, None
        # A later unit of an admitted call shares its slot, so only a scheduler failure refuses it, or, in a later
        # registration round, a full pool (the slot's first unit finished during an inline run), a retiring backend
        # or a closed session: it runs inline so no task is silently dropped.
        logger.warning("delegate_task: unit %d/%d not accepted (%s); running it inline.", k + 1, len(units), dispatch.get("error"))
        return dispatched, k, None
    return dispatched, None, None


def _refused_call(batch: _Batch, units: list[_Batch], refusal: dict) -> str:
    """Tool result for a call whose first unit was refused, so nothing of it was dispatched."""
    if refusal.get("reason") == ADMISSION_FAILED:
        from tools.registry import tool_error
        error = refusal["error"]
        _refuse_unlaunched(batch, units, error, completed=True)
        return tool_error(error, status="rejected", reason=ADMISSION_FAILED,
                          **({} if batch.detached_only else {"refused": batch.refused}))
    reason = refusal.get("reason")
    error = refusal.get("error", "rejected")
    if batch.detached_only:
        # Only a full pool is "at capacity": a retiring backend and a full report ledger say why themselves.
        return _refuse_detached_only(batch, error if reason in (RETIRING, REPORTS_FULL) else f"the background pool is at capacity ({error})")
    if reason == RETIRING:
        logger.info("delegate_task: backend is retiring; running the whole batch synchronously instead.")
        return _run_sync_with_note(batch, RETIRING)
    # A full report ledger (``reports_full``) is not the pool: its note must not advise a bigger pool.
    note = REPORTS_FULL if reason == REPORTS_FULL else "at_capacity"
    logger.info("delegate_task: async dispatch refused (%s: %s); running the whole batch synchronously instead.", note, error)
    return _run_sync_with_note(batch, note)

def _settle_refused_transcripts(refused: list[dict[str, Any]], live_deleg_id: Optional[str], live_writers: list,
                                live_home: Any, *, completed: bool = False) -> None:
    from agent.subagents.live_log import update_manifest_statuses
    for entry in refused:
        index = entry["task_index"]
        if index < len(live_writers) and live_writers[index] is not None:
            with _quiet("Live transcript finalize failed", exc_info=True):
                live_writers[index].finalize(entry)
    if any(writer is not None for writer in live_writers):  # else the directory is another call's
        update_manifest_statuses(live_deleg_id, refused, home=live_home, completed=completed)


def _refuse_unlaunched(batch: _Batch, units: list[_Batch], error: str, *, completed: bool) -> None:
    entries: list[dict[str, Any]] = []
    for unit in units:
        for i, _, child in unit.children:
            entry = _fabricated_entry(i, "error", error, child)
            entry.pop("_child_role", None)
            entry["reason"] = ADMISSION_FAILED
            entries.append(entry)
            _release_refused_child(batch, child, error, admission_failed=True)
    _settle_refused_transcripts(entries, batch.live_deleg_id, batch.live_writers, batch.live_home, completed=completed)
    finish_delegation_unit(batch.task_list, entries, background=True)
    batch.refused = sorted([*batch.refused, *entries], key=lambda r: r["task_index"])

def _refuse_detached_only(batch: _Batch, why: str) -> str:
    """A detached-only batch that cannot detach: nothing ran, its children are released."""
    from tools.registry import tool_error
    for _, _, child in batch.children:
        _release_refused_child(batch, child, why)
    return tool_error(f"Not continued: {why}.")


def _register_queued(batch: _Batch) -> None:
    """Register every built child as ``queued`` before any runner exists, so the ``subagent_ids`` a detached handle
    returns (and list/stop, TUI included) reach a child still waiting for its slot. Its run re-registers it as
    running; a child that never starts is dropped by ``_release_unstarted_child``."""
    for i, task, child in batch.children:
        with _quiet("Could not register queued subagent %d", i):
            _register_child(child, batch.parent_agent, task["goal"], status="queued", task_index=i, **batch.owner_kwargs())


def _run_batch(batch: _Batch, background: bool) -> str:
    """Tool result JSON: a dispatch handle (background) or the joined combined results."""
    from tools.delegate_task_tool import session_joins_delegation
    # Every unit of this call shares task_list, so its last joined unit emits the call's one row.
    begin_delegation_run(
        batch.task_list, subagents=len(batch.children), depth=getattr(batch.parent_agent, "_delegate_depth", 0) + 1,
    )
    _register_queued(batch)
    try:
        if batch.detached_only or (background and not session_joins_delegation(batch.parent_agent)):
            return _dispatch_background(batch)
        return json.dumps(_execute_and_aggregate(batch), ensure_ascii=False)
    except BaseException:
        _release_unlaunched_children(batch)
        raise


def _release_unlaunched_children(batch: _Batch) -> None:
    """The launch itself raised (no thread, a failed unit preparation): release every child still listed queued that
    no runner took, matched by object identity, so the live list never keeps tasks that will not run. A child handed to
    a background runner or already started re-registered itself (running) or released itself."""
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    for _, _, child in batch.children:
        sid = getattr(child, "_subagent_id", None)
        with _active_subagents_lock:
            record = _active_subagents.get(sid) if isinstance(sid, str) else None
            queued = (record is not None and record.get("agent") is child and record.get("status") == "queued"
                      and not record.get("start_claimed") and not _handed_off(child))
        if queued:
            with _quiet("Could not release a subagent whose launch failed", exc_info=True):
                _release_unstarted_child(batch.parent_agent, child, "The delegation could not be launched")


def _handed_off(child: Any) -> bool:
    """True while a live background unit owns *child* (its runner will start or release it)."""
    from agent.subagents.background import _LIVE_STATES, _records, _records_lock
    with _records_lock:
        return any(r.get("status") in _LIVE_STATES and any(c is child for c in r.get("_children") or ())
                   for r in _records.values())
