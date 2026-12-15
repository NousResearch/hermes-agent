"""Running ONE pre-built child agent: heartbeat, registry entry, workspace seeding,
timeout/failure handling, result-entry assembly and cleanup (``_ChildRun``)."""

from __future__ import annotations

import logging
import contextvars
import json
import os
import threading
import time
from agent.subagents.redaction import redact_child_result, redact_child_text
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, Dict, List, Optional
from agent.compression_marker import elide
from agent.interrupt_compat import request_hard_interrupt
from agent.session_activity import format_iteration_progress
from dataclasses import dataclass, field
from tools.builtin.files import state as file_state
from agent.memory_provider import spawn_context_thread
from agent.subagents.config import _get_child_timeout, _get_subagent_approval_callback, _get_worktree_isolation
from agent.subagents.progress import _quiet, _resolve_workspace_hint, _safe_progress
from agent.subagents.registry import (
    _capture_gateway_steer_authority, _close_subagent_steering, _mark_subagent_resumable, _register_subagent,
    _unregister_subagent, hold_for_worker_exit, stop_requested_at_of, tool_workers_running,
)
from agent.subagents.results import (
    _extract_output_tail, _looks_like_error_output, _stringify_tool_content, _summarize_tool_arguments,
)
from tools.terminal_tool import set_approval_callback
from tools.connectors import is_connector_name
from tools.deferral import normalize_tool_call_entries
from tools.tool_search_catalog import TOOL_CALL_NAME

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

_HEARTBEAT_INTERVAL = 30  # seconds between parent activity heartbeats during delegation
# Stale-heartbeat thresholds (cycles of _HEARTBEAT_INTERVAL with no progress). Progress = iteration, current_tool OR
# last_activity_ts advancing; an in-flight model wait refreshes last_activity_ts, so slow models are not "idle". Idle
# stays tight so a truly wedged child doesn't mask the gateway timeout; in-tool is much higher so legitimately long
# tools can finish.
_HEARTBEAT_STALE_CYCLES_IDLE = 15  # 450s idle between turns → stale
_HEARTBEAT_STALE_CYCLES_IN_TOOL = 40  # 1200s stuck on same tool → stale
# After the stale verdict ends the wait, keep polling the worker this long for its real
# result (#113222): a child that already wrote its final answer often finishes unwinding a
# moment later, and that recorded result must be collected instead of a synthesized timeout.
_STALE_RESULT_GRACE_SECONDS = 2.0

def _reserve_child_transcript(child: Any) -> None:
    """Make a queued child readable without completing its first-turn persistence."""
    from agent.runtime_session_store import RuntimeSessionStore

    db = child._session_db
    if db is None or child._persist_disabled or isinstance(db, RuntimeSessionStore):
        # Managed workers already have an owner-reserved row. Persistence-disabled
        # children retain their existing no-transcript behavior.
        return
    try:
        # Only the lineage marker: every marker-keyed reader (pickers, resume tip
        # walk, FTS, cascade delete) must see a subagent, not a continuation, from
        # the moment its id is published. The first turn merges the rest of the
        # constructor config in (``AIAgent._ensure_db_session``); the prompt stays unset.
        parent_sid = child._parent_session_id
        from persistence.conversation.sessions import NewSession
        child.persistence.sessions.create(NewSession(
            session_id=child.session_id, source="subagent", parent_session_id=parent_sid,
            model_config={"_delegate_from": parent_sid} if parent_sid else None))
        child._session_db_reserved = True
    except BaseException:
        # Ownership has transferred, but the child is not attached or published yet.
        child.close()
        raise


def _num(value: Any, default: int = 0) -> int:
    """int() for counters that may be mocks/None on test doubles."""
    return int(value) if isinstance(value, (int, float)) else default

def _str_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None

def _tier_in_effect(child: Any) -> Any:
    """The child's speed tier: its own (a route's tier), else the one its request settings carry (an inherited
    ``service_tier: priority`` or ``speed: fast``, top level or in ``extra_body``)."""
    if getattr(child, "service_tier", None):
        return child.service_tier
    overrides = getattr(child, "request_overrides", None)
    overrides = overrides if isinstance(overrides, dict) else {}
    raw_extra = overrides.get("extra_body")
    extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
    for scope in (overrides, extra):
        if scope.get("service_tier"):
            return scope["service_tier"]
        if scope.get("speed") == "fast":
            return "priority"
    return None


def _route_report(child: Any) -> Optional[dict[str, Any]]:
    """What a backend-routed child actually ran on: its backend and label plus the provider, model, reasoning effort
    (None = the provider's default) and speed tier read off the child when its result is assembled, so a fallback
    provider that took over shows (``fallback_activated``). None for the default backend's unlabelled route."""
    route = getattr(child, "_delegate_route", None)
    if not isinstance(route, dict):
        return None
    from agent.fast_mode import service_tier_word
    reasoning = getattr(child, "reasoning_config", None)
    effort = None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort") if reasoning.get("enabled", True) else "none"
    return {**route, "provider": _str_or_none(getattr(child, "provider", None)),
            "model": _str_or_none(getattr(child, "model", None)), "reasoning_effort": _str_or_none(effort),
            "service_tier": service_tier_word(_tier_in_effect(child)),
            **({"fallback_activated": True} if getattr(child, "_fallback_activated", False) is True else {})}

def _fabricated_entry(idx: int, status: str, error: str, child: Any, duration: float = 0) -> dict[str, Any]:
    """Result entry for a child that raised, never finished, or was abandoned."""
    entry = {
        "task_index": idx, "status": status, "summary": None, "error": error, "api_calls": 0,
        "duration_seconds": duration, "_child_role": getattr(child, "_delegate_role", None),
    }
    route = _route_report(child)
    if route is not None:
        entry["route"] = route
    return entry

def _append_missed_steer(entry: dict[str, Any], late_steer: Optional[str]) -> None:
    """Record steer text that won the race with the child's failure/timeout."""
    if late_steer:
        entry["missed_steer"] = late_steer
        entry["error"] += (" [steer did not land before the subagent stopped: " f"{late_steer}]")

def _close_child(child: Any, log_message: str) -> None:
    """Best-effort ``child.close()`` (tool sandboxes, browser daemons, httpx clients)."""
    with _quiet(log_message, exc_info=True):
        close = getattr(child, "close", None)
        if callable(close):
            close()

def _with_children_lock(parent_agent: Any, op: str, child: Any) -> None:
    """``parent_agent._active_children.<op>(child)`` under the parent's lock when it has one."""
    lock = getattr(parent_agent, "_active_children_lock", None)
    if lock:
        with lock:
            getattr(parent_agent._active_children, op)(child)
    else:
        getattr(parent_agent._active_children, op)(child)

def _attach_child(parent_agent: Any, child: Any) -> None:
    """Register the child for parent interrupt propagation.

    ``interrupt()`` fans out to a SNAPSHOT of ``_active_children``; a child attached after the stop
    landed (a fan-out still building its siblings, a turn that has not reached its iteration check yet)
    would otherwise start with no signal and run to completion as an orphan. Mirror a pending stop here
    so the whole spawn tree dies with its parent."""
    if hasattr(parent_agent, "_active_children"):
        _with_children_lock(parent_agent, "append", child)
    if getattr(parent_agent, "_interrupt_requested", False) is not True:
        return
    # Same soft/hard split as ``interrupt()``'s own fan-out: a hard stop cancels, a soft one redirects.
    message = getattr(parent_agent, "_interrupt_message", None)
    hard = getattr(parent_agent, "_hard_interrupt_requested", None)
    if hard is None or hard.is_set():
        _signal_child_stop(child, message or "parent agent interrupted",
                           tool_reason=getattr(parent_agent, "_tool_interrupt_reason", None) or "parent agent interrupted")
    else:
        with _quiet("Failed to propagate interrupt to late child: %s"):
            child.interrupt(message)

def _detach_child(parent_agent: Any, child: Any) -> None:
    """Remove the child from parent interrupt propagation (no-op if absent)."""
    if not hasattr(parent_agent, "_active_children"):
        return
    try:
        _with_children_lock(parent_agent, "remove", child)
    except (ValueError, UnboundLocalError) as e:
        logger.debug("Could not remove child from active_children: %s", e)

def _signal_child_stop(child: Any, *reason: str, tool_reason: str = "parent delegation ended") -> None:
    """Cooperative interrupt so the child's worker thread can exit cleanly. ``tool_reason`` is the
    fixed cause the child's tools see (a pending approval wait reports it instead of a user deny)."""
    with _quiet(None):
        if (child is not None and not request_hard_interrupt(child, *reason, tool_reason=tool_reason)
                and hasattr(child, "_interrupt_requested")):
            child._interrupt_requested = True

# ── 0-API-call timeout diagnostic ────────────────────────────────────────────

def _format_thread_stack(frame: Any, indent: str) -> list[str]:
    import traceback as _traceback
    return [f"{indent}{sub}" for frame_line in _traceback.format_stack(frame) for sub in frame_line.rstrip().split("\n")]

_DIAG_CHILD_ATTRS = (
    "model", "provider", "api_mode", "base_url", "max_iterations", "quiet_mode", "skip_memory", "skip_context_files",
    "platform", "_delegate_role", "_delegate_depth",
)

def _diag_section(label: str, produce) -> list[str]:
    """Lines from ``produce()``, or one ``<label: ...exc>`` line so a broken attribute never aborts the dump."""
    try:
        return list(produce())
    except Exception as exc:
        return [f"  {label}{exc}>"]

def _diag_sizes(child: Any) -> list[str]:
    def _prompt():
        sys_prompt = getattr(child, "ephemeral_system_prompt", None) or getattr(child, "system_prompt", None) or ""
        is_str = isinstance(sys_prompt, str)
        return [
            f"  system_prompt_bytes: {len(sys_prompt.encode('utf-8')) if is_str else 'n/a'}",
            f"  system_prompt_chars: {len(sys_prompt) if is_str else 'n/a'}",
        ]

    def _tools():
        tools_schema = getattr(child, "tools", None)
        if tools_schema is None:
            return []
        return [
            f"  tool_schema_count: {len(tools_schema)}",
            f"  tool_schema_bytes: {len(json.dumps(tools_schema, default=str).encode('utf-8'))}",
        ]

    return ["## Prompt / schema sizes"] + _diag_section("system_prompt: <error: ", _prompt) + _diag_section("tool_schema: <error: ", _tools)

def _diag_threads(worker_thread: Optional[threading.Thread]) -> list[str]:
    """Worker stack plus all other live threads (bounded to 40): the worker is often parked on a helper thread, so a
    pre-HTTP wedge is indistinguishable from a slow provider without the full picture."""
    import sys as _sys
    lines = ["## Worker thread stack at timeout"]
    frames = _sys._current_frames()
    if worker_thread is not None and worker_thread.is_alive():
        worker_frame = frames.get(worker_thread.ident)
        lines.extend(_format_thread_stack(worker_frame, "  ") if worker_frame is not None else ["  <worker frame not available>"])
    else:
        lines.append("  <no worker thread handle>" if worker_thread is None else "  <worker thread already exited>")

    def _all_threads():
        frames = _sys._current_frames()
        by_ident = {th.ident: th for th in threading.enumerate() if th.ident}
        worker_ident = worker_thread.ident if worker_thread else None
        out: list[str] = []
        for dumped, (ident, frame) in enumerate(f for f in frames.items() if f[0] != worker_ident):  # worker dumped above
            if dumped >= 40:
                out.append(f"  <{len(frames) - dumped - 1} more threads omitted>")
                break
            th = by_ident.get(ident)
            out.append(f"  --- {th.name if th else f'ident={ident}'}{' daemon' if (th and th.daemon) else ''} ---")
            out.extend(_format_thread_stack(frame, "    "))
        return out

    return lines + ["", "## All thread stacks at timeout"] + _diag_section("<all-thread dump failed: ", _all_threads)

def _dump_subagent_timeout_diagnostic(
    *, child: Any, task_index: int, timeout_seconds: float, duration_seconds: float,
    worker_thread: Optional[threading.Thread], goal: str,
) -> Optional[str]:
    """Structured diagnostic for a subagent that timed out before any API call (otherwise "timed out with no
    response", 0 API calls, nothing to inspect): ``~/.hermes/logs/subagent-timeout-<sid>-<ts>.log`` with the
    child's config, prompt/schema sizes, activity snapshot and worker stack. Path, or None on failure."""
    try:
        from hermes_constants import get_hermes_home
        import datetime as _dt
        logs_dir = get_hermes_home() / "logs"
        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            return None

        subagent_id = getattr(child, "_subagent_id", None) or f"idx{task_index}"
        dump_path = logs_dir / f"subagent-timeout-{subagent_id}-{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        _goal_preview = elide((goal or "").strip(), 1000)
        def _attr_line(attr):
            try:
                return f"  {attr}: {getattr(child, attr, None)!r}"
            except Exception:
                return f"  {attr}: <unreadable>"

        tool_names = getattr(child, "valid_tool_names", None)
        lines: list[str] = [
            "# Subagent timeout diagnostic — issue #14726", f"# Generated: {_dt.datetime.now().isoformat()}", "",
            "## Timeout", f"  task_index:        {task_index}", f"  subagent_id:       {subagent_id}",
            f"  configured_timeout: {timeout_seconds}s", f"  actual_duration:   {duration_seconds:.2f}s", "", "## Goal",
            _goal_preview or "(empty)", "", "## Child config", *map(_attr_line, _DIAG_CHILD_ATTRS),
            "", "## Toolsets", f"  enabled_toolsets:  {getattr(child, 'enabled_toolsets', None)!r}",
        ]
        if tool_names:
            lines.append(f"  loaded tool count: {len(tool_names)}")
            with _quiet(None):
                lines.append(f"  loaded tools:      {sorted(tool_names)}")
        lines += ["", *_diag_sizes(child), "", "## Activity summary"]
        lines += _diag_section(
            "<get_activity_summary failed: ", lambda: [f"  {k}: {v!r}" for k, v in child.get_activity_summary().items()],
        )
        lines += ["", *_diag_threads(worker_thread), "", "## Notes",
            "  This file is written ONLY when a subagent times out with 0 API calls.",
            "  0-API-call timeouts mean the child never reached its first LLM request.",
            "  Common causes: oversized prompt rejected by provider, transport hang,",
            "  credential resolution stuck. See issue #14726 for context.",
        ]
        dump_path.write_text("\n".join(lines), encoding="utf-8")
        return str(dump_path)
    except Exception as exc:
        logger.warning("Subagent timeout diagnostic dump failed: %s", exc)
        return None

# ── Per-run helpers ──────────────────────────────────────────────────────────

# Granularity for re-checking a child's progress while a configured ``child_timeout_seconds`` budget runs.
# Five seconds is finer than the 30s heartbeat and cheap (one activity-summary read per slice).
_LIVENESS_POLL_SECONDS = 5.0
# Fraction of the inactivity budget after which the child is warned once (via its steer channel) that the window is
# closing, so a child that is merely slow can wrap up and return instead of losing its whole context (#116001).
_BUDGET_WARNING_FRACTION = 0.8

def _budget_warning_text(idle_seconds: float, child_timeout: float) -> str:
    return (
        f"[delegation budget warning] No progress signal for {idle_seconds:.0f}s of your {child_timeout:.0f}s "
        "inactivity window. Finish the current step and return your summary now — the work is discarded if the "
        "window elapses."
    )

def _warn_child_budget(child: Any, idle_seconds: float, child_timeout: float) -> None:
    """Queue the one-line warning through the child's steer path (delivered at its next iteration boundary)."""
    steer = getattr(child, "steer", None)
    if not callable(steer):
        return
    try:
        steer(_budget_warning_text(idle_seconds, child_timeout))
    except Exception as exc:
        logger.debug("budget warning steer failed: %s", exc)

def _child_activity_fingerprint(child: Any) -> tuple:
    """``(completed calls, current tool, activity clock)`` — the progress signals the heartbeat's stale verdict
    already watches. A child waiting on an in-flight LLM completion is ALIVE: its activity clock ticks while the
    provider works (``direct_api_call``'s 15s heartbeat) and the call itself is bounded by the per-call stale
    watchdog, so at the delegation layer it must not read as stuck (#116001)."""
    try:
        summary = child.get_activity_summary() or {}
    except Exception:
        return (None, None, None)
    return (summary.get("api_call_count"), summary.get("current_tool"), summary.get("last_activity_ts"))

def _child_last_event_age(child: Any) -> Optional[float]:
    """Seconds since the child's activity clock last ticked, or None when the child exposes no clock. Reported on a
    timeout so an operator can tell a slow-but-live provider from a runaway without transcript forensics."""
    try:
        ts = (child.get_activity_summary() or {}).get("last_activity_ts")
        return round(max(0.0, time.time() - float(ts)), 2) if ts is not None else None
    except Exception:
        return None

class _Heartbeat:
    """One child's parent-activity heartbeat via the shared periodic scheduler
    (``agent.periodic_scheduler``) — not one daemon thread per child. NOT started at construction:
    the caller calls ``start()`` inside its ``try`` so a failed schedule (OS thread exhaustion on
    first use) leaves ``handle`` None and ``stop()`` is a no-op."""

    def __init__(self, child: Any, parent_agent: Any, task_index: int):
        self.child, self.parent_agent, self.task_index = child, parent_agent, task_index
        # Stale detection: a cycle counts as stale when (tool, iteration,
        # activity_ts) all froze; thresholds differ idle vs in-tool.
        self.last_seen: dict[str, Any] = {"iter": 0, "tool": None, "ts": None, "stale": 0}
        self.handle = None
        # Set on the stale verdict; ``await_child`` waits on it (its worker's done-callback
        # sets it too) so a wedged child ends the wait instead of only ending the heartbeat.
        self.settled = threading.Event()
        # Threshold (seconds of frozen activity) the stale verdict fired at; None until it does.
        # ``await_child`` reads it to name the real cause when a configured cap was still pending.
        self.stale_threshold_seconds: Optional[float] = None
        self.checkpoint: Any = None  # the run's durable cwd checkpoint (``resumable.checkpoint``)

    def start(self) -> None:
        from agent.periodic_scheduler import schedule
        self.handle = schedule(self.tick, _HEARTBEAT_INTERVAL)

    def stop(self) -> None:
        """wait=5 mirrors the old thread join: an in-flight tick finishes."""
        if self.handle is not None:
            self.handle.cancel(wait=5)

    def tick(self):
        """Returning False stops the periodic callback."""
        child, parent_agent, task_index, last_seen = self.child, self.parent_agent, self.task_index, self.last_seen
        if self.checkpoint is not None:
            with _quiet("Durable subagent checkpoint failed: %s"):
                self.checkpoint()
        touch = getattr(parent_agent, "_touch_activity", None) if parent_agent is not None else None
        if not touch:
            return None
        desc = f"delegate_task: subagent {task_index} working"
        try:
            child_summary = child.get_activity_summary()
            child_tool = child_summary.get("current_tool")
            child_iter = child_summary.get("api_call_count", 0)
            child_max = child_summary.get("max_iterations", 0)
            child_activity_ts = child_summary.get("last_activity_ts")
            # A slow model wait refreshes last_activity_ts (direct_api_call
            # heartbeat), so it never looks stale at the idle threshold.
            activity_advanced = child_activity_ts is not None and (
                last_seen["ts"] is None or child_activity_ts > last_seen["ts"]
            )
            if child_iter > last_seen["iter"] or child_tool != last_seen["tool"] or activity_advanced:
                last_seen.update(iter=child_iter, tool=child_tool, stale=0)
                if child_activity_ts is not None:
                    last_seen["ts"] = child_activity_ts
            else:
                last_seen["stale"] += 1
            stale_cycles = _HEARTBEAT_STALE_CYCLES_IN_TOOL if child_tool else _HEARTBEAT_STALE_CYCLES_IDLE
            if last_seen["stale"] >= stale_cycles:
                logger.warning(
                    "Subagent %d appears stale (no progress for %d heartbeat cycles, tool=%s) — abandoning its wait",
                    task_index, last_seen["stale"], child_tool or "<none>",
                )
                # A finite/-Q turn has no gateway watchdog behind this; the wait itself must end (#109749).
                self.stale_threshold_seconds = stale_cycles * _HEARTBEAT_INTERVAL
                self.settled.set()
                return False
            if child_tool:
                desc = f"delegate_task: subagent running {child_tool} ({format_iteration_progress(child_iter, child_max)})"
            elif child_summary.get("last_activity_desc", ""):
                desc = (f"delegate_task: subagent {child_summary.get('last_activity_desc', '')} "
                        f"({format_iteration_progress(child_iter, child_max)})")
        except Exception:
            pass
        with _quiet(None):
            touch(desc)
        return None


_ROSTER_GOAL_MAX = 220


def _preview_goal(raw: Any, max_chars: int = _ROSTER_GOAL_MAX) -> str:
    """Collapse whitespace and cap at *max_chars* code points (with '…'), stopping once overflow is proven."""
    if not isinstance(raw, str) or not raw:
        return ""
    out: list[str] = []
    pending_space = False
    for ch in raw:
        if ch.isspace():
            if out:
                pending_space = True
            continue
        if pending_space:
            if len(out) >= max_chars:
                return "".join(out[: max_chars - 1]).rstrip() + "…"
            out.append(" ")
            pending_space = False
        if len(out) >= max_chars:
            return "".join(out[: max_chars - 1]).rstrip() + "…"
        out.append(ch)
    return "".join(out)


def _derive_owner_profile_home(child: Any, parent_agent: Any, owner_session_record: Any) -> Optional[str]:
    """Explicit, owner-bound ``hermes_home_key`` for ``subagent.roster`` isolation, or None if unprovable.
    Never falls back to ambient ``get_hermes_home()`` (an unbound context would falsely claim the launch home)."""
    from hermes_constants import get_hermes_home_override, hermes_home_key
    from persistence_assembly import store_home_key

    for store in (
        getattr(child, "_session_db", None),
        getattr(child, "persistence", None),
        getattr(parent_agent, "_session_db", None),
        getattr(parent_agent, "persistence", None),
    ):
        if store is None:
            continue
        with _quiet("subagent: store_home_key derivation failed: %s"):
            key = store_home_key(store)
            if key:
                return key
    if isinstance(owner_session_record, dict):
        profile_home = owner_session_record.get("profile_home")
        if isinstance(profile_home, str) and profile_home.strip():
            with _quiet("subagent: session profile_home derivation failed: %s"):
                return hermes_home_key(profile_home)
    with _quiet("subagent: override profile home derivation failed: %s"):
        override = get_hermes_home_override()
        if override:
            return hermes_home_key(override)
    return None


def _register_child(
    child: Any, parent_agent: Any, goal: str, *, owner_session_id: Optional[str], owner_transport: Any,
    owner_session_record: Any,
) -> Optional[str]:
    """Register the live child in the module registry; return its subagent_id. Test doubles without a stable string
    ``_subagent_id`` are not registered (None) and the caller skips every registry interaction for them."""
    _subagent_id = getattr(child, "_subagent_id", None)
    if not isinstance(_subagent_id, str) or not _subagent_id:
        return None
    if owner_session_id is None:
        with _quiet(None):
            from gateway.session_context import get_session_env
            owner_session_id = get_session_env("HERMES_UI_SESSION_ID", "") or None
    if owner_session_id and (owner_transport is None or owner_session_record is None):
        owner_transport, owner_session_record = _capture_gateway_steer_authority(owner_session_id)
    _raw_depth = getattr(child, "_delegate_depth", 1)
    # Precompute preview and explicit profile ownership outside _active_subagents_lock so 10 s roster
    # polls never rescan prompts or run Path.resolve() while holding the registry lock.
    goal_preview = _preview_goal(goal)
    owner_profile_home = _derive_owner_profile_home(child, parent_agent, owner_session_record)
    _register_subagent({
        "subagent_id": _subagent_id,
        "parent_id": _str_or_none(getattr(child, "_parent_subagent_id", None)),
        "depth": max(0, _raw_depth - 1) if isinstance(_raw_depth, int) else 0,
        "goal": goal,
        "goal_preview": goal_preview,
        "delegation_id": _str_or_none(getattr(child, "_delegation_id", None)),
        "model": _str_or_none(getattr(child, "model", None)),
        "started_at": time.time(), "status": "running", "tool_count": 0, "agent": child,
        # Owning conversation's durable session id (same lineage completion delivery routes by), sourced from the
        # child's stamp so it survives a parent_agent rebuild between dispatch and run; used for list/steer/stop
        # ownership when the weakref chain breaks.
        "owner_agent_session_id": (
            str(getattr(child, "_parent_session_id", "") or "") or str(getattr(parent_agent, "session_id", "") or "") or None
        ),
        "owner_profile_home": owner_profile_home,
        # Immutable live gateway/TUI session that commissioned this child.
        # Empty outside those hosts; RPC authority fails closed.
        "owner_session_id": owner_session_id,
        "owner_transport": owner_transport,
        "owner_session_record": owner_session_record,
    })
    return _subagent_id

def _create_isolated_worktree(parent_agent: Any, parent_task_id: Any, subagent_id: Optional[str]):
    """Opt-in worktree isolation: own git worktree off the parent's HEAD (the
    child's terminal starts there). Git-only, local-backend-only; failures
    degrade silently to the shared workspace. Returns the worktree info or None."""
    if not _get_worktree_isolation():
        return None
    with _quiet("worktree isolation setup failed: %s"):
        from agent.subagents import worktree as subagent_worktree
        if not subagent_worktree.local_backend_active():
            logger.debug("worktree isolation skipped: non-local terminal backend")
            return None
        _parent_cwd = None
        with _quiet(None):
            from tools.terminal_tool import tool_session_cwd
            _parent_cwd = tool_session_cwd(parent_task_id)
        return subagent_worktree.create_subagent_worktree(
            _parent_cwd or _resolve_workspace_hint(parent_agent), subagent_id=subagent_id,
        )
    return None

def _defer_close_after_timeout(child: Any, child_future: Any, *, cleanup: Any = None) -> None:
    """Hand close (or the full cleanup tail) to a Future done-callback and drain its transports.

    The interrupt is cooperative: the worker still runs its finally path, so closing now could close SQLite under its
    final write — the done-callback is the first safe boundary. The abandoned worker is usually parked in an OpenSSL
    read; NEVER hard-close that transport from this thread (cross-thread FD release under a live SSL read corrupts
    native state) — shutdown() the pooled sockets so the read settles with EOF and the worker unwinds. One immediate
    sweep + one delayed re-sweep for a connection opened in between; a worker that still won't settle keeps its
    resources until process exit.
    """
    context = contextvars.copy_context()
    finish = cleanup or (lambda: _close_child(child, "Failed to close timed-out child after worker exit"))
    child_future.add_done_callback(lambda _done: context.run(finish))
    # Bounded drain (#94248 native half): the deferred close above only fires once the abandoned worker
    # unwinds, but that worker is typically parked inside an in-flight OpenSSL read (Codex / httpx). Never
    # hard-close that transport from this thread — releasing FDs under a live SSL read is the #29507/#70773
    # native-corruption family. Instead shutdown() the child's pooled sockets, which is FD-safe from any
    # thread and settles the blocked read with EOF/EPIPE so the worker can unwind and trigger the deferred
    # close.
    _drain = getattr(child, "_drain_transports_after_abandonment", None)
    if not callable(_drain):
        return

    def _drain_once(phase: str) -> None:
        with _quiet("Timed-out child transport drain (%s) failed", phase, exc_info=True):
            _drain(reason=f"delegate_timeout_{phase}")

    _drain_once("immediate")
    _resweep_timer = threading.Timer(5.0, lambda: None if child_future.done() else _drain_once("resweep"))
    _resweep_timer.daemon = True
    _resweep_timer.start()

_WORKER_EXIT_POLL_SECONDS = 0.5


def _after_tool_workers_exit(child: Any, then: Any) -> None:
    """Run *then* once every tool worker of *child* has returned. A worker that ignores cancellation cannot be
    joined or killed from here (a thread has no safe kill), so a daemon watcher waits it out; the parent never
    blocks on it, and a worker that never returns keeps its record live until process exit."""
    def _wait() -> None:
        while tool_workers_running(child):
            time.sleep(_WORKER_EXIT_POLL_SECONDS)
        with _quiet("Late subagent cleanup failed: %s"):
            then()

    spawn_context_thread(_wait, name="subagent-worker-exit").start()

def _lease_child_credential(child: Any) -> tuple[Any, Optional[str]]:
    """Lease a credential from the child's pool (if any) and bind it; ``(pool, lease_id)``. The bound entry must
    serve the child's endpoint: on a mixed same-provider pool the least-leased pick may target another host, so it is
    released and an endpoint-matching entry is leased by id instead (#68237). Child work, so it runs in the child's
    profile scope: a lease may refresh that profile's OAuth entries, and ``_swap_credential`` re-reads TLS/header
    config for the bound endpoint."""
    child_pool = getattr(child, "_credential_pool", None)
    if child_pool is None:
        return None, None
    from agent.credential_pool import credential_pool_entry_serves_endpoint as _entry_serves_endpoint
    from agent.subagents.routes import child_profile_scope
    base_url = getattr(child, "base_url", None)
    with child_profile_scope(child):
        leased_cred_id = child_pool.acquire_lease()
        if leased_cred_id is not None:
            with _quiet("Failed to bind child to leased credential: %s"):
                # Resolve the leased entry by id: the pool is shared with the parent/siblings, so current() is a
                # mutable cursor that may already point at someone else's pick.
                leased_entry = next((e for e in child_pool.entries() if e.id == leased_cred_id), None)
                if not _entry_serves_endpoint(leased_entry, base_url):
                    child_pool.release_lease(leased_cred_id)
                    leased_entry = next(
                        (e for e in child_pool.entries() if e.last_status != "dead" and _entry_serves_endpoint(e, base_url)),
                        None,
                    )
                    leased_cred_id = child_pool.acquire_lease(leased_entry.id) if leased_entry is not None else None
                if leased_entry is not None and hasattr(child, "_swap_credential"):
                    child._swap_credential(leased_entry)
    return child_pool, leased_cred_id

def _merge_late_steer(result: dict[str, Any], subagent_id: Optional[str], child: Any) -> None:
    """Linearization boundary for registry steering: from here the child cannot consume another steer. Closing under
    the registry lock either rejects a concurrent caller or drains every accepted exact text into the result before
    callbacks/result assembly run."""
    late = _close_subagent_steering(subagent_id, child) if subagent_id else None
    if late:
        existing = result.get("pending_steer")
        result["pending_steer"] = f"{existing}\n{late}" if isinstance(existing, str) and existing else late


@dataclass
class _SchemaOutcome:
    schema: Optional[dict[str, Any]]
    valid: Optional[bool]
    errors: list[str]
    retries: int

def _validate_child_output_schema(
    child: Any, result: dict[str, Any], task_index: int, child_task_id: str, relay_child_text: Any
) -> _SchemaOutcome:
    """Validate the final answer against the attached output_schema with ONE bounded retry. Schema-less children (no
    dict on ``child._delegate_output_schema``) take no branch here so their result entry stays byte-identical."""
    _output_schema = getattr(child, "_delegate_output_schema", None)
    if not isinstance(_output_schema, dict):
        return _SchemaOutcome(_output_schema, None, [], 0)
    from agent.subagents.output_schema import append_output_contract, build_retry_message, validate_output
    _first_text = result.get("final_response") or ""
    _schema_valid, _schema_errors = validate_output(_first_text, _output_schema)
    if _schema_valid or not _first_text.strip() or result.get("interrupted", False):
        return _SchemaOutcome(_output_schema, _schema_valid, _schema_errors, 0)

    # Exactly one retry turn, continuing the child's conversation. The contract is pasted again:
    # it lives in the first user turn, which a compaction of a long first turn summarises away.
    _retry_result = None
    _history = result.get("messages") if isinstance(result.get("messages"), list) else None
    try:
        # Same identity as the main child turn: this runs on the parent worker's thread, and an
        # unmarked turn is misread as the dispatcher-owned worker by every HERMES_KANBAN_* gate.
        from agent.delegation_context import delegated_child_context
        from agent.subagents.routes import child_profile_scope
        with child_profile_scope(child), delegated_child_context(str(getattr(child, "session_id", "") or "")):
            _retry_result = child.run_conversation(
                user_message=append_output_contract(build_retry_message(_schema_errors), _output_schema),
                task_id=child_task_id,
                stream_callback=relay_child_text, conversation_history=_history,
            )
    except Exception as _retry_exc:
        logger.warning("Subagent %d schema-retry turn failed: %s", task_index, _retry_exc)
    if isinstance(_retry_result, dict):
        _retry_text = _retry_result.get("final_response") or ""
        if _retry_text.strip():
            result["final_response"] = _retry_text
        try:
            result["api_calls"] = int(result.get("api_calls", 0) or 0) + int(_retry_result.get("api_calls", 0) or 0)
        except (TypeError, ValueError):
            pass
        _retry_messages = _retry_result.get("messages")
        if isinstance(_retry_messages, list) and _history is not None:
            # A compaction inside the retry rewrites the history it was given: keep the first turn whole.
            # The loop exports where the correction turn starts; a steer inside it adds a later user row.
            _start = _retry_result.get("current_turn_user_idx")
            if not isinstance(_start, int):
                _start = max((i for i, m in enumerate(_retry_messages) if m.get("role") == "user"), default=0)
            result["messages"] = _history + _retry_messages[_start:]
        _schema_valid, _schema_errors = validate_output(_retry_text, _output_schema)
    return _SchemaOutcome(_output_schema, _schema_valid, _schema_errors, 1)

def _build_tool_trace(messages: Any) -> list[dict[str, Any]]:
    """Tool trace from the child's conversation messages, pairing parallel
    tool calls with their results by tool_call_id."""
    tool_trace: list[dict[str, Any]] = []
    trace_by_id: dict[str, dict[str, Any]] = {}
    if not isinstance(messages, list):
        return tool_trace
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                arguments = fn.get("arguments", "")
                entry_t = {
                    "tool": fn.get("name", "unknown"), "args_bytes": len(arguments),
                    "input_summary": _summarize_tool_arguments(arguments),
                }
                tool_trace.append(entry_t)
                if tc.get("id"):
                    trace_by_id[tc["id"]] = entry_t
        elif msg.get("role") == "tool":
            content = _stringify_tool_content(msg.get("content", ""))
            result_meta = {"result_bytes": len(content), "status": "error" if _looks_like_error_output(content) else "ok"}
            tc_id = msg.get("tool_call_id")
            target = trace_by_id.get(tc_id) if tc_id else None
            if target is not None:
                target.update(result_meta)
            elif tool_trace:
                tool_trace[-1].update(result_meta)  # no tool_call_id: pair with the latest call
    return tool_trace

_STOP_RECEIPT_CALLS_CAP = 20


def _reports_failure(content: str) -> bool:
    """The tool's own failure signal: an error marker (``_looks_like_error_output``), or a structured result
    whose ``success`` is false or whose ``exit_code`` is non-zero (terminal, execute_code, file tools)."""
    if _looks_like_error_output(content):
        return True
    try:
        parsed = json.loads(content) if content.lstrip().startswith("{") else None
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        return False
    exit_code = parsed.get("exit_code")
    return parsed.get("success") is False or (
        isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0)


def _bridge_split(arguments: Any) -> Optional[tuple[list[dict[str, Any]], bool]]:
    """The calls a deferred-tool bridge call (``tool_call``) names, read by the dispatcher's own normalizer
    (``normalize_tool_call_entries``: batch or legacy single shape, ``calls``/``arguments`` as JSON strings),
    plus whether it took the connector-batch branch (every entry a connector: one indexed reply). None when the
    arguments do not normalize; the dispatcher refused those as one failed ``tool_call``."""
    try:
        args = json.loads(arguments, strict=False) if isinstance(arguments, str) else arguments
    except ValueError:
        return None
    entries, error = normalize_tool_call_entries(args if isinstance(args, dict) else {})
    if error or not entries:
        return None
    return entries, all(is_connector_name(e["name"]) for e in entries)


def _bridge_results(content: Any) -> Optional[dict[int, dict[str, Any]]]:
    """A connector batch reply's per-call results keyed by ``index`` (``assemble_results`` shape), or None when
    it is not that shape (then every entry shares the call's own outcome)."""
    try:
        parsed = json.loads(_stringify_tool_content(content)) if not isinstance(content, dict) else content
    except ValueError:
        return None
    results = parsed.get("results") if isinstance(parsed, dict) else None
    if not isinstance(results, list):
        return None
    indexed = {r["index"]: r for r in results if isinstance(r, dict) and isinstance(r.get("index"), int)}
    return indexed or None


def _bridge_entry_outcome(entry: Optional[dict[str, Any]]) -> str:
    """One bridged call's outcome: ``INTERRUPTED`` is an explicit not-started (the stop landed before it was
    made); a slot the gateway filled for a missing reply (``PROVIDER_ERROR``) has no acknowledgement, so it is
    unknown, never skipped; any other error is the tool's own failure."""
    error = entry.get("error") if entry else None
    if entry is None or (isinstance(error, dict) and error.get("code") == "PROVIDER_ERROR"):
        return "unknown"
    if isinstance(error, dict):
        return "skipped" if error.get("code") == "INTERRUPTED" else "failed"
    if error is not None:
        return "failed"
    response = entry.get("response")
    return "failed" if isinstance(response, dict) and _reports_failure(json.dumps(response)) else "succeeded"


def _receipt_entries(name: str, arguments: Any, call_id: str, outcome: str,
                     content: Any = None) -> list[tuple[str, Any, str, str]]:
    """``(tool, arguments, outcome, evidence id)`` per operation one call performed. A bridge call is named by
    the tool(s) it ran: a local call (the loop splits local batches into one call each) keeps its own id and
    reply; a connector batch splits into its indexed calls, each with the ``<id>#<index>`` id it ran under and
    its own result when the reply carries one."""
    split = _bridge_split(arguments) if name == TOOL_CALL_NAME else None
    if split is None:
        return [(name or "unknown", arguments, outcome, call_id)]
    entries, connector_batch = split
    results = _bridge_results(content) if connector_batch and outcome in ("succeeded", "failed") else None
    return [(e["name"], e["arguments"],
             _bridge_entry_outcome(results.get(i)) if results is not None else outcome,
             f"{call_id}#{i}" if connector_batch and call_id else call_id)
            for i, e in enumerate(entries)]


def _recorded_outcome(content: Any, *, failed: bool, effect_disposition: Optional[str]) -> str:
    """One call's outcome from its raw result. ``succeeded`` means the tool returned without reporting a failure
    (its own report, not an independent check of its effect); ``failed`` reported one; ``skipped`` never
    started (``effect_disposition: none``); ``unknown`` was cut off mid-run."""
    if effect_disposition == "none":
        return "skipped"
    if effect_disposition is not None:
        return "unknown"
    return "failed" if failed or _reports_failure(_stringify_tool_content(content)) else "succeeded"


class _CallOutcomeLedger:
    """A delegated child's ``_call_outcome_recorder``: each call's receipt lines, classified when its result row
    is built (``record_call_outcome``), so neither untrusted-data wrapping nor a mid-run compression that rewrites
    or drops rows can alter or omit what the stop receipt reports. Ordered by result time; one line set per id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, list[tuple[str, Any, str, str]]] = {}

    def __call__(self, call_id: Any, name: str, arguments: Any, result: Any, *, failed: bool,
                 effect_disposition: Optional[str] = None) -> None:
        cid = str(call_id or "")
        lines = _receipt_entries(name, arguments, cid, _recorded_outcome(
            result, failed=failed, effect_disposition=effect_disposition), result)
        with self._lock:
            self._entries[cid or f"_anon{len(self._entries)}"] = lines

    def snapshot(self) -> dict[str, list[tuple[str, Any, str, str]]]:
        with self._lock:
            return dict(self._entries)


def _message_entries(call: dict[str, Any], row: Optional[dict[str, Any]]) -> list[tuple[str, Any, str, str]]:
    """Receipt lines for a call the ledger never saw (no result row was built for it: cut off mid-run, or a
    recovery path wrote its row), read from the transcript row if any."""
    fn = call.get("function") or {}
    if row is None:
        outcome = "unknown"
    else:
        outcome = _recorded_outcome(row.get("content", ""), failed=False,
                                    effect_disposition=row.get("effect_disposition"))
    return _receipt_entries(str(fn.get("name") or "unknown"), fn.get("arguments", ""), str(call.get("id") or ""),
                            outcome, row.get("content") if row else None)


def _stop_receipt(messages: list[dict[str, Any]], ledger: Optional[_CallOutcomeLedger] = None) -> dict[str, Any]:
    """What a stopped child's tool calls did, from outcomes recorded as each result was built (never a rerun,
    never a rollback), plus any call in the transcript the ledger never saw: counts per outcome and each call
    (tool, outcome, call id, sanitized target such as a path) so every count points at the calls behind it. The
    calls list keeps the latest ``_STOP_RECEIPT_CALLS_CAP``; ``omitted`` counts the older calls left out."""
    recorded = ledger.snapshot() if ledger is not None else {}
    rows = {m.get("tool_call_id"): m for m in messages if m.get("role") == "tool"}
    lines = [line for entries in recorded.values() for line in entries]
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            if isinstance(call, dict) and str(call.get("id") or "") not in recorded:
                lines += _message_entries(call, rows.get(call.get("id")))
    receipt: dict[str, Any] = {"succeeded": 0, "failed": 0, "skipped": 0, "unknown": 0, "calls": []}
    for tool, arguments, outcome, evidence in lines:
        receipt[outcome] += 1
        targets = _summarize_tool_arguments(arguments if isinstance(arguments, str) else json.dumps(arguments))["targets"]
        target = next((str(v)[:120] for v in targets.values() if isinstance(v, str) and v), None)
        receipt["calls"].append({"tool": tool, "outcome": outcome, "call_id": evidence,
                                 **({"target": target} if target else {})})
    if len(receipt["calls"]) > _STOP_RECEIPT_CALLS_CAP:
        receipt["omitted"] = len(receipt["calls"]) - _STOP_RECEIPT_CALLS_CAP
        receipt["calls"] = receipt["calls"][-_STOP_RECEIPT_CALLS_CAP:]
    return receipt

def _build_result_entry(
    child: Any, result: dict[str, Any], task_index: int, duration: float, schema: _SchemaOutcome,
) -> dict[str, Any]:
    """Parent-visible result entry (status, exit_reason, tool trace, tokens, cost).
    ``status``/``exit_reason``/``truncated`` follow the ``_run_single_child`` contract; a structured failure always
    wins over the summary-presence heuristic (a fallback for legacy/mock results only)."""
    summary = result.get("final_response") or ""
    # "(empty)" is run_agent's give-up sentinel after repeated empty LLM
    # responses (usually a transport bug) — a failure, not a success.
    usable_summary = bool(summary) and summary.strip() != "(empty)"
    interrupt_note = ""
    if result.get("interrupted", False):
        status, exit_reason = "interrupted", "interrupted"
        # The loop's final_response is a placeholder here ("Operation interrupted…", also appended as the closing
        # assistant row); the completion must carry what the child actually had so far — its last real assistant
        # text — and keep the placeholder as the error.
        from session_rules.turns import flatten_message_text
        placeholders = {"", summary.strip(), "Operation interrupted."}
        partial = next((t for m in reversed(result.get("messages") or []) if m.get("role") == "assistant"
                        and (t := flatten_message_text(m.get("content")).strip()) not in placeholders), "")
        if partial:
            interrupt_note, summary = summary.strip(), partial
        if (stale_after := result.get("_stale_stop_seconds")) is not None:
            # The heartbeat's stale verdict stopped it (``await_child``): a timeout, as when it never unwinds.
            status = exit_reason = "timeout"
            interrupt_note = (f"Subagent stopped making progress — no activity for {stale_after:g}s "
                              "(heartbeat stale threshold); it was stopped.")
    elif result.get("failed") or result.get("error"):
        # The loop returns the error text as final_response, which would otherwise read as "completed". Never report a
        # provider rejection as "max_iterations" — that is only truthful for real budget exhaustion.
        status, exit_reason = "failed", "error"
    else:
        # exit_reason ("completed" vs "max_iterations") tells the parent HOW the task ended; completed=False with no
        # failure = budget exhaustion. A declared schema still violated after the bounded retry does NOT fail the
        # run: the child's raw final text is the deliverable (audits of up to 68 min were written off as "failed"
        # over a stray code fence or one missing field); ``schema_valid: false`` + ``schema_errors`` carry the
        # contract verdict, and the summary is prefixed with a notice so a status-only reader cannot mistake it
        # for validated output.
        exit_reason = "completed" if result.get("completed", False) else "max_iterations"
        status = "completed" if usable_summary else "failed"

    _cost = getattr(child, "session_estimated_cost_usd", 0.0)
    _cost_status = getattr(child, "session_cost_status", None)
    # Result entry contract: see the _run_single_child docstring.
    entry: dict[str, Any] = {
        "task_index": task_index,
        "status": status,
        "summary": summary,
        "api_calls": result.get("api_calls", 0),
        "duration_seconds": duration,
        "model": _str_or_none(getattr(child, "model", None)),
        "exit_reason": exit_reason,
        # A budget-exhausted child still returns a summary (status stays
        # "completed"), so the parent needs this explicit flag.
        "truncated": exit_reason == "max_iterations",
        "tokens": {
            "input": _num(getattr(child, "session_prompt_tokens", 0)),
            "output": _num(getattr(child, "session_completion_tokens", 0)),
        },
        "tool_trace": _build_tool_trace(result.get("messages") or []),
        # Captured before the finally block calls child.close() so the parent thread can fire subagent_stop with the
        # correct role; stripped before the dict is serialised back to the model (as is _child_cost_usd, folded into
        # the parent's session cost by the aggregator).
        "_child_role": getattr(child, "_delegate_role", None),
        "_child_cost_usd": float(_cost or 0.0) if isinstance(_cost, (int, float)) else 0.0,
    }
    # Model-visible per-delegation spend (unlike _child_cost_usd above).
    entry["cost_usd"] = round(entry["_child_cost_usd"], 6)
    entry["cost_status"] = _cost_status if isinstance(_cost_status, str) and _cost_status else "unknown"
    _route = _route_report(child)
    if _route is not None:
        entry["route"] = _route
    if status == "failed":
        entry["error"] = result.get("error", "Subagent did not produce a response.")
        # Classified reason from the child loop (e.g. "rate_limit", "billing")
        # lets the parent tell a quota wall from a task error without parsing prose.
        _failure_reason = result.get("failure_reason")
        if isinstance(_failure_reason, str) and _failure_reason:
            entry["failure_reason"] = _failure_reason
        # When the limit resets (and the plan window it hit): what a resume is scheduled from.
        _resets_at = result.get("failure_resets_at")
        if isinstance(_resets_at, (int, float)) and not isinstance(_resets_at, bool):
            entry["failure_resets_at"] = _resets_at
        if isinstance(result.get("usage_limit"), dict):
            entry["usage_limit"] = result["usage_limit"]
    elif interrupt_note:
        entry["error"] = interrupt_note
    if result.get("interrupted", False):
        ledger = getattr(child, "_call_outcome_recorder", None)
        entry["stop_receipt"] = _stop_receipt(result.get("messages") or [],
                                              ledger if isinstance(ledger, _CallOutcomeLedger) else None)
        entry["child_session_id"] = str(getattr(child, "session_id", "") or "") or None  # its recorded calls
        if tool_workers_running(child):
            entry["cleanup"] = "pending"  # a step that ignored the stop is still running; it may still act

    # Schema-validation outcome — emitted ONLY when a schema was requested, so
    # legacy (schema-less) payloads keep their exact shape.
    if isinstance(schema.schema, dict):
        entry["schema_valid"] = bool(schema.valid)
        if schema.retries:
            entry["schema_retries"] = schema.retries
        if not schema.valid and schema.errors:
            entry["schema_errors"] = schema.errors
        if schema.valid is False and usable_summary:
            entry["schema_note"] = (
                "Final answer does not satisfy the declared output_schema"
                + (" (after 1 retry)" if schema.retries else "")
                + "; `summary` is the child's raw, UNVALIDATED final text — extract what you need from it "
                "yourself (see schema_errors) rather than re-running the task."
            )

    # A steer queued after the final assistant turn had no tool batch to land
    # in; name it so the parent sees it was MISSED rather than silently absorbed.
    _missed_steer = result.get("pending_steer")
    if isinstance(_missed_steer, str) and _missed_steer.strip():
        entry["missed_steer"] = _missed_steer
        _miss_note = ("[steer did not land — the subagent finished before it could " f"be delivered: {_missed_steer}]")
        entry["summary"] = f"{summary}\n\n{_miss_note}" if summary else _miss_note
    return entry


def _is_image_url(ref: str) -> bool:
    return ref.startswith(("http://", "https://", "data:image/"))


def _build_child_goal_message(goal: str, images: list[str], child) -> Any:
    """The child's first user message when a task forwards ``images``.

    Routing reuses the inbound-image policy (``agent.image_routing``, honouring ``agent.image_input_mode``): a
    vision-capable child gets an OpenAI-style content list (text part + one ``image_url`` part per image; local files
    as data URLs behind the read guard, http(s)/data URLs verbatim); otherwise the goal gains ``[Image attached …]``
    hint lines for ``vision_analyze``. Any failure degrades to the text-only goal so image plumbing never breaks a
    spawn — logged at warning since the caller asked for the images.
    """
    try:
        # data: URLs ride as image parts only — their base64 never goes into the text hint or a text-mode goal.
        data_urls = [s for s in images if s.startswith("data:image/")]
        urls = [s for s in images if _is_image_url(s) and s not in data_urls]
        paths = [s for s in images if not _is_image_url(s)]
        from agent.image_routing import build_native_content_parts, decide_image_input_mode
        cfg = None
        with _quiet(None):
            from hermes_cli.config import load_config_readonly
            cfg = load_config_readonly()
        mode = decide_image_input_mode(
            str(getattr(child, "provider", "") or ""), str(getattr(child, "model", "") or ""), cfg,
            requested_provider=str(getattr(child, "requested_provider", "") or ""),
        )
        if mode == "native":
            parts, skipped = build_native_content_parts(goal, paths, urls)
            if skipped:
                logger.warning("delegate_task: skipped %d unreadable image(s) for subagent: %s", len(skipped), ", ".join(skipped[:3]))
            if data_urls:
                parts = (parts or [{"type": "text", "text": goal}]) + [{"type": "image_url", "image_url": {"url": u}} for u in data_urls]
            return parts if any(p.get("type") == "image_url" for p in parts) else goal
        if data_urls:
            logger.warning("delegate_task: %d inline data-URL image(s) dropped for a non-vision subagent", len(data_urls))
        hints: list[str] = []
        for p in paths:
            if os.path.isfile(p):
                hints.append(f"[Image attached at: {p}]")
            else:
                logger.warning("delegate_task: image path not found, not forwarded: %s", p)
        hints.extend(f"[Image attached: {u}]" for u in urls)
        if not hints:
            return goal
        return goal + "\n\n" + "\n".join(hints) + "\nUse vision_analyze to inspect these images."
    except Exception:
        logger.warning("delegate_task: image forwarding failed; sending text-only goal", exc_info=True)
        return goal


def _checkpointing(inner: Any, checkpoint: Any) -> Any:
    """``inner`` plus a durable cwd checkpoint after each finished tool call, so a hard kill between heartbeats
    still knows where the child was (a write only when the cwd moved). Installed even without an ``inner`` (no
    parent callback and no live transcript), so that child checkpoints too. Keeps the ``_flush`` contract."""
    def _cb(event_type, *args, **kwargs):
        if callable(inner):
            inner(event_type, *args, **kwargs)
        if event_type == "tool.completed":
            with _quiet("Durable subagent checkpoint failed: %s"):
                checkpoint()
    if hasattr(inner, "_flush"):
        _cb._flush = inner._flush
    return _cb


@dataclass
class _ChildRun:
    """State of one child run, shared by every phase of ``_run_single_child``.
    ``worktree_info`` stays None until isolation engages (``attach_worktree`` is
    then a no-op on every early error path); ``seed_workspace`` sets the rest."""

    child: Any
    parent_agent: Any
    task_index: int
    goal: str
    subagent_id: Optional[str]
    child_progress_cb: Any
    heartbeat: Any = None
    child_start: float = field(default_factory=time.monotonic)
    worktree_info: Optional[dict[str, str]] = None
    child_task_id: str = ""
    parent_task_id: Optional[str] = None
    wall_start: float = 0.0
    parent_reads_snapshot: list = field(default_factory=list)
    deferred_future: Any = None
    turn_exit_reason: Optional[str] = None  # the child turn's own exit reason (who stopped it)
    final_entry: Optional[dict[str, Any]] = None

    def settle(self, entry: dict[str, Any]) -> dict[str, Any]:
        """The run's result entry, with how this stopped child may resume; kept for the durable record."""
        from agent.subagents.resumable import stamp_entry
        with _quiet("Could not classify subagent outcome: %s"):
            stamp_entry(self, entry)
        self.final_entry = entry
        return entry

    def elapsed(self) -> float:
        return round(time.monotonic() - self.child_start, 2)

    def relay_text(self, delta: str) -> None:
        """Stream callback forwarding the child's reply text up the progress relay so gateway watch windows mirror it
        live (subagent.text → message.delta). Inert under CLI/TUI: their progress handlers ignore non-tool events."""
        if delta:
            _safe_progress(self.child_progress_cb, "subagent.text", preview=delta)

    def attach_worktree(self, entry_dict: dict[str, Any]) -> dict[str, Any]:
        """Inspect + prune the child worktree, reporting into the entry (no-op without isolation)."""
        info = self.worktree_info
        if info is None:
            return redact_child_result(entry_dict, getattr(self.child, "_delegate_output_schema", None), force=False)
        from agent.subagents import worktree as subagent_worktree
        from agent.subagents.resumable import keeps_worktree
        try:
            # A child that may be continued keeps its tree (pinned until its record expires; the sweep then archives).
            entry_dict["worktree"] = subagent_worktree.finalize_subagent_worktree(
                info, prune=not keeps_worktree(self, entry_dict))
        except Exception as e:
            # State is unknown: emit the SAME flagged schema the parent expects,
            # via the shared factory so the two producers never drift.
            logger.warning("worktree finalize failed: %s", e)
            entry_dict["worktree"] = subagent_worktree.unproven_worktree_payload(info, f"finalize raised: {e}")
        return redact_child_result(entry_dict, getattr(self.child, "_delegate_output_schema", None), force=False)

    def seed_workspace(self) -> None:
        """Seed cwd/container aliases and optional worktree isolation for the child;
        ``goal`` is extended with the worktree contract note when isolation engaged."""
        import uuid as _uuid
        self.child_task_id = self.subagent_id or f"subagent-{self.task_index}-{_uuid.uuid4().hex[:8]}"
        self.parent_task_id = getattr(self.parent_agent, "_current_task_id", None)
        # Seed the child's cwd record from the parent's: same starting directory,
        # but the child's later `cd`s stay in its own record. Per-session container
        # isolation keys containers by task_id; the child must share the PARENT's.
        # The parent's record is read in the parent's scope; the child's is written in the child's (cwd records
        # are keyed by the active profile, and a profile-routed child looks its own up as that profile).
        from agent.subagents.routes import child_profile_scope
        # action='continue': the child picks up where it stopped (its last cwd, its own worktree), not the parent's.
        resumed = getattr(self.child, "_delegate_continue_workspace", None)
        resumed = resumed if isinstance(resumed, dict) else None
        with _quiet("Child cwd seed failed: %s"):
            from tools.terminal_tool import record_session_cwd, register_container_alias, tool_session_cwd
            parent_cwd = tool_session_cwd(self.parent_task_id)  # where the parent's own terminal is
            with child_profile_scope(self.child):
                record_session_cwd(self.child_task_id, resumed["cwd"] if resumed else parent_cwd)
            register_container_alias(self.child_task_id, self.parent_task_id)

        if resumed is not None:
            self.worktree_info = resumed.get("worktree")
        else:
            self.worktree_info = _create_isolated_worktree(self.parent_agent, self.parent_task_id, self.subagent_id)
        if self.worktree_info is not None and resumed is None:
            with _quiet("worktree cwd seed failed: %s"), child_profile_scope(self.child):
                from tools.terminal_tool import record_session_cwd as _rsc
                _rsc(self.child_task_id, self.worktree_info["path"])
            # The child's context is already built; carry the isolation contract on
            # the goal message instead (same turn, no system-prompt mutation).
            from agent.subagents.worktree import build_worktree_context_note
            self.goal = self.goal + build_worktree_context_note(self.worktree_info)
        self.wall_start = time.time()
        self.parent_reads_snapshot = list(file_state.known_reads(self.parent_task_id)) if self.parent_task_id else []
        with _quiet("Durable subagent record failed: %s"):
            from agent.subagents.resumable import checkpoint, record_start
            record_start(self)
            if self.heartbeat is not None:
                self.heartbeat.checkpoint = lambda: checkpoint(self)
            self.child.tool_progress_callback = _checkpointing(self.child.tool_progress_callback, lambda: checkpoint(self))

    def finish_failed(
        self, entry: dict[str, Any], late_steer: Optional[str], *, preview: str, summary: str = "", status: Optional[str] = None,
    ) -> dict[str, Any]:
        """Shared tail of every failure path: emit ``subagent.complete`` (``status`` defaults to the entry's), note
        the steer text that won the race with the failure, report the worktree."""
        _safe_progress(
            self.child_progress_cb, "subagent.complete", preview=redact_child_text(preview, force=False), status=status or entry["status"],
            duration_seconds=entry["duration_seconds"],
            summary=redact_child_text(summary, force=False) if summary is not None else None,
        )
        _append_missed_steer(entry, late_steer)
        return self.attach_worktree(entry)

    def close_steering(self) -> Optional[str]:
        """Close steer acceptance (see ``_merge_late_steer``); returns late steer text, if any."""
        return _close_subagent_steering(self.subagent_id, self.child) if self.subagent_id else None

    def wait_liveness_aware(self, settled: threading.Event, child_timeout: Optional[float]) -> None:
        """Wait for the worker or the stale verdict, where ``child_timeout`` bounds INACTIVITY, not total runtime.

        A configured cap used to be a dispatch-to-death stopwatch, so it only ever killed children the runtime had
        already judged healthy: all 75 reported deaths happened while waiting on an in-flight LLM completion, none
        mid-tool (#116001). A provider serving multi-minute completions is progress — the child's activity clock
        ticks during the wait and the request is bounded by the per-call stale watchdog — so the budget restarts on
        every sign of progress, exactly the signals the heartbeat's stale verdict reads. Genuinely frozen children
        keep two authorities: this budget (when configured) and the heartbeat's stale threshold.
        """
        if child_timeout is None:
            settled.wait()
            return
        deadline = time.monotonic() + child_timeout
        warn_at = deadline - child_timeout * (1.0 - _BUDGET_WARNING_FRACTION)
        warned = False
        fingerprint = _child_activity_fingerprint(self.child)
        while True:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                return  # no progress for the whole budget
            wait = min(_LIVENESS_POLL_SECONDS, remaining)
            if not warned:
                wait = min(wait, max(warn_at - now, 0.0))
            settled.wait(timeout=wait)
            if settled.is_set():
                return  # the worker finished, or the heartbeat declared the child stale
            current = _child_activity_fingerprint(self.child)
            if current != fingerprint:
                fingerprint = current
                deadline = time.monotonic() + child_timeout
                warn_at = deadline - child_timeout * (1.0 - _BUDGET_WARNING_FRACTION)
                warned = False  # a fresh window gets its own warning
            elif not warned and time.monotonic() >= warn_at:
                warned = True
                _warn_child_budget(self.child, child_timeout - (deadline - time.monotonic()), child_timeout)

    def await_child(self) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], bool]:
        """Run the child's conversation on a daemon worker: ``(result, None, False)`` or ``(None, error_entry,
        close_deferred)`` on timeout/exception.

        Hard timeout is off by default (``result(timeout=None)``; stuck children are the heartbeat's job). Daemon
        worker: an abandoned timed-out child on a non-daemon thread would block interpreter exit at atexit join. The
        worker installs a non-interactive approval callback (deny/approve per delegation.subagent_auto_approve) so
        dangerous-command prompts never fall back to ``input()`` and deadlock the parent TUI. On failure: steer
        acceptance closes BEFORE the stop signal (a concurrent steer is drained into the entry or rejected, never
        lost); a 0-API-call timeout gets a diagnostic dump; a worker that still owns the child gets ``child.close()``
        via a Future done-callback (``close_deferred=True``) — closing here would race its still-unwinding finally
        path.
        """
        from agent.daemon_pool import DaemonThreadPoolExecutor
        child, task_index = self.child, self.task_index
        child_timeout = _get_child_timeout()
        executor = DaemonThreadPoolExecutor(
            max_workers=1, initializer=set_approval_callback, initargs=(_get_subagent_approval_callback(),),
        )
        # Worker thread handle so the timeout diagnostic can dump its stack.
        worker_thread_holder: dict[str, Optional[threading.Thread]] = {"t": None}
        # Resolved after seed_workspace so a multimodal goal's text part carries the worktree note too.
        _images = list(getattr(child, "_delegate_images", None) or [])
        # action='continue': the child's saved transcript, so ``self.goal`` (the follow-up) is its next turn,
        # sent bare. Building the brief still registers its context prefix: the saved first turn starts with
        # it, so the rebuilt child keeps the cache breakpoint its first run wrote.
        _history = getattr(child, "_delegate_continue_history", None)
        resume = {"conversation_history": _history} if isinstance(_history, list) else {}
        from agent.subagents.progress import child_task_message
        _brief = child_task_message(self.goal, getattr(child, "_delegate_context", None))
        task_text = self.goal if resume else _brief
        user_message: Any = _build_child_goal_message(task_text, _images, child) if _images else task_text

        # Each call's outcome is classified as its result row is built (the stop receipt's source of truth).
        child._call_outcome_recorder = _CallOutcomeLedger()

        def _run_with_thread_capture():
            worker_thread_holder["t"] = threading.current_thread()
            from agent.delegation_context import delegated_child_context
            from agent.subagents.routes import child_profile_scope
            # A profile-routed child converses as that profile (config, secrets, skills, terminal policy).
            with child_profile_scope(child), delegated_child_context(str(getattr(child, "session_id", "") or "")):
                return child.run_conversation(
                    user_message=user_message, task_id=self.child_task_id, stream_callback=self.relay_text, **resume,
                )

        future = executor.submit(contextvars.copy_context().run, _run_with_thread_capture)
        # One wait covers both ways out: the worker finishing, or the heartbeat's stale verdict.
        # Without the second, a worker wedged after its final answer holds a finite (-Q / Bot Chat
        # one-shot) turn — and its session lease — forever, since that runtime has no gateway
        # inactivity watchdog (#109749). The configured cap bounds INACTIVITY (see wait_liveness_aware).
        settled = self.heartbeat.settled if self.heartbeat is not None else threading.Event()
        future.add_done_callback(lambda _f: settled.set())
        # Set when the stale verdict — not the configured cap — ended the wait; the entry must name that cause.
        stale_after: Optional[float] = None
        try:
            self.wait_liveness_aware(settled, child_timeout)
            if not future.done():
                stale_after = getattr(self.heartbeat, "stale_threshold_seconds", None)
                if stale_after is None:
                    # A configured inactivity cap elapsing keeps its teeth: the user armed a
                    # budget, the fingerprint never moved, abandon now (#116001 contract).
                    raise FuturesTimeoutError()
                # Grace collection (#113222): the heartbeat's stale verdict ended the wait
                # while the worker was still pending — a child that already wrote its final
                # answer often lands its result moments later, and that real result must be
                # collected instead of a synthesized timeout that strands a finished batch
                # as `running`. Signal the cooperative stop (a stoppable worker can then
                # unwind inside the window), poll the future for the grace period, and only
                # fall through to the timeout path if nothing lands. Steering stays OPEN
                # here on purpose: the success path's `_merge_late_steer` (or the failure
                # path below) is the linearization boundary, so a concurrent steer is never
                # lost either way.
                _signal_child_stop(child)
                grace = _STALE_RESULT_GRACE_SECONDS
                grace_done = threading.Event()
                future.add_done_callback(lambda _f: grace_done.set())
                if not grace_done.wait(timeout=grace) or not future.done():
                    raise FuturesTimeoutError()
                logger.info(
                    "Subagent %d settled inside the %.1fs stale-result grace window — collecting its real result",
                    task_index, grace,
                )
                settled_result = future.result()
                if isinstance(settled_result, dict) and settled_result.get("interrupted"):
                    # It unwound on the stale verdict's stop, not a parent or user one: the entry says so.
                    settled_result["_stale_stop_seconds"] = stale_after
                return settled_result, None, False
            return future.result(), None, False
        except Exception as wait_exc:
            exc: BaseException = wait_exc  # ``as`` targets are unbound after the except block
        finally:
            # Shut down without waiting — a child stuck on blocking I/O would hang wait=True forever.
            executor.shutdown(wait=False)

        _late_pending_steer = self.close_steering()
        _signal_child_stop(child)
        is_timeout = isinstance(exc, (FuturesTimeoutError, TimeoutError))
        # What actually ended the wait: the stale threshold pre-empts a longer configured cap.
        timeout_cause = stale_after if stale_after is not None else child_timeout
        duration = self.elapsed()
        logger.warning("Subagent %d %s after %.1fs", task_index, "timed out" if is_timeout else f"raised {type(exc).__name__}",
                       duration, exc_info=exc if not is_timeout else False)  # outside ``except``: pass it
        child_api_calls = 0
        with _quiet(None):
            child_api_calls = int(child.get_activity_summary().get("api_call_count", 0) or 0)
        # A timeout BEFORE any API call is a black box without a diagnostic dump.
        before_first_call = is_timeout and child_api_calls == 0
        diagnostic_path: Optional[str] = None
        if before_first_call:
            diagnostic_path = _dump_subagent_timeout_diagnostic(
                child=child, task_index=task_index,
                # A stale verdict or a configured cap; ``or 0.0`` guards the type checker.
                timeout_seconds=float(timeout_cause or 0.0), duration_seconds=float(duration),
                worker_thread=worker_thread_holder.get("t"), goal=self.goal,
            )
            if diagnostic_path:
                logger.warning("Subagent %d 0-API-call timeout — diagnostic written to %s", task_index, diagnostic_path)
        if not is_timeout:
            _err = str(exc)
        elif stale_after is not None:
            _err = (
                f"Subagent stopped making progress after {child_api_calls} API call(s) — no activity for "
                f"{stale_after:g}s (heartbeat stale threshold); the pending worker was abandoned."
            )
        elif before_first_call:
            _err = (
                f"Subagent timed out after {child_timeout}s without making any API call — the child never reached its "
                f"first LLM request (prompt construction, credential resolution, or transport may be stuck)."
            )
        else:
            _err = (
                f"Subagent timed out after {child_timeout}s with {child_api_calls} API call(s) completed — no "
                f"progress in that window (no completed call, tool change, or activity-clock tick): a stalled "
                f"provider request or an unresponsive network request."
            )
        if diagnostic_path:
            _err += f" Diagnostic: {diagnostic_path}"
        status = "timeout" if is_timeout else "error"
        _error_entry = {
            "task_index": task_index, "status": status, "summary": None, "error": _err, "exit_reason": status,
            "api_calls": child_api_calls, "duration_seconds": duration,
            "timeout_seconds": timeout_cause if is_timeout else None,
            "timed_out_after_seconds": duration if is_timeout else None,
            "timeout_phase": "before_first_llm_call" if before_first_call else "after_llm_calls" if is_timeout else None,
            # How long the child had been silent when the wait ended: distinguishes a slow provider from a runaway
            # without transcript forensics (#116001).
            "last_event_age": _child_last_event_age(child) if is_timeout else None,
            "_child_role": getattr(child, "_delegate_role", None),
            "diagnostic_path": diagnostic_path,
        }
        _error_entry = self.finish_failed(_error_entry, _late_pending_steer, preview=f"Timed out after {duration}s" if is_timeout else str(exc))
        close_deferred = is_timeout and not future.done()
        if close_deferred:
            self.deferred_future = future
        return None, _error_entry, close_deferred

    def append_sibling_write_reminder(self, entry: dict[str, Any]) -> None:
        """Warn the parent when this child wrote files the parent had already read. Checks writes by ANY non-parent
        task_id (not just this child's) so nested orchestrator→worker chains are covered too."""
        if not (self.parent_task_id and self.parent_reads_snapshot):
            return
        with _quiet("file_state sibling-write check failed", exc_info=True):
            sibling_writes = file_state.writes_since(self.parent_task_id, self.wall_start, self.parent_reads_snapshot)
            mod_paths = sorted({p for paths in sibling_writes.values() for p in paths}) if sibling_writes else []
            if not mod_paths:
                return
            reminder = (
                "\n\n[NOTE: subagent modified files the parent previously read — re-read before editing: "
                + ", ".join(mod_paths[:8])
                + (f" (+{len(mod_paths) - 8} more)" if len(mod_paths) > 8 else "")
                + "]"
            )
            if entry.get("summary"):
                entry["summary"] = entry["summary"] + reminder
            else:
                entry["stale_paths"] = mod_paths

    def account_background_processes(self, entry: dict[str, Any]) -> None:
        """Name the child's background processes on the result BEFORE ``cleanup`` kills them: handed-off ones now
        belong to the parent (their completion lands in the parent's chat); anything else still running is about to be
        terminated, and the parent must hear that from the runtime rather than trust a child's "watcher running"."""
        handed = list(getattr(self.child, "_handed_off_processes", None) or [])
        if handed:
            entry["handed_off_processes"] = handed
        with _quiet(None):
            from terminal_backends.process_registry import process_registry
            from terminal_backends.process_registry_results import output_tail
            leftover = process_registry.running_owned_by(self.child_task_id)
            if leftover:
                entry["orphaned_processes"] = [
                    {"session_id": s.id, "command": redact_child_text(s.command, force=False)[:200], "runtime_seconds": round(time.time() - s.started_at)}
                    for s in leftover]
            unread = process_registry.unread_completions_owned_by(self.child_task_id)
            if unread:
                entry["unread_completions"] = [
                    {"session_id": s.id, "command": redact_child_text(s.command, force=False)[:200], "exit_code": s.exit_code,
                     "output_tail": redact_child_text(output_tail(s, len(s.output_buffer)), force=False)[-600:]} for s in unread]

    def emit_complete(self, result: dict[str, Any], entry: dict[str, Any], duration: float) -> None:
        """Fire ``subagent.complete`` with the per-branch observability payload (tokens, cost, files touched,
        tool-output tail); every field is optional and degrades gracefully on the client."""
        if not self.child_progress_cb:
            return
        child = self.child
        # Parent copy + live progress: honour security.redact_secrets=false (persistence boundaries force).
        entry.update(redact_child_result(entry, getattr(child, "_delegate_output_schema", None), force=False))
        summary = entry["summary"]
        _files_read: list = []
        with _quiet(None):
            _files_read = list(file_state.known_reads(self.child_task_id))[:40]
        _files_written_map: dict = {}
        with _quiet(None):
            _files_written_map = file_state.writes_since("", self.wall_start, [])  # all writes since wall_start
        complete_kwargs: dict[str, Any] = {
            "preview": summary[:160] if summary else entry.get("error", ""),
            "status": entry["status"],
            "duration_seconds": duration,
            "summary": summary[:500] if summary else entry.get("error", ""),
            "input_tokens": _num(getattr(child, "session_prompt_tokens", 0)),
            "output_tokens": _num(getattr(child, "session_completion_tokens", 0)),
            "reasoning_tokens": _num(getattr(child, "session_reasoning_tokens", 0)),
            "api_calls": _num(entry["api_calls"]),
            "files_read": _files_read,
            "files_written": sorted({p for tid, paths in _files_written_map.items() if tid == self.child_task_id for p in paths})[:40],
            "output_tail": _extract_output_tail(result, max_entries=8, max_chars=600),
        }
        if entry.get("stop_receipt"):
            complete_kwargs["stop_receipt"] = entry["stop_receipt"]
        if entry.get("cleanup") == "pending":
            # The run reported, its worker did not exit: every surface keeps the row live until it does.
            complete_kwargs["cleanup"] = "pending"
            stop_requested_at = stop_requested_at_of(self.subagent_id, self.child)
            if stop_requested_at is not None:
                complete_kwargs["stop_requested_at"] = stop_requested_at
        if entry.get("failure_reason"):
            # Classified verdict rides the event so every surface glosses the failure the same way.
            complete_kwargs["failure_reason"] = entry["failure_reason"]
        _cost_usd = getattr(child, "session_estimated_cost_usd", None)
        if _cost_usd is not None:
            with _quiet(None):
                complete_kwargs["cost_usd"] = float(_cost_usd)
        _safe_progress(self.child_progress_cb, "subagent.complete", **redact_child_result(complete_kwargs, force=False))

    def cleanup(self, *, heartbeat: _Heartbeat, child_pool: Any, leased_cred_id: Any, close_deferred: bool) -> None:
        """Finally-path teardown (idempotent, never raises). Order matters: stop heartbeat → drop registry entry →
        release credential lease → restore the parent's process-global tool names → detach from the parent's
        interrupt list → close the child (unless a timed-out worker still owns it) → pop the child's Relay scope if
        no turn is active."""
        child = self.child
        heartbeat.stop()

        # A tool worker that ignored the stop outlives the child's loop: its record stays live (cleanup pending)
        # and the tail below waits for that worker's exit. The result was already reported: no second completion.
        # (A timed-out run still inside its loop keeps the deferred-close path below.)
        worker_pending = bool(self.subagent_id) and not close_deferred and tool_workers_running(child) and hold_for_worker_exit(
            self.subagent_id, child)
        # Safe even if the child was never registered (ID missing on test doubles).
        retained = _unregister_subagent(self.subagent_id, agent=child, stopping=True) if (
            self.subagent_id and not worker_pending) else None

        if child_pool is not None and leased_cred_id is not None:
            with _quiet("Failed to release credential lease: %s"):
                child_pool.release_lease(leased_cred_id)

        # Restore the parent's tool names so the process-global is correct for
        # any subsequent execute_code calls or other consumers.
        from tools import schemas as tool_schemas
        saved_tool_names = getattr(child, "_delegate_saved_tool_names", None)
        if isinstance(saved_tool_names, list):
            tool_schemas._last_resolved_tool_names = list(saved_tool_names)

        _detach_child(self.parent_agent, child)

        # All session/task cleanup must finish before the same IDs can be reused by continue.
        def finish():
            # Child resource teardown (``child.close()``, its Relay scope) runs as the child's profile on every
            # path: the late worker-exit watcher and the deferred close run off-turn and inherit the parent's scope.
            from agent.subagents.routes import child_profile_scope
            with _quiet("Failed to enter child profile for cleanup: %s"), child_profile_scope(child):
                self.close_resources()
            with _quiet("Durable subagent stop record failed: %s"):
                from agent.subagents.resumable import record_stop, release_unstarted
                record_stop(self, self.final_entry)
                release_unstarted(child)  # a continue that failed before record_start: its claim goes back
            if self.subagent_id:
                _mark_subagent_resumable(self.subagent_id, retained)

        if worker_pending:
            subagent_id = self.subagent_id or ""  # worker_pending implies an id

            def finish_after_worker_exit():
                nonlocal retained
                retained = _unregister_subagent(subagent_id, agent=child, stopping=True)
                logger.info("subagent %s: its last tool worker exited %.1fs after the run settled; cleanup closed",
                            self.subagent_id, time.monotonic() - settled)
                finish()

            settled = time.monotonic()
            _after_tool_workers_exit(child, finish_after_worker_exit)
        elif close_deferred:
            _defer_close_after_timeout(child, self.deferred_future, cleanup=finish)
        else:
            finish()

    def close_resources(self) -> None:
        """Close only after the worker exits; continuation stays blocked through the entire tail."""
        child = self.child
        _close_child(child, "Failed to close child agent after delegation")
        # The child's execute_code kernels live exactly as long as the child (pinned against the LRU
        # cap while it runs); dispose them here so they never squat the cap after the child is gone.
        with _quiet("Failed to dispose child execute_code kernels: %s"):
            from tools.code_kernel import shutdown_kernels_for_delegated_child
            shutdown_kernels_for_delegated_child(str(getattr(child, "session_id", "") or ""))

        # The AIAgent turn boundary normally closes the child scope itself. This fallback covers failures before that
        # boundary starts, but must not pop a scope while a timed-out child worker is still unwinding.
        with _quiet("Failed to close child Relay session after delegation"):
            from agent import relay_runtime
            runtime = relay_runtime.get_runtime(create=False)
            child_session_id = str(getattr(child, "session_id", "") or "")
            child_turn_is_active = relay_runtime.SESSION_COORDINATOR.has_active_turn(
                profile_key=relay_runtime.current_profile_key(), session_id=child_session_id,
            )
            if runtime is not None and child_session_id and not child_turn_is_active:
                runtime.unregister_subagent({"child_session_id": child_session_id})
