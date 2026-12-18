"""Live-subagent registry + model-facing control plane (list/steer/stop) for delegate_task."""

from __future__ import annotations

import logging
import json
import threading
import time
from typing import Any, Dict, Iterator, List, Optional
from agent.interrupt_compat import request_hard_interrupt
from agent.subagents import config as subagent_config
from tools.registry import tool_error

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

_spawn_pause_lock = threading.Lock()
_spawn_paused: bool = False
_active_subagents_lock = threading.Lock()
# subagent_id -> mutable record tracking the live child agent.  Stays only
# for the lifetime of the run; _run_single_child is the owner.
_active_subagents: dict[str, dict[str, Any]] = {}
# subagent_id -> {goal, delegation_id, owner_agent_session_id, resume?} retained AFTER the child finishes (bounded FIFO;
# ``resume`` is what action='continue' rebuilds a delegate_task child from, see ``_resume_spec``).
# Child-started background processes routinely outlive the child (its npm ci with notify_on_complete=true finishes
# after the summary was delivered); their completion notifications reach the parent via the shared completion_queue
# and need delegation attribution even though the live registry entry is gone.
_RECENT_SUBAGENTS_CAP = 200
_recent_subagents: dict[str, dict[str, Any]] = {}

MAX_ANCESTOR_HOPS = 8  # spawn-tree depth every ancestor walk stops at


def ancestors(agent: Any) -> Iterator[Any]:
    """*agent*'s live spawn-tree ancestors, nearest first, over the ``_delegate_parent_ref`` weakref chain stamped at
    build time; stops at a dead or missing parent or after :data:`MAX_ANCESTOR_HOPS`."""
    cur = agent
    for _ in range(MAX_ANCESTOR_HOPS):
        ref = getattr(cur, "_delegate_parent_ref", None)
        cur = ref() if callable(ref) else None
        if cur is None:
            return
        yield cur


def ancestor_session_ids(agent: Any) -> set[str]:
    """Session ids of *agent*'s live spawn-tree ancestors (see :func:`ancestors`)."""
    return {sid for a in ancestors(agent) if isinstance(sid := getattr(a, "session_id", None), str) and sid}

def get_subagent_attribution(task_id: Optional[str]) -> Optional[dict[str, Any]]:
    """``{subagent_id, goal, delegation_id}`` for a process task_id that belongs to a live or recently-finished child
    (children run their terminal sessions under ``task_id == subagent_id``), else None."""
    if not task_id or not isinstance(task_id, str):
        return None
    with _active_subagents_lock:
        record = _active_subagents.get(task_id) or _recent_subagents.get(task_id)
    if record is None:
        return None
    return {"subagent_id": task_id, "goal": record.get("goal"), "delegation_id": record.get("delegation_id")}

def set_spawn_paused(paused: bool) -> bool:
    """Globally block/unblock NEW delegate_task spawns (active children keep running). Returns the new state."""
    global _spawn_paused
    with _spawn_pause_lock:
        _spawn_paused = bool(paused)
        return _spawn_paused

def is_spawn_paused() -> bool:
    with _spawn_pause_lock:
        return _spawn_paused

def _register_subagent(record: dict[str, Any]) -> None:
    sid = record.get("subagent_id")
    if not sid:
        return
    record.setdefault("accepting_steer", True)
    with _active_subagents_lock:
        _active_subagents[sid] = record

def _unregister_subagent(subagent_id: str, *, agent: Any = None, stopping: bool = False) -> Optional[dict[str, Any]]:
    """Retain attribution and trusted owners; cleanup callers hold readiness at stopping until resources close."""
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
        if record is None or not (agent is None or record.get("agent") is agent):
            return
        _active_subagents.pop(subagent_id, None)
        sid = record.get("subagent_id")
        if not sid:
            return
        retained = {k: record.get(k) for k in ("goal", "delegation_id", "owner_agent_session_id")}
        owners = set()
        prev = _recent_subagents.get(sid)
        if prev is not None:
            owners.update(owner for owner in prev.get("ancestor_owner_session_ids", ()) if owner)
            if prev.get("owner_agent_session_id"):
                owners.add(prev["owner_agent_session_id"])
        owners |= ancestor_session_ids(record.get("agent"))
        retained["ancestor_owner_session_ids"] = owners
        retained["state"] = "stopping" if stopping else "resumable"
        _recent_subagents[sid] = retained
        resume = _resume_spec(record)
        if resume is not None:
            _recent_subagents[sid]["resume"] = resume
        while len(_recent_subagents) > _RECENT_SUBAGENTS_CAP:
            _recent_subagents.pop(next(iter(_recent_subagents)), None)
        return retained


def _mark_subagent_resumable(subagent_id: str, retained: Optional[dict[str, Any]]) -> None:
    """Publish readiness only for this cleanup's retained generation, never a replacement run."""
    with _active_subagents_lock:
        if retained is not None and _recent_subagents.get(subagent_id) is retained:
            retained["state"] = "resumable"

def _resume_spec(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Route, toolsets, goal/context (its system prompt), model and the session holding its transcript: what
    action='continue' rebuilds a finished child from. None for children delegate_task did not build (no route
    stamped by ``_build_children``) and for children without a session id."""
    child = record.get("agent")
    build = getattr(child, "_delegate_resume", None)
    session_id = getattr(child, "session_id", None)
    if not isinstance(build, dict) or "route" not in build or not isinstance(session_id, str) or not session_id:
        return None
    return {**build, "session_id": session_id, "model": record.get("model")}

def _close_subagent_steering(subagent_id: str, agent: Any) -> Optional[str]:
    """Atomically close steer acceptance and drain its final durable artifact. ``steer_subagent`` holds the same
    registry lock through ``agent.steer``, so either acceptance wins and this drain sees its exact text, or closure
    wins and the caller is rejected. Exact agent identity prevents a finishing child with a recycled public id from
    closing its replacement."""
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
        if record is None or record.get("agent") is not agent:
            return None
        record["accepting_steer"] = False
        drain = getattr(agent, "_drain_pending_steer", None)
        if not callable(drain):
            return None
        try:
            pending = drain()
        except Exception as exc:
            logger.debug("final steer drain for %s failed: %s", subagent_id, exc)
            return None
        return pending if isinstance(pending, str) and pending.strip() else None

def interrupt_subagent(subagent_id: str) -> bool:
    """Request that one running subagent stop at its next iteration boundary
    (cooperative: the flag propagates to in-flight tools and recurses into
    grandchildren via AIAgent.interrupt()). True iff a matching subagent was found."""
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
    agent = record.get("agent") if record else None
    if agent is None:
        return False
    agent._delegate_stop_requested = True  # read where a run that never started settles its record
    try:
        return bool(request_hard_interrupt(agent, f"Interrupted via TUI ({subagent_id})"))
    except Exception as exc:
        logger.debug("interrupt_subagent(%s) failed: %s", subagent_id, exc)
        return False

def _subagent_transport_matches(record, transport) -> bool:
    """Authority follows the owning session's LIVE transport slot, read at check time.

    ``owner_transport`` on the record is only the capture-time marker that a gateway session
    commissioned the child (``None`` = no RPC authority ever). The slot is authoritative because
    every reattach path (prompt.submit, queued drain, resume, activate, viewer failover) already
    mutates it; a per-record copy needed a matching registry sync at each of those sites and two
    were missed (#106663). Records whose owner is not a session dict keep the exact-object rule."""
    from tui_gateway.transport import FanoutTransport

    if record.get("owner_transport") is None:
        return False
    owner = record.get("owner_session_record")
    bound = owner.get("transport") if isinstance(owner, dict) else record.get("owner_transport")
    return bound is transport or (isinstance(bound, FanoutTransport) and bound.contains(transport))


def steer_subagent(
    subagent_id: str, text: str, *, owner_session_id: Optional[str] = None, owner_transport: Any = None,
    owner_session_record: Any = None,
) -> bool:
    """Queue steering text into a running subagent without stopping it.

    AIAgent.steer() queues the text; the child receives it as a user message after its current tool calls, which are
    never cut. True iff the text was QUEUED while the child still accepted work; False for unknown/closed id,
    ownership mismatch, no live agent, or empty text. ``owner_session_id=None`` keeps the in-process helper contract;
    gateway callers must pass exact authority. Acceptance and completion are linearized by the registry lock: if
    acceptance wins but no delivery boundary remains, the text lands in the entry as ``missed_steer``.
    """
    if not text or not text.strip():
        return False
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
        if not record or not record.get("accepting_steer", False):
            return False
        if owner_session_id is not None and (
            record.get("owner_session_id") != owner_session_id
            or owner_transport is None
            or not _subagent_transport_matches(record, owner_transport)
            or owner_session_record is None
            or record.get("owner_session_record") is not owner_session_record
        ):
            return False
        agent = record.get("agent")
        if agent is None:
            return False
        try:
            return bool(agent.steer(text))
        except Exception as exc:
            logger.debug("steer_subagent(%s) failed: %s", subagent_id, exc)
            return False

def _capture_gateway_steer_authority(owner_session_id: Optional[str]) -> tuple[Any, Any]:
    """Exact request transport + live session generation, if any — an in-process
    bridge, not a serializable capability. Non-gateway hosts get ``(None, None)``."""
    if not owner_session_id:
        return None, None
    try:
        from tui_gateway.server import _current_session_steer_authority
        return _current_session_steer_authority(owner_session_id)
    except Exception:
        return None, None

# Registry record fields never exposed to the TUI/RPC snapshot.
_PRIVATE_RECORD_KEYS = frozenset({
    "agent", "owner_session_id", "owner_transport", "owner_session_record", "accepting_steer",
    "goal_preview", "owner_profile_home",
})

def list_active_subagents() -> list[dict[str, Any]]:
    """Copy of the running subagent tree ({subagent_id, parent_id, depth, goal, model,
    started_at, tool_count, status, ...}); safe from any thread."""
    with _active_subagents_lock:
        return [{k: v for k, v in r.items() if k not in _PRIVATE_RECORD_KEYS} for r in _active_subagents.values()]

def _is_descendant_of(child_agent: Any, parent_agent: Any) -> bool:
    """True when *child_agent* sits below *parent_agent* in the spawn tree (:func:`ancestors`). Identity only — a
    parent may steer/stop its own children and grandchildren, never a sibling tree owned by another conversation."""
    return parent_agent is not None and any(a is parent_agent for a in ancestors(child_agent))

# Model-facing control actions accepted by delegate_task(action=...).
# "spawn" (or omitted) keeps the historical spawn semantics.
_CONTROL_ACTIONS = frozenset({"list", "steer", "stop", "drain"})

_DRAIN_NOTICE = (
    "[DRAIN REQUESTED by your parent: a handoff is planned. Start no new work and make no tool calls beyond what "
    "wrapping up needs. Within {deadline:.0f} seconds, reply with your final answer listing (1) what you finished, "
    "with evidence, and (2) what remains undone. If something prevents a clean stop, say what. After the deadline "
    "you are stopped.]"
)


def drain_subagent(subagent_id: str, deadline_seconds: float) -> bool:
    """Ask one running child to wrap up: queue the drain notice, close steer acceptance (nothing new enters after the
    handoff starts, a second drain included), and arm a bounded stop. The child's own final answer IS the
    acknowledgment; past the deadline it is hard-stopped and its entry says ``drain.status == "overdue"``. A
    ``stop`` meanwhile preempts the drain at once. False when the child is unknown, finishing or already draining."""
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
        if record is None:
            return False
        agent = record.get("agent")
        if agent is None or not record.get("accepting_steer", False) or getattr(agent, "_delegate_drain", None):
            return False
        try:
            if not agent.steer(_DRAIN_NOTICE.format(deadline=deadline_seconds)):
                return False
        except Exception:  # a child's steer hook is arbitrary code: a failure refuses the drain, never the turn
            logger.debug("drain_subagent(%s) failed", subagent_id, exc_info=True)
            return False
        record["accepting_steer"] = False
        record["status"] = "draining"
        agent._delegate_drain = {"status": "requested", "requested_at": time.time(), "deadline_seconds": deadline_seconds}

    def _overdue() -> None:
        with _active_subagents_lock:
            live = _active_subagents.get(subagent_id)
            if live is None or live.get("agent") is not agent:
                return  # finished (or replaced) in time
            agent._delegate_drain["status"] = "overdue"
        interrupt_subagent(subagent_id)

    timer = threading.Timer(deadline_seconds, _overdue)
    timer.daemon = True
    timer.start()
    return True


def drain_report(agent: Any) -> Optional[dict[str, Any]]:
    """Completion-entry view of a drain on *agent*: ``completed`` if it finished before the deadline."""
    drain = getattr(agent, "_delegate_drain", None)
    if not isinstance(drain, dict):
        return None
    status = "overdue" if drain.get("status") == "overdue" else "completed"
    return {"status": status, "deadline_seconds": drain.get("deadline_seconds")}

def _resolve_session_lineage(session_id: Optional[str], parent_agent: Any) -> str:
    """Tip of a session id's compression lineage via the parent's storage handle (best-effort; input unchanged when
    unavailable) so a delegation dispatched before a compression rotation still matches the rotated parent."""
    sid = str(session_id or "")
    persistence = getattr(parent_agent, "persistence", None)
    if not sid or persistence is None:
        return sid
    try:
        resolved = persistence.lineage.resolve_resume_target(sid)
        return str(resolved) if resolved else sid
    except Exception:
        return sid

def _owns_subagent_record(record: dict[str, Any], parent_agent: Any) -> bool:
    """True when *parent_agent*'s conversation owns this live-child record.

    Tier 1: identity — the ``_delegate_parent_ref`` weakref chain reaches
    *parent_agent* (fast path while the parent AIAgent survives the run). Tier 2:
    durable lineage — the record's immediate or retained ancestor owner matches the caller's
    ``session_id`` after resolving compression-rotation lineage on both sides.
    Tier 2 exists because the identity chain is BRITTLE across parent rebuilds:
    the CLI sets ``self.agent = None`` mid-session (route change, credential
    refresh, /model, MoA one-shots) and builds a NEW AIAgent while the child keeps
    a weakref to the old one. Delivery routes by durable session id; control must
    use the same spine or running children go invisible/unsteerable.
    """
    if _is_descendant_of(record.get("agent"), parent_agent):
        return True
    owners = set(record.get("ancestor_owner_session_ids") or ())
    owners.add(str(record.get("owner_agent_session_id") or ""))
    owners.discard("")
    parent_sid = str(getattr(parent_agent, "session_id", "") or "")
    if not owners or not parent_sid:
        return False
    if parent_sid in owners:
        return True
    # Compression rotation on either side: compare lineage tips.
    tips = {parent_sid, _resolve_session_lineage(parent_sid, parent_agent)}
    return any(_resolve_session_lineage(owner_sid, parent_agent) in tips for owner_sid in owners)

def _list_payload(parent_agent: Any) -> dict[str, Any]:
    with _active_subagents_lock:
        records = list(_active_subagents.values())
    entries = []
    for r in records:
        if not _owns_subagent_record(r, parent_agent):
            continue
        started = r.get("started_at")
        entries.append({
            "subagent_id": r.get("subagent_id"),
            "parent_id": r.get("parent_id"),
            "goal": r.get("goal"),
            "model": r.get("model"),
            "status": r.get("status"),
            "running_seconds": round(time.time() - started, 1) if isinstance(started, (int, float)) else None,
            "accepting_steer": bool(r.get("accepting_steer", False)),
            "live_transcript": getattr(r.get("agent"), "_live_transcript_path", None),
        })
    from agent.subagents.auto_resume import waiting_entries
    live = {e["subagent_id"] for e in entries}
    entries += [w for w in waiting_entries(parent_agent) if w["subagent_id"] not in live]
    payload: dict[str, Any] = {"action": "list", "count": len(entries), "subagents": entries}
    if not entries:
        payload["note"] = (
            "No live subagents right now. Children that already finished "
            "have delivered (or will deliver) their results as normal "
            "completion messages — there is nothing to steer or stop."
        )
    return payload

def _handle_control_action(action: str, subagent_id: Optional[str], message: Optional[str], parent_agent: Any) -> str:
    """Synchronous control plane for delegate_task: list/steer/stop. Runs in-turn (never backgrounded) over the same
    registry the TUI overlay drives, scoped so a conversation can only control its own spawn tree."""
    if action == "list":
        return json.dumps(_list_payload(parent_agent), ensure_ascii=False)

    # steer / stop need a resolvable, owned target.
    sid = (subagent_id or "").strip()
    if not sid:
        return tool_error(f"action='{action}' requires subagent_id (from the spawn dispatch response or action='list').")
    with _active_subagents_lock:
        record = _active_subagents.get(sid)
    if record is None and action == "stop":
        from agent.subagents.auto_resume import dismiss
        dismissed = dismiss(parent_agent, sid)
        if dismissed == "dismissed":  # not running, waiting to resume: it never resumes, its pin is released
            return json.dumps({"action": "stop", "subagent_id": sid, "status": "dismissed",
                               "note": "It will not resume automatically; its worktree is no longer kept."})
        if dismissed == "recorded":  # this conversation's own continue holds it and has not started it yet
            return json.dumps({"action": "stop", "subagent_id": sid, "status": "stop_recorded",
                               "note": "Your continue of it is starting: if that continue is refused it ends "
                                       "stopped and never resumes automatically; if it starts, stop it again."})
    if record is None or not _owns_subagent_record(record, parent_agent):
        return tool_error(
            f"No live subagent '{sid}' in this conversation's spawn tree. It "
            "may have already finished (its result arrives as a normal "
            "completion message). Use action='list' to see live children."
        )
    if action == "steer" and not (message or "").strip():
        return tool_error("action='steer' requires a non-empty 'message' describing the course correction.")
    outcome = _CONTROL_OUTCOMES.get(action)
    if outcome is None:
        return tool_error(f"Unknown action '{action}'. Use spawn, list, steer, stop, drain, or continue.")
    status, note, failure = outcome
    if action == "drain":
        deadline = subagent_config._get_drain_timeout()
        ok = drain_subagent(sid, deadline)
        note = note.format(deadline=deadline)
    else:
        ok = interrupt_subagent(sid) if action == "stop" else steer_subagent(sid, message.strip())
    if ok:
        return json.dumps({"action": action, "subagent_id": sid, "status": status, "note": note}, ensure_ascii=False)
    return tool_error(failure.format(sid=sid))

# action -> (success status, success note, failure error template)
_CONTROL_OUTCOMES = {
    "drain": (
        "drain_requested",
        "The subagent was asked to start no new work and to report what it finished and what remains, within "
        "{deadline:.0f}s; it now refuses further steering. Its completion entry carries drain.status 'completed', "
        "or 'overdue' if it had to be stopped at the deadline. action='stop' still ends it at once.",
        "Could not drain '{sid}': it is already draining, finishing, or finished. Its result arrives as a normal "
        "completion message; action='stop' still ends a running child at once.",
    ),
    "stop": (
        "interrupt_requested",
        "The subagent stops at its next iteration boundary (in-flight tool calls are asked to cancel). Its "
        "partial result still re-enters the conversation as a completion message — do not wait or poll.",
        "Could not interrupt '{sid}' — it likely finished in the last "
        "moment. Its result arrives as a normal completion message.",
    ),
    "steer": (
        "queued",
        "Steering text queued. The subagent sees it as a user message after its current tool calls, which are "
        "never cut. If the child finishes before a delivery boundary remains, the text is reported back as "
        "missed_steer in its completion entry.", "Subagent '{sid}' is no longer accepting steering (finishing or "
        "already finished). Its result arrives as a normal completion "
        "message; once it has, action='continue' with this subagent_id gives it a follow-up.",
    ),
}
