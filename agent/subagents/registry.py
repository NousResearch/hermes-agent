"""Live-subagent registry + model-facing control plane (list/steer/stop) for delegate_task."""

from __future__ import annotations

import logging
import json
import threading
import time
from typing import Any, Dict, Iterator, List, Optional
from agent.interrupt_compat import request_hard_interrupt
from agent.subagents.live_log import show_transcript_paths
from agent.subagents.owner_identity import profile_home
from hermes_constants import hermes_home_key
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

class StoppedBeforeStart(Exception):
    """A stop by id won the race against this child's promotion to running: it must not start."""


def _stop_requested(agent: Any) -> bool:
    return getattr(agent, "_delegate_stop_requested", False) is True


def delegation_ids(record: dict[str, Any]) -> set[str]:
    """Every id its parent was given for a call or unit *record*'s child ran in (a resumed run adds one)."""
    return {str(i) for i in (*(record.get("delegation_ids") or ()), record.get("delegation_id"), record.get("unit_id")) if i}


def note_delegation_ids(subagent_id: Any, ids: set[str]) -> None:
    """Ids chosen after the child registered: its unit's, or the call's own when no live transcript named one."""
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id) if isinstance(subagent_id, str) else None
        if record is not None:
            record["delegation_ids"] = delegation_ids(record) | ids


def _register_subagent(record: dict[str, Any]) -> None:
    """Publish *record*. A ``running`` record whose child was already stopped by id raises
    :class:`StoppedBeforeStart` instead: the check and the write share the lock :func:`_request_stop` sets the
    flag under, so a stop either lands before (the run never starts) or sees the child running."""
    sid = record.get("subagent_id")
    if not sid:
        return
    record.setdefault("accepting_steer", True)
    with _active_subagents_lock:
        if record.get("status") == "running" and _stop_requested(record.get("agent")):
            raise StoppedBeforeStart(sid)
        # Group and ids are known when the call is dispatched: the run's own registration and a later continue keep them.
        earlier = _active_subagents.get(sid) or _recent_subagents.get(sid) or {}
        if earlier.get("group"):
            record.setdefault("group", earlier["group"])
        record["delegation_ids"] = delegation_ids(earlier) | delegation_ids(record)
        _active_subagents[sid] = record


def _claim_queued_start(subagent_id: Optional[str], agent: Any) -> bool:
    """Linearize a queued child's start against stop by id, BEFORE it acquires anything (credential lease,
    workspace, turn). False when a stop already landed: the run must not start. Otherwise its queued record is
    marked ``start_claimed`` so a later stop no longer promises that it never starts (it is stopped like a
    starting child instead)."""
    with _active_subagents_lock:
        if _stop_requested(agent):
            return False
        record = _active_subagents.get(subagent_id) if subagent_id else None
        if record is not None and record.get("agent") is agent and record.get("status") == "queued":
            record["start_claimed"] = True
        return True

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
        retained = {k: record.get(k) for k in (
            "goal", "delegation_id", "owner_agent_session_id", "owner_profile_home", "group", "task_index",
            "delegation_ids")}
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


def _forget_queued_subagent(subagent_id: Optional[str], agent: Any) -> None:
    """Drop the queued registration of a child that never started (exact agent identity; a running record is
    left to its run's own cleanup). Nothing ran, so nothing is retained for attribution or continue."""
    if not subagent_id:
        return
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
        if record is not None and record.get("agent") is agent and record.get("status") == "queued":
            _active_subagents.pop(subagent_id, None)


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

def _request_stop(
    subagent_id: str, *, agent: Any = None, surface: str = "TUI", by: str = "user",
) -> tuple[bool, bool]:
    """``(stopped, never_starts)``. The stop flag is set under the registry lock, so ``never_starts`` is a
    guarantee: the record was still queued and its run had not claimed its start (:func:`_claim_queued_start`),
    so that run will see the flag and never start. A starting run (claimed, still leasing its credential) is
    refused by :func:`_register_subagent` instead. *agent*: the child the caller authorized, stopped even if its
    public id now names another child (only its own queued record can make ``never_starts`` true). *by*: who asked
    (``user``: Stop button, /agents overlay, ``subagent.interrupt``; ``parent``: the owning model's own stop).
    ``_build_result_entry`` names it, so the parent does not re-dispatch cancelled work. It is stamped on the child
    because the loop clears its interrupt state on every exit path."""
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id) or {}
        found = record.get("agent")
        agent = found if agent is None else agent
        if agent is None:
            return False, False
        agent._delegate_stopped_by = by
        agent._delegate_stop_requested = True  # read where a run that never started settles its record
        never_starts = found is agent and record.get("status") == "queued" and not record.get("start_claimed")
    try:
        ok = bool(request_hard_interrupt(agent, f"Interrupted via {surface} ({subagent_id})"))
    except Exception as exc:  # the child's own interrupt hook: any failure leaves the stop flag set
        logger.debug("interrupt_child(%s) failed: %s", subagent_id, exc, exc_info=True)
        ok = False
    if never_starts:  # one waiting for a pool slot has no run to read the flag: its result is due now
        from agent.subagents.background import release_stopped_waiting  # health: allow PLC0415 -- background reaches this module through auto_resume
        release_stopped_waiting(agent)
    # A child that never starts is stopped by the flag alone, whatever its interrupt hook did.
    return ok or never_starts, never_starts


def interrupt_subagent(subagent_id: str) -> bool:
    """Request that one running subagent stop at its next iteration boundary
    (cooperative: the flag propagates to in-flight tools and recurses into
    grandchildren via AIAgent.interrupt()). True iff a matching subagent was found."""
    return _request_stop(subagent_id)[0]


def interrupt_child(agent: Any, subagent_id: str, *, source: str = "TUI") -> bool:
    """Stop the authorized child object even if its public id is reassigned."""
    if agent is None:  # nothing was authorized: never fall back to whatever the id names now
        return False
    return _request_stop(subagent_id, agent=agent, surface=source)[0]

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
    "goal_preview", "owner_profile_home", "start_claimed", "group",
    "delegation_ids",
})

def snapshot_started_at(record: dict[str, Any]) -> Optional[float]:
    """A record's start time for a viewer: None while it is queued (its registration time is not a start; the run
    re-registers it running with the real one)."""
    started = record.get("started_at")
    return None if record.get("status") == "queued" or not isinstance(started, (int, float)) else float(started)

def list_active_subagents() -> list[dict[str, Any]]:
    """Copy of the running subagent tree ({subagent_id, parent_id, depth, goal, model,
    started_at, tool_count, status, ...}); safe from any thread."""
    with _active_subagents_lock:
        return [{**{k: v for k, v in r.items() if k not in _PRIVATE_RECORD_KEYS}, "started_at": snapshot_started_at(r)}
                for r in _active_subagents.values()]

def _is_descendant_of(child_agent: Any, parent_agent: Any) -> bool:
    """True when *child_agent* sits below *parent_agent* in the spawn tree (:func:`ancestors`). Identity only — a
    parent may steer/stop its own children and grandchildren, never a sibling tree owned by another conversation."""
    return parent_agent is not None and any(a is parent_agent for a in ancestors(child_agent))

# Model-facing control actions accepted by delegate_task(action=...).
# "spawn" (or omitted) keeps the historical spawn semantics.
_CONTROL_ACTIONS = frozenset({"list", "steer", "stop"})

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

def _other_profiles_record(record: dict[str, Any], parent_agent: Any) -> bool:
    """True when the record names the profile that owns it and *parent_agent*'s store is another profile's. One
    process serves many profiles and a restored or copied store repeats session ids, so equal ids prove nothing
    across profiles."""
    owner_home, home = record.get("owner_profile_home"), profile_home(parent_agent)
    return bool(owner_home) and home is not None and hermes_home_key(home) != owner_home


def _owns_subagent_record(record: dict[str, Any], parent_agent: Any) -> bool:
    """True when *parent_agent*'s conversation owns this live-child record.

    Tier 1: identity — the ``_delegate_parent_ref`` weakref chain reaches
    *parent_agent* (fast path while the parent AIAgent survives the run). Tier 2:
    durable lineage — the record's immediate or retained ancestor owner matches the caller's
    ``session_id`` after resolving compression-rotation lineage on both sides, within one profile.
    Tier 2 exists because the identity chain is BRITTLE across parent rebuilds:
    the CLI sets ``self.agent = None`` mid-session (route change, credential
    refresh, /model, MoA one-shots) and builds a NEW AIAgent while the child keeps
    a weakref to the old one. Delivery routes by durable session id; control must
    use the same spine or running children go invisible/unsteerable.
    """
    if _is_descendant_of(record.get("agent"), parent_agent):
        return True
    if _other_profiles_record(record, parent_agent):
        return False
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

def _list_payload(parent_agent: Any, owed: Optional[dict[str, dict[str, Any]]] = None) -> dict[str, Any]:
    with _active_subagents_lock:
        records = list(_active_subagents.values())
    show_paths = show_transcript_paths()
    entries = []
    for r in records:
        if not _owns_subagent_record(r, parent_agent):
            continue
        started = snapshot_started_at(r)
        entries.append({
            "subagent_id": r.get("subagent_id"),
            "parent_id": r.get("parent_id"),
            "goal": r.get("goal"),
            "model": r.get("model"),
            "status": r.get("status"),
            "running_seconds": round(time.time() - started, 1) if isinstance(started, (int, float)) else None,
            "accepting_steer": bool(r.get("accepting_steer", False)),
            "live_transcript": getattr(r.get("agent"), "_live_transcript_path", None) if show_paths else None,
        })
    from agent.subagents.auto_resume import waiting_entries
    live = {e["subagent_id"] for e in entries}
    entries += [w for w in waiting_entries(parent_agent, owed) if w["subagent_id"] not in live]
    payload: dict[str, Any] = {"action": "list", "count": len(entries), "subagents": entries}
    if not entries:
        payload["note"] = (
            "No live subagents right now. Children that already finished "
            "have delivered (or will deliver) their results as normal "
            "completion messages — there is nothing to steer or stop."
        )
    return payload

def _handle_control_action(action: str, subagent_id: Optional[str], message: Optional[str], parent_agent: Any,
                           *, by: str = "parent") -> str:
    """Synchronous control plane for delegate_task: list/steer/stop. Runs in-turn (never backgrounded) over the same
    registry the TUI overlay drives, scoped so a conversation can only control its own spawn tree. ``subagent_id``
    also takes a group name or a delegation id: the action then covers every child of it (``group_control``)."""
    sid = (subagent_id or "").strip()
    if action == "list":
        from agent.subagents.group_control import list_status  # health: allow PLC0415 -- it builds on this module
        return list_status(parent_agent, sid)

    # steer / stop need a resolvable, owned target.
    if not sid:
        return tool_error(f"action='{action}' requires subagent_id (from the spawn dispatch response or action='list').")
    if action not in _CONTROL_OUTCOMES:
        return tool_error(f"Unknown action '{action}'. Use spawn, list, steer, stop, or continue.")
    if action == "steer" and not (message or "").strip():
        return tool_error("action='steer' requires a non-empty 'message' describing the course correction.")
    with _active_subagents_lock:
        live_child = sid in _active_subagents
    if not live_child:  # an exact live id goes straight to its child, which may be about to finish
        from agent.subagents.group_control import control_group  # health: allow PLC0415 -- it builds on this module
        grouped = control_group(action, sid, message, parent_agent, by=by)
        if grouped is not None:
            return grouped
    return control_child(action, sid, message, parent_agent, by=by)[1]


def control_child(action: str, sid: str, message: Optional[str], parent_agent: Any, *, by: str) -> tuple[str, str]:
    """Steer or stop one child: ``(outcome, tool result)``. The outcome is the one-word form a group reply lists."""
    with _active_subagents_lock:
        record = _active_subagents.get(sid)
    if record is None and action == "stop":
        from agent.subagents.auto_resume import dismiss  # health: allow PLC0415 -- auto_resume builds on this module
        dismissed = dismiss(parent_agent, sid)
        if dismissed == "dismissed":  # not running, waiting to resume: it never resumes, its pin is released
            return "will_not_resume", json.dumps({
                "action": "stop", "subagent_id": sid, "status": "dismissed",
                "note": "It will not resume automatically; its worktree is no longer kept."})
        if dismissed == "recorded":  # this conversation's own continue holds it and has not started it yet
            return "will_not_start", json.dumps({
                "action": "stop", "subagent_id": sid, "status": "stop_recorded",
                "note": "Your continue of it had not started: it will not run and "
                        "never resumes automatically. That continue reports that it did not run."})
        with _active_subagents_lock:  # it attached while its row was read: stop the running child itself
            record = _active_subagents.get(sid)
        if record is None and dismissed == "unavailable":
            return "stop_unconfirmed", tool_error(
                "Could not confirm Stop in the session store. The child may still run.")
    if record is None or not _owns_subagent_record(record, parent_agent):
        return "already_finished", tool_error(
            f"No live subagent '{sid}' in this conversation's spawn tree. It "
            "may have already finished (its result arrives as a normal "
            "completion message). Use action='list' to see live children."
        )
    status, note, failure = _CONTROL_OUTCOMES[action]
    if action == "steer" and record.get("status") == "queued":
        return "not_started_yet", tool_error(
            f"Subagent '{sid}' has not started yet and cannot take steering. Stop it "
            "and spawn a corrected task, or steer it once action='list' shows it running.")
    never_starts = False
    if action == "stop":
        ok, never_starts = _request_stop(sid, agent=record.get("agent"), by=by)
    else:
        ok = steer_subagent(sid, (message or "").strip())
    if ok and never_starts:
        note = "It had not started yet: it will never start, and the call reports it as not started."
    if ok:
        return "will_not_start" if never_starts else status, json.dumps(
            {"action": action, "subagent_id": sid, "status": status, "note": note}, ensure_ascii=False)
    return "too_late", tool_error(failure.format(sid=sid))

# action -> (success status, success note, failure error template)
_CONTROL_OUTCOMES = {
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
