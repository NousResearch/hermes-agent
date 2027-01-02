"""Runtime owner for per-session Swarm Mode state, persistence, and coordinator prompt contract.

All state transitions live in ``session_rules/swarm_mode.py``; this module owns persistence in
``sessions.model_config["swarm_mode"]`` and binding/unbinding the frozen per-turn snapshot on an
agent without altering the session's ``enabled_toolsets`` / ``disabled_toolsets`` ceiling.
"""

from __future__ import annotations

import logging
from typing import Any

from agent.delegation_context import is_delegated_child_context
from session_rules.swarm_mode import (
    KEY,
    SwarmRole,
    SwarmState,
    SwarmStatusWriteResult,
    SwarmToggleResult,
    SwarmTurnKind,
    SwarmTurnOutcome,
    SwarmTurnSnapshot,
    apply_status_update,
    begin_turn,
    complete_turn,
    toggle_swarm,
)

logger = logging.getLogger(__name__)

SWARM_COORDINATOR_BRIEF = (
    "## Swarm Mode (Coordinator)\n"
    "This session is in Swarm Mode. You coordinate work and speak for the results; you do not "
    "run direct execution tools yourself.\n"
    "- Delegate all file edits, shell commands, web lookups, and codebase checks with "
    "`delegate_task` (giving each worker a self-contained goal, context, and verification step).\n"
    "- Stay free: launch independent work without blocking or polling; results arrive as wake turns.\n"
    "- On user turns, always reply directly to the user (acknowledge in one line when launching work).\n"
    "- On worker completion wakes, wait until related workers finish before reporting one combined "
    "outcome; if nothing needs to be reported yet, respond with `NO_REPLY`."
)

SWARM_NUDGE_PROMPT = (
    "[Swarm Mode: your previous reply to the user produced no visible message. "
    "Answer the user's message directly now.]"
)


def _store_interface(db: Any, persistence: Any) -> Any:
    from agent.agent_init_session import writer_interface
    from persistence_assembly import Persistence

    return writer_interface(persistence, db) or (db if isinstance(db, Persistence) else None)


def load_state(db: Any, session_id: str | None, *, persistence: Any = None) -> SwarmState:
    """Load the session's persisted ``SwarmState`` (defaults to standard mode on absence)."""
    if not session_id or (db is None and persistence is None):
        return SwarmState()
    try:
        store = _store_interface(db, persistence)
        if store is not None:
            raw = store.sessions.get_model_config_value(session_id, KEY)
        elif db is not None and hasattr(db, "get_session_model_config_value"):
            raw = db.get_session_model_config_value(session_id, KEY)
        else:
            return SwarmState()
        return SwarmState.from_stored(raw)
    except Exception:
        logger.debug("swarm_mode: failed to load state for %s", session_id, exc_info=True)
        return SwarmState()


def _save_state(db: Any, session_id: str | None, state: SwarmState, *, persistence: Any = None) -> bool:
    """Persist ``state`` at the conversation's compression tip."""
    if not session_id or (db is None and persistence is None):
        return False
    patch = {KEY: state.to_stored()}
    try:
        store = _store_interface(db, persistence)
        if store is not None:
            if hasattr(store.sessions, "patch_model_config_at_tip"):
                store.sessions.patch_model_config_at_tip(session_id, patch)
            else:
                store.sessions.patch_model_config(session_id, patch)
            return True
        if db is not None:
            if hasattr(db, "patch_model_config_at_tip"):
                db.patch_model_config_at_tip(session_id, patch)
            elif hasattr(db, "patch_session_model_config"):
                db.patch_session_model_config(session_id, patch)
            else:
                return False
            return True
    except Exception:
        logger.debug("swarm_mode: failed to persist state for %s", session_id, exc_info=True)
    return False


def _agent_persistence(agent: Any) -> tuple[Any, Any, str | None]:
    from agent.agent_init_session import agent_interface

    db = getattr(agent, "_session_db", None)
    persistence = agent_interface(agent)
    session_id = getattr(agent, "session_id", None)
    return db, persistence, session_id if isinstance(session_id, str) and session_id else None


def toggle_session(
    db: Any,
    session_id: str | None,
    enabled: bool,
    *,
    persistence: Any = None,
) -> SwarmToggleResult:
    """Toggle swarm mode for a session without starting a turn."""
    target: SwarmRole = "swarm" if enabled else "standard"
    current = load_state(db, session_id, persistence=persistence)
    result = toggle_swarm(current, target)
    if result.changed:
        _save_state(db, session_id, result.state, persistence=persistence)
    return result


def set_pending_turn_kind(agent: Any, turn_kind: SwarmTurnKind) -> None:
    """Mark the turn kind for the next ``bind_turn_swarm_state`` call on *agent*."""
    if agent is not None:
        agent._swarm_pending_turn_kind = turn_kind


def active_turn_snapshot(agent: Any) -> SwarmTurnSnapshot | None:
    """The frozen ``SwarmTurnSnapshot`` for *agent*'s current turn, or None."""
    snap = getattr(agent, "_swarm_turn_snapshot", None)
    return snap if isinstance(snap, SwarmTurnSnapshot) else None


def is_swarm_turn(agent: Any) -> bool:
    """True when *agent*'s current turn is frozen in swarm mode."""
    snap = active_turn_snapshot(agent)
    return snap is not None and snap.is_swarm


def bind_turn_swarm_state(agent: Any, *, turn_kind: SwarmTurnKind | None = None) -> SwarmTurnSnapshot | None:
    """Freeze swarm mode for one turn at the turn prologue. Skips delegated children."""
    if agent is None:
        return None
    if is_delegated_child_context() or (getattr(agent, "_delegate_depth", 0) or 0) > 0:
        agent._swarm_turn_snapshot = None
        return None

    pending_kind = getattr(agent, "_swarm_pending_turn_kind", "user")
    agent._swarm_pending_turn_kind = "user"
    resolved_kind: SwarmTurnKind = (
        turn_kind
        if turn_kind in ("user", "worker_wake", "nudge")
        else (pending_kind if pending_kind in ("user", "worker_wake", "nudge") else "user")
    )

    db, persistence, session_id = _agent_persistence(agent)
    live = load_state(db, session_id, persistence=persistence)
    compaction_gen = getattr(getattr(agent, "context_compressor", None), "compression_count", 0) or 0
    next_state, snapshot = begin_turn(live, turn_kind=resolved_kind, compaction_gen=compaction_gen)
    if next_state != live:
        _save_state(db, session_id, next_state, persistence=persistence)
    agent._swarm_turn_snapshot = snapshot
    return snapshot


def swarm_system_prompt_addition(agent: Any) -> str:
    """Stable coordinator brief appended to the effective system prompt during swarm turns."""
    snap = active_turn_snapshot(agent)
    return SWARM_COORDINATOR_BRIEF if snap is not None and snap.is_swarm else ""


def update_session_status(agent: Any, text: str) -> SwarmStatusWriteResult:
    """Write sidebar status after re-checking live session state at the effect boundary."""
    snapshot = active_turn_snapshot(agent)
    db, persistence, session_id = _agent_persistence(agent)
    live = load_state(db, session_id, persistence=persistence)
    result = apply_status_update(live, snapshot, text)
    if result.accepted and result.state != live:
        _save_state(db, session_id, result.state, persistence=persistence)
    return result


def swarm_tool_block_reason(agent: Any, tool_name: str) -> str | None:
    """Return the coordinator refusal reason if *tool_name* is blocked on this swarm turn, else None."""
    from session_rules.swarm_mode import decide_tool_call

    decision = decide_tool_call(active_turn_snapshot(agent), tool_name)
    return None if decision.allowed else decision.reason


def handle_swarm_command(
    db: Any,
    session_id: str | None,
    arg: str,
    *,
    persistence: Any = None,
) -> str:
    """Single owner for ``/swarm [on|off|status]`` user-facing command output."""
    if not session_id:
        return "Swarm mode requires an active session."
    sub = (arg or "").strip().lower()
    if sub in ("", "status"):
        state = load_state(db, session_id, persistence=persistence)
        status_line = f" (status: {state.sidebar_status})" if state.sidebar_status else ""
        return f"Swarm mode is {'ON' if state.role == 'swarm' else 'OFF'}{status_line}."
    if sub in ("on", "enable", "true"):
        res = toggle_session(db, session_id, True, persistence=persistence)
        return (
            "Swarm mode enabled for this session (takes effect on the next turn; workers keep full tools)."
            if res.changed
            else "Swarm mode is already ON for this session."
        )
    if sub in ("off", "disable", "false"):
        res = toggle_session(db, session_id, False, persistence=persistence)
        return (
            "Swarm mode disabled for this session (takes effect on the next turn; running workers continue)."
            if res.changed
            else "Swarm mode is already OFF for this session."
        )
    return "Usage: /swarm [on|off|status]"


def finish_turn_swarm_state(
    agent: Any,
    *,
    user_visible_sent: bool,
    interrupted_or_failed: bool,
) -> SwarmTurnOutcome | None:
    """Settle swarm turn state against live persisted role and clear the per-turn snapshot."""
    if agent is None:
        return None
    snapshot = active_turn_snapshot(agent)
    agent._swarm_turn_snapshot = None
    if snapshot is None or not snapshot.is_swarm:
        return None
    db, persistence, session_id = _agent_persistence(agent)
    live = load_state(db, session_id, persistence=persistence)
    next_state, outcome = complete_turn(
        live,
        snapshot,
        user_visible_sent=user_visible_sent,
        interrupted_or_failed=interrupted_or_failed,
    )
    if next_state != live:
        _save_state(db, session_id, next_state, persistence=persistence)
    return outcome
