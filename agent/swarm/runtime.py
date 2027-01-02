"""Runtime owner for per-session Swarm Mode persistence and turn binding.

Pure state rules live in ``session_rules/swarm_mode.py``; this module owns persistence in
``sessions.model_config["swarm_mode"]`` and binding/unbinding the frozen per-turn snapshot on an
agent without altering the session's ``enabled_toolsets`` / ``disabled_toolsets`` ceiling.
"""

from __future__ import annotations

import logging
import time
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
    decide_tool_call,
    mark_work_reviewed,
    record_worker_progress,
    set_budget,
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
    "- On worker completion wakes, group related workers by topic before reporting one combined "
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
            writer = getattr(store.sessions, "patch_model_config_at_tip", store.sessions.patch_model_config)
            writer(session_id, patch)
            return True
        if db is not None and hasattr(db, "patch_session_model_config"):
            db.patch_session_model_config(session_id, patch)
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


def set_session_budget(
    db: Any,
    session_id: str | None,
    budget_usd: float | None,
    *,
    persistence: Any = None,
) -> SwarmState:
    """Persist an optional per-session swarm spend ceiling."""
    current = load_state(db, session_id, persistence=persistence)
    updated = set_budget(current, budget_usd)
    if updated != current:
        _save_state(db, session_id, updated, persistence=persistence)
    return updated


def record_session_worker_progress(
    db: Any,
    session_id: str | None,
    *,
    task_id: str,
    topic: str | None = None,
    completed: bool = False,
    steps: int = 0,
    cost_usd: float = 0.0,
    tokens: int = 0,
    persistence: Any = None,
) -> SwarmState:
    """Persist progress/completion and cost facts for one delegated worker."""
    current = load_state(db, session_id, persistence=persistence)
    updated = record_worker_progress(
        current,
        task_id=task_id,
        topic=topic,
        completed=completed,
        steps=steps,
        cost_usd=cost_usd,
        tokens=tokens,
    )
    if updated != current:
        _save_state(db, session_id, updated, persistence=persistence)
    return updated


def mark_session_work_reviewed(
    db: Any,
    session_id: str | None,
    *,
    task_id: str | None = None,
    topic: str | None = None,
    now: float | None = None,
    persistence: Any = None,
) -> SwarmState:
    """Mark matching unreviewed deliverables as reviewed."""
    current = load_state(db, session_id, persistence=persistence)
    updated = mark_work_reviewed(
        current,
        read_at=time.time() if now is None else now,
        task_id=task_id,
        topic=topic,
    )
    if updated != current:
        _save_state(db, session_id, updated, persistence=persistence)
    return updated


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

    pending = getattr(agent, "_swarm_pending_turn_kind", "user")
    agent._swarm_pending_turn_kind = "user"
    resolved: SwarmTurnKind = (
        turn_kind
        if turn_kind in ("user", "worker_wake", "nudge")
        else (pending if pending in ("user", "worker_wake", "nudge") else "user")
    )
    db, persistence, session_id = _agent_persistence(agent)
    live = load_state(db, session_id, persistence=persistence)
    compaction_gen = getattr(getattr(agent, "context_compressor", None), "compression_count", 0) or 0
    next_state, snapshot = begin_turn(live, turn_kind=resolved, compaction_gen=compaction_gen)
    if next_state != live:
        _save_state(db, session_id, next_state, persistence=persistence)
    agent._swarm_turn_snapshot = snapshot
    return snapshot


def swarm_system_prompt_addition(agent: Any) -> str:
    """Stable coordinator brief appended to the effective system prompt during swarm turns."""
    snap = active_turn_snapshot(agent)
    return SWARM_COORDINATOR_BRIEF if snap is not None and snap.is_swarm else ""


def swarm_tool_block_reason(agent: Any, tool_name: str) -> str | None:
    """Return the coordinator refusal reason if *tool_name* is blocked on this swarm turn, else None."""
    decision = decide_tool_call(active_turn_snapshot(agent), tool_name)
    return None if decision.allowed else decision.reason


def update_session_status(agent: Any, text: str) -> SwarmStatusWriteResult:
    """Write sidebar status after re-checking live session state at the effect boundary."""
    snapshot = active_turn_snapshot(agent)
    db, persistence, session_id = _agent_persistence(agent)
    live = load_state(db, session_id, persistence=persistence)
    result = apply_status_update(live, snapshot, text)
    if result.accepted and result.state != live:
        _save_state(db, session_id, result.state, persistence=persistence)
    return result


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
