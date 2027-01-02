"""Runtime owner for per-session Swarm Mode persistence, turn binding, and shared settlement.

Pure state rules live in ``session_rules/swarm_mode.py``; this module owns tip-resolved
persistence in ``sessions.model_config["swarm_mode"]`` and per-turn binding/settlement without
mutating ``effective_system_prompt``, ``agent.tools``, or ``enabled_toolsets`` (preserving prompt
caches, forks, and worker capability ceilings).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from agent.delegation_context import is_delegated_child_context
from session_rules.swarm_mode import (
    KEY,
    SwarmRole,
    SwarmState,
    SwarmToggleResult,
    SwarmTurnKind,
    SwarmTurnOutcome,
    SwarmTurnSnapshot,
    begin_turn,
    complete_turn,
    decide_tool_call,
    toggle_swarm,
)

logger = logging.getLogger(__name__)

SWARM_COORDINATOR_BRIEF = (
    "[Swarm Mode — Coordinator]\n"
    "This session is in Swarm Mode. You coordinate work and speak for the results; direct "
    "execution tools are blocked for the coordinator.\n"
    "- Delegate file edits, shell commands, web lookups, and codebase checks with `delegate_task` "
    "(give each worker a self-contained goal, context, and verification step).\n"
    "- Stay free: launch independent work without polling; results arrive as wake turns.\n"
    "- On user turns, always reply directly to the user.\n"
    "- On worker completion wakes, wait for related workers before sending one combined outcome; "
    "if nothing needs to be reported yet, respond with `NO_REPLY`."
)

SWARM_TURN_REMINDER = (
    "[Swarm Mode: coordinate via `delegate_task`; direct execution tools are blocked. "
    "Reply directly on user turns, or respond with `NO_REPLY` on quiet worker wakes.]"
)

SWARM_NUDGE_PROMPT = (
    "[Swarm Mode: your previous reply to the user produced no visible message. "
    "Answer the user's message directly now.]"
)


def _store_interface(db: Any, persistence: Any) -> Any:
    from agent.agent_init_session import writer_interface
    from persistence_assembly import Persistence

    return writer_interface(persistence, db) or (db if isinstance(db, Persistence) else None)


def _resolve_tip(store: Any, db: Any, session_id: str) -> str:
    """Resolve the active compression tip so reads and writes target the same row."""
    try:
        if store is not None and hasattr(store, "lineage"):
            return store.lineage.tip(session_id) or session_id
        if db is not None and hasattr(db, "get_compression_tip"):
            return db.get_compression_tip(session_id) or session_id
    except Exception:
        logger.debug("swarm_mode: tip lookup failed for %s", session_id, exc_info=True)
    return session_id


def load_state(db: Any, session_id: str | None, *, persistence: Any = None) -> SwarmState:
    """Load the session's persisted ``SwarmState`` from its compression tip."""
    if not session_id or (db is None and persistence is None):
        return SwarmState()
    try:
        store = _store_interface(db, persistence)
        tip = _resolve_tip(store, db, session_id)
        if store is not None:
            raw = store.sessions.get_model_config_value(tip, KEY)
        elif db is not None and hasattr(db, "get_session_model_config_value"):
            raw = db.get_session_model_config_value(tip, KEY)
        else:
            return SwarmState()
        return SwarmState.from_stored(raw)
    except Exception:
        logger.debug("swarm_mode: failed to load state for %s", session_id, exc_info=True)
        return SwarmState()


def _mutate_state(
    db: Any,
    session_id: str | None,
    fn: Callable[[SwarmState], SwarmState],
    *,
    persistence: Any = None,
) -> tuple[SwarmState, bool]:
    """Atomically apply *fn* at the compression tip and verify the write persisted."""
    if not session_id or (db is None and persistence is None):
        return SwarmState(), False
    try:
        store = _store_interface(db, persistence)
        tip = _resolve_tip(store, db, session_id)
        current = load_state(db, tip, persistence=persistence)
        if fn(current) == current:
            return current, True
        holder: dict[str, SwarmState] = {}

        def _update(raw: Any) -> Any:
            nxt = fn(SwarmState.from_stored(raw))
            holder["next"] = nxt
            return nxt.to_stored()

        if (
            raw_db := (
                db
                if db is not None and hasattr(db, "update_conversation_model_config_value")
                else getattr(getattr(store, "sessions", None), "_db", None)
            )
        ) is not None and hasattr(raw_db, "update_conversation_model_config_value"):
            written = raw_db.update_conversation_model_config_value(tip, KEY, _update)
            target = holder.get("next", SwarmState())
            if written is None:
                return current, False
        else:
            target = fn(current)
            patch = {KEY: target.to_stored()}
            if store is not None:
                writer = getattr(store.sessions, "patch_model_config_at_tip", store.sessions.patch_model_config)
                writer(tip, patch)
            elif db is not None and hasattr(db, "patch_session_model_config"):
                db.patch_session_model_config(tip, patch)
            else:
                return current, False

        verified = load_state(db, tip, persistence=persistence)
        return verified, verified == target
    except Exception:
        logger.debug("swarm_mode: failed to mutate state for %s", session_id, exc_info=True)
        return SwarmState(), False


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
) -> tuple[SwarmToggleResult, bool]:
    """Toggle swarm mode at the compression tip; returns ``(result, saved)``."""
    target: SwarmRole = "swarm" if enabled else "standard"
    result_box: list[SwarmToggleResult] = []

    def _apply(cur: SwarmState) -> SwarmState:
        res = toggle_swarm(cur, target)
        result_box.clear()
        result_box.append(res)
        return res.state

    verified, saved = _mutate_state(db, session_id, _apply, persistence=persistence)
    res = result_box[0] if result_box else SwarmToggleResult(verified, False, verified.role)
    return res, saved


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


def is_swarm_session_active(agent: Any) -> bool:
    """True when *agent*'s persisted session is currently in swarm mode (used before turn bind)."""
    if agent is None or is_delegated_child_context() or (getattr(agent, "_delegate_depth", 0) or 0) > 0:
        return False
    db, persistence, session_id = _agent_persistence(agent)
    return load_state(db, session_id, persistence=persistence).role == "swarm"


def _derive_turn_kind(
    agent: Any,
    turn_kind: SwarmTurnKind | None,
    user_message: Any,
    display_kind: str | None,
) -> SwarmTurnKind:
    pending = getattr(agent, "_swarm_pending_turn_kind", None)
    agent._swarm_pending_turn_kind = None
    if turn_kind in ("user", "worker_wake", "nudge"):
        return turn_kind
    if pending in ("user", "worker_wake", "nudge"):
        return pending
    if isinstance(user_message, str) and user_message == SWARM_NUDGE_PROMPT:
        return "nudge"
    if display_kind is not None:
        return "worker_wake"
    return "user"


def bind_turn_swarm_state(
    agent: Any,
    *,
    turn_kind: SwarmTurnKind | None = None,
    user_message: Any = None,
    display_kind: str | None = None,
) -> SwarmTurnSnapshot | None:
    """Freeze swarm mode for one turn at the turn prologue. Skips delegated children."""
    if agent is None:
        return None
    if is_delegated_child_context() or (getattr(agent, "_delegate_depth", 0) or 0) > 0:
        agent._swarm_turn_snapshot = None
        return None

    resolved = _derive_turn_kind(agent, turn_kind, user_message, display_kind)
    db, persistence, session_id = _agent_persistence(agent)
    compaction_gen = getattr(getattr(agent, "context_compressor", None), "compression_count", 0) or 0
    snap_box: list[SwarmTurnSnapshot] = []

    def _apply(cur: SwarmState) -> SwarmState:
        nxt, snap = begin_turn(cur, turn_kind=resolved, compaction_gen=compaction_gen)
        snap_box.clear()
        snap_box.append(snap)
        return nxt

    _mutate_state(db, session_id, _apply, persistence=persistence)
    snapshot = snap_box[0] if snap_box else begin_turn(SwarmState(), turn_kind=resolved, compaction_gen=compaction_gen)[1]
    agent._swarm_turn_snapshot = snapshot
    return snapshot


def swarm_user_context_note(agent: Any) -> str:
    """Current-turn user-context note (preserves byte-stable system prompt and prompt cache)."""
    snap = active_turn_snapshot(agent)
    if snap is None or not snap.is_swarm:
        return ""
    return SWARM_COORDINATOR_BRIEF if snap.brief_injected else SWARM_TURN_REMINDER


def swarm_tool_block_reason(agent: Any, tool_name: str) -> str | None:
    """Return the coordinator refusal reason if *tool_name* is blocked on this swarm turn, else None."""
    decision = decide_tool_call(active_turn_snapshot(agent), tool_name)
    return None if decision.allowed else decision.reason


def finish_turn_swarm_state(
    agent: Any,
    *,
    user_visible_sent: bool,
    interrupted_or_failed: bool,
) -> SwarmTurnOutcome | None:
    """Atomically settle swarm turn state against live persisted role and clear the snapshot."""
    if agent is None:
        return None
    snapshot = active_turn_snapshot(agent)
    agent._swarm_turn_snapshot = None
    if snapshot is None or not snapshot.is_swarm:
        return None
    db, persistence, session_id = _agent_persistence(agent)
    out_box: list[SwarmTurnOutcome] = []

    def _apply(cur: SwarmState) -> SwarmState:
        nxt, out = complete_turn(
            cur,
            snapshot,
            user_visible_sent=user_visible_sent,
            interrupted_or_failed=interrupted_or_failed,
        )
        out_box.clear()
        out_box.append(out)
        return nxt

    _mutate_state(db, session_id, _apply, persistence=persistence)
    return out_box[0] if out_box else None


def settle_conversation_turn(agent: Any, result: Any) -> SwarmTurnOutcome | None:
    """Shared turn-exit hook called from ``run_conversation``'s ``finally`` on every surface."""
    from gateway.response_filters import is_intentional_silence_response

    if not isinstance(result, dict):
        return finish_turn_swarm_state(agent, user_visible_sent=False, interrupted_or_failed=True)
    raw = result.get("final_response")
    failed = bool(result.get("error") or result.get("interrupted") or result.get("cancelled"))
    visible = bool(isinstance(raw, str) and raw.strip() and not is_intentional_silence_response(raw))
    outcome = finish_turn_swarm_state(agent, user_visible_sent=visible, interrupted_or_failed=failed)
    if outcome is not None:
        result["swarm_turn"] = True
        result["swarm_quiet"] = outcome.quiet
        result["swarm_schedule_nudge"] = outcome.schedule_nudge
    return outcome
