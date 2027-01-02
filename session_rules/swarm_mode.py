"""Swarm mode as data: typed role state, turn snapshots, coordinator tool boundary, and transitions.

Pure module: no I/O, no clock, no runtime imports. Every decision for swarm mode lives here so
``agent/swarm/`` (persistence + turn binding), ``agent/tool_executor.py`` (dispatch gate),
``agent/conversation_loop.py`` (shared turn settlement), and ``tui_gateway/prompt_turn.py``
(quiet wakes and one-shot silence recovery) consume one authoritative set of facts without
duplicating policy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

SwarmRole = Literal["standard", "swarm"]
SwarmTurnKind = Literal["user", "worker_wake", "nudge"]

KEY = "swarm_mode"

# Coordination tools the swarm coordinator may call directly at dispatch. ``tool_search`` and
# ``tool_describe`` are allowed so deferred allowlisted tools (``cronjob_manage``,
# ``session_search``, ``todo_list``) remain discoverable; ``tool_call`` is intentionally omitted
# because ``_parse_tool_call`` unwraps it to the underlying tool name before checking this set,
# keeping unresolved wrappers blocked.
SWARM_COORDINATOR_TOOLS: frozenset[str] = frozenset(
    {
        "delegate_task",
        "clarify",
        "todo_list",
        "memory",
        "session_search",
        "cronjob_manage",
        "send_message",
        "tool_search",
        "tool_describe",
        "kanban_list",
        "kanban_show",
        "kanban_create",
        "kanban_comment",
        "kanban_link",
        "kanban_unblock",
        "kanban_complete",
        "kanban_block",
        "kanban_heartbeat",
        "kanban_attachments",
        "kanban_attach",
        "kanban_attach_url",
        "kanban_request_review",
        "kanban_request_changes",
    }
)

SWARM_TOOL_REFUSAL = (
    "Swarm mode is active on this session: direct execution tool '{tool}' is disabled for the "
    "coordinator. Delegate execution with delegate_task instead."
)


def _nonneg_int(val: Any, default: int = 0) -> int:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else default


@dataclass(frozen=True)
class SwarmState:
    """Persisted per-session swarm mode record (stored in ``sessions.model_config[KEY]``)."""

    role: SwarmRole = "standard"
    role_epoch: int = 0
    state_seq: int = 0
    brief_gen: int = -1
    nudge_pending: bool = False
    unanswered: bool = False

    def to_stored(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "role_epoch": self.role_epoch,
            "state_seq": self.state_seq,
            "brief_gen": self.brief_gen,
            "nudge_pending": self.nudge_pending,
            "unanswered": self.unanswered,
        }

    @classmethod
    def from_stored(cls, raw: Any) -> SwarmState:
        """Parse persisted data once at the trust boundary into a valid ``SwarmState``."""
        if not isinstance(raw, Mapping):
            return cls()
        role: SwarmRole = "swarm" if raw.get("role") == "swarm" else "standard"
        brief_gen = raw.get("brief_gen")
        return cls(
            role=role,
            role_epoch=_nonneg_int(raw.get("role_epoch")),
            state_seq=_nonneg_int(raw.get("state_seq")),
            brief_gen=brief_gen if isinstance(brief_gen, int) and not isinstance(brief_gen, bool) else -1,
            nudge_pending=bool(raw.get("nudge_pending", False)) if role == "swarm" else False,
            unanswered=bool(raw.get("unanswered", False)) if role == "swarm" else False,
        )


@dataclass(frozen=True)
class SwarmTurnSnapshot:
    """Frozen per-turn coordinator contract captured at turn start."""

    effective_role: SwarmRole
    turn_kind: SwarmTurnKind
    brief_injected: bool
    compaction_gen: int
    role_epoch: int

    @property
    def is_swarm(self) -> bool:
        return self.effective_role == "swarm"


@dataclass(frozen=True)
class SwarmToggleResult:
    state: SwarmState
    changed: bool
    previous_role: SwarmRole


@dataclass(frozen=True)
class SwarmToolDecision:
    allowed: bool
    reason: str | None = None


@dataclass(frozen=True)
class SwarmTurnOutcome:
    state: SwarmState
    schedule_nudge: bool
    marked_unanswered: bool
    quiet: bool


def toggle_swarm(state: SwarmState, target: SwarmRole) -> SwarmToggleResult:
    """Promote or demote a session. Starts no turn; takes effect on the next turn boundary."""
    if state.role == target:
        return SwarmToggleResult(state=state, changed=False, previous_role=state.role)
    next_state = replace(
        state,
        role=target,
        role_epoch=state.role_epoch + 1,
        state_seq=state.state_seq + 1,
        brief_gen=-1,
        nudge_pending=False,
        unanswered=False,
    )
    return SwarmToggleResult(state=next_state, changed=True, previous_role=state.role)


def begin_turn(
    state: SwarmState,
    *,
    turn_kind: SwarmTurnKind,
    compaction_gen: int,
) -> tuple[SwarmState, SwarmTurnSnapshot]:
    """Freeze the session's role for one turn and decide whether the brief needs injection."""
    safe_compaction = max(0, int(compaction_gen))
    if state.role != "swarm":
        snapshot = SwarmTurnSnapshot(
            effective_role="standard",
            turn_kind=turn_kind,
            brief_injected=False,
            compaction_gen=safe_compaction,
            role_epoch=state.role_epoch,
        )
        return state, snapshot

    needs_brief = state.brief_gen != safe_compaction
    next_nudge = False if turn_kind in ("user", "nudge") else state.nudge_pending
    next_unanswered = False if turn_kind == "user" else state.unanswered
    changed = (
        state.brief_gen != safe_compaction
        or next_nudge != state.nudge_pending
        or next_unanswered != state.unanswered
    )
    next_state = (
        replace(
            state,
            brief_gen=safe_compaction,
            nudge_pending=next_nudge,
            unanswered=next_unanswered,
            state_seq=state.state_seq + 1,
        )
        if changed
        else state
    )
    snapshot = SwarmTurnSnapshot(
        effective_role="swarm",
        turn_kind=turn_kind,
        brief_injected=needs_brief,
        compaction_gen=safe_compaction,
        role_epoch=state.role_epoch,
    )
    return next_state, snapshot


def decide_tool_call(snapshot: SwarmTurnSnapshot | None, tool_name: str) -> SwarmToolDecision:
    """Single decision owner for whether a tool call is permitted during this turn."""
    if snapshot is None or not snapshot.is_swarm or tool_name in SWARM_COORDINATOR_TOOLS:
        return SwarmToolDecision(allowed=True)
    return SwarmToolDecision(allowed=False, reason=SWARM_TOOL_REFUSAL.format(tool=tool_name))


def reconcile_snapshot(current: SwarmState, incoming: SwarmState) -> SwarmState:
    """Sequence-fenced reconciliation: ignore stale snapshots whose (role_epoch, state_seq) lags."""
    if (incoming.role_epoch, incoming.state_seq) < (current.role_epoch, current.state_seq):
        return current
    return incoming


def complete_turn(
    live_state: SwarmState,
    snapshot: SwarmTurnSnapshot | None,
    *,
    user_visible_sent: bool,
    interrupted_or_failed: bool,
) -> tuple[SwarmState, SwarmTurnOutcome]:
    """Settle a turn against live session state, enforcing quiet wakes and 1-shot silence recovery."""
    if snapshot is None or not snapshot.is_swarm:
        return live_state, SwarmTurnOutcome(live_state, False, False, False)

    still_swarm = live_state.role == "swarm" and live_state.role_epoch == snapshot.role_epoch
    if interrupted_or_failed:
        next_state = replace(
            live_state,
            nudge_pending=False,
            unanswered=live_state.unanswered if still_swarm else False,
            state_seq=live_state.state_seq + 1,
        )
        return next_state, SwarmTurnOutcome(next_state, False, False, False)

    if not still_swarm:
        return live_state, SwarmTurnOutcome(live_state, False, False, False)

    schedule_nudge = snapshot.turn_kind == "user" and not user_visible_sent
    marked_unanswered = snapshot.turn_kind == "nudge" and not user_visible_sent
    quiet = snapshot.turn_kind == "worker_wake" and not user_visible_sent
    next_state = replace(
        live_state,
        nudge_pending=schedule_nudge,
        unanswered=marked_unanswered,
        state_seq=live_state.state_seq + 1,
    )
    return next_state, SwarmTurnOutcome(next_state, schedule_nudge, marked_unanswered, quiet)
