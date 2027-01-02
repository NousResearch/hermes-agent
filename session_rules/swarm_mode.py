"""Swarm mode as data: typed role state, turn snapshots, coordinator tool boundary, and transitions.

Pure module: no I/O, no clock, no runtime imports. Every decision for swarm mode lives here so
``agent/swarm_mode.py`` (persistence + turn binding), ``agent/turn_surface_tools.py`` (request tool
filtering), ``agent/tool_executor.py`` (dispatch gate), and ``tui_gateway/prompt_turn.py`` (quiet
wakes and one-shot silence recovery) consume one authoritative set of facts without duplicating
policy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

SwarmRole = Literal["standard", "swarm"]
SwarmTurnKind = Literal["user", "worker_wake", "nudge"]

KEY = "swarm_mode"
SWARM_STATUS_MAX_CHARS = 40

# Coordination tools the swarm coordinator may call directly. Everything else is hidden from the
# coordinator's API request and refused at dispatch, while the session's enabled_toolsets /
# disabled_toolsets ceiling stays untouched so delegated workers inherit full execution tools.
SWARM_COORDINATOR_TOOLS: frozenset[str] = frozenset(
    {
        "delegate_task",
        "clarify",
        "todo_list",
        "memory",
        "session_search",
        "cronjob_manage",
        "send_message",
        "set_swarm_status",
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


def _tool_def_name(tool: Any) -> str | None:
    if not isinstance(tool, Mapping):
        return None
    fn = tool.get("function")
    if isinstance(fn, Mapping):
        name = fn.get("name")
        if isinstance(name, str) and name:
            return name
    name = tool.get("name")
    return name if isinstance(name, str) and name else None


def _normalize_status(text: str) -> str:
    collapsed = " ".join(str(text or "").split())
    return collapsed[:SWARM_STATUS_MAX_CHARS]


@dataclass(frozen=True)
class SwarmState:
    """Persisted per-session swarm mode record (stored in ``sessions.model_config[KEY]``)."""

    role: SwarmRole = "standard"
    role_epoch: int = 0
    brief_gen: int = -1
    sidebar_status: str | None = None
    nudge_pending: bool = False
    unanswered: bool = False

    def to_stored(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "role_epoch": self.role_epoch,
            "brief_gen": self.brief_gen,
            "sidebar_status": self.sidebar_status,
            "nudge_pending": self.nudge_pending,
            "unanswered": self.unanswered,
        }

    @classmethod
    def from_stored(cls, raw: Any) -> SwarmState:
        """Parse persisted data once at the trust boundary into a valid ``SwarmState``."""
        if not isinstance(raw, Mapping):
            return cls()
        raw_role = raw.get("role")
        role: SwarmRole = "swarm" if raw_role == "swarm" else "standard"
        role_epoch = raw.get("role_epoch")
        brief_gen = raw.get("brief_gen")
        sidebar_status = raw.get("sidebar_status")
        if role == "standard":
            sidebar_status = None
        elif isinstance(sidebar_status, str):
            sidebar_status = _normalize_status(sidebar_status) or None
        else:
            sidebar_status = None
        return cls(
            role=role,
            role_epoch=role_epoch if isinstance(role_epoch, int) and not isinstance(role_epoch, bool) and role_epoch >= 0 else 0,
            brief_gen=brief_gen if isinstance(brief_gen, int) and not isinstance(brief_gen, bool) else -1,
            sidebar_status=sidebar_status,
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
class SwarmStatusWriteResult:
    state: SwarmState
    accepted: bool
    reason: str | None = None


@dataclass(frozen=True)
class SwarmTurnOutcome:
    state: SwarmState
    schedule_nudge: bool
    marked_unanswered: bool
    quiet: bool
    cleared_status: bool


def toggle_swarm(state: SwarmState, target: SwarmRole) -> SwarmToggleResult:
    """Promote or demote a session. Starts no turn; takes effect on the next turn boundary."""
    if state.role == target:
        return SwarmToggleResult(state=state, changed=False, previous_role=state.role)
    if target == "swarm":
        next_state = SwarmState(
            role="swarm",
            role_epoch=state.role_epoch + 1,
            brief_gen=-1,
            sidebar_status=None,
            nudge_pending=False,
            unanswered=False,
        )
    else:
        next_state = SwarmState(
            role="standard",
            role_epoch=state.role_epoch + 1,
            brief_gen=-1,
            sidebar_status=None,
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
    next_state = SwarmState(
        role="swarm",
        role_epoch=state.role_epoch,
        brief_gen=safe_compaction,
        sidebar_status=state.sidebar_status,
        nudge_pending=False if turn_kind in ("user", "nudge") else state.nudge_pending,
        unanswered=False if turn_kind == "user" else state.unanswered,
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
    if snapshot is None or not snapshot.is_swarm:
        return SwarmToolDecision(allowed=True)
    if tool_name in SWARM_COORDINATOR_TOOLS:
        return SwarmToolDecision(allowed=True)
    return SwarmToolDecision(allowed=False, reason=SWARM_TOOL_REFUSAL.format(tool=tool_name))


def filter_coordinator_tool_defs(snapshot: SwarmTurnSnapshot | None, tool_defs: Iterable[Any] | None) -> Any:
    """Filter API request tool definitions for a swarm turn without mutating the session ceiling."""
    if snapshot is None or not snapshot.is_swarm or tool_defs is None:
        return tool_defs
    return [tool for tool in tool_defs if (_tool_def_name(tool) or "") in SWARM_COORDINATOR_TOOLS]


def filter_coordinator_tool_names(snapshot: SwarmTurnSnapshot | None, names: Iterable[str] | None) -> Any:
    """Filter allowed direct tool names for a swarm turn without mutating ``agent.valid_tool_names``."""
    if snapshot is None or not snapshot.is_swarm or names is None:
        return names
    return {name for name in names if name in SWARM_COORDINATOR_TOOLS}


def apply_status_update(
    live_state: SwarmState,
    snapshot: SwarmTurnSnapshot | None,
    text: str,
) -> SwarmStatusWriteResult:
    """Update sidebar status only when both the running turn and live session are in swarm mode."""
    if snapshot is None or not snapshot.is_swarm:
        return SwarmStatusWriteResult(
            state=live_state,
            accepted=False,
            reason="Swarm status can only be updated during an active swarm turn.",
        )
    if live_state.role != "swarm" or live_state.role_epoch != snapshot.role_epoch:
        return SwarmStatusWriteResult(
            state=live_state,
            accepted=False,
            reason="Swarm mode was turned off for this session; ignoring status update.",
        )
    normalized = _normalize_status(text)
    next_state = SwarmState(
        role="swarm",
        role_epoch=live_state.role_epoch,
        brief_gen=live_state.brief_gen,
        sidebar_status=normalized or None,
        nudge_pending=live_state.nudge_pending,
        unanswered=live_state.unanswered,
    )
    return SwarmStatusWriteResult(state=next_state, accepted=True)


def complete_turn(
    live_state: SwarmState,
    snapshot: SwarmTurnSnapshot | None,
    *,
    user_visible_sent: bool,
    interrupted_or_failed: bool,
) -> tuple[SwarmState, SwarmTurnOutcome]:
    """Settle a turn against live session state, enforcing quiet wakes and 1-shot silence recovery."""
    if snapshot is None or not snapshot.is_swarm:
        return live_state, SwarmTurnOutcome(
            state=live_state,
            schedule_nudge=False,
            marked_unanswered=False,
            quiet=False,
            cleared_status=False,
        )

    still_swarm = live_state.role == "swarm" and live_state.role_epoch == snapshot.role_epoch
    if interrupted_or_failed:
        cleared = live_state.sidebar_status is not None
        next_state = SwarmState(
            role=live_state.role,
            role_epoch=live_state.role_epoch,
            brief_gen=live_state.brief_gen,
            sidebar_status=None,
            nudge_pending=False,
            unanswered=live_state.unanswered if still_swarm else False,
        )
        return next_state, SwarmTurnOutcome(
            state=next_state,
            schedule_nudge=False,
            marked_unanswered=False,
            quiet=False,
            cleared_status=cleared,
        )

    if not still_swarm:
        return live_state, SwarmTurnOutcome(
            state=live_state,
            schedule_nudge=False,
            marked_unanswered=False,
            quiet=False,
            cleared_status=False,
        )

    schedule_nudge = snapshot.turn_kind == "user" and not user_visible_sent
    marked_unanswered = snapshot.turn_kind == "nudge" and not user_visible_sent
    quiet = snapshot.turn_kind == "worker_wake" and not user_visible_sent

    next_state = SwarmState(
        role="swarm",
        role_epoch=live_state.role_epoch,
        brief_gen=live_state.brief_gen,
        sidebar_status=live_state.sidebar_status,
        nudge_pending=schedule_nudge,
        unanswered=marked_unanswered,
    )
    return next_state, SwarmTurnOutcome(
        state=next_state,
        schedule_nudge=schedule_nudge,
        marked_unanswered=marked_unanswered,
        quiet=quiet,
        cleared_status=False,
    )
