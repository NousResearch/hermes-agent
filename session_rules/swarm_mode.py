"""Swarm mode as data: typed role state, work-item review lifecycle, budget facts, and transitions.

Pure module: no I/O, no clock, no runtime imports. Every decision for swarm mode lives here so
``agent/swarm/`` (persistence + turn binding), ``agent/turn_surface_tools.py`` (request tool
filtering), ``agent/tool_executor.py`` (dispatch gate), and ``tui_gateway/prompt_turn.py`` (quiet
wakes and one-shot silence recovery) consume one authoritative set of facts without duplicating
policy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

SwarmRole = Literal["standard", "swarm"]
SwarmTurnKind = Literal["user", "worker_wake", "nudge"]
SwarmReviewState = Literal["running", "pending_review", "reviewed"]

KEY = "swarm_mode"
SWARM_STATUS_MAX_CHARS = 40
DEFAULT_TOPIC = "general"
MAX_WORK_ITEMS = 64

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
    return " ".join(str(text or "").split())[:SWARM_STATUS_MAX_CHARS]


def _normalize_topic(topic: str | None) -> str:
    cleaned = " ".join(str(topic or "").split()).strip()
    return cleaned[:48] if cleaned else DEFAULT_TOPIC


def _nonneg_int(val: Any, default: int = 0) -> int:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else default


def _nonneg_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
        return float(val)
    return default


@dataclass(frozen=True)
class SwarmWorkItem:
    """One delegated work item tracked independently for review, topic grouping, and spend."""

    task_id: str
    topic: str = DEFAULT_TOPIC
    review_state: SwarmReviewState = "running"
    steps: int = 0
    cost_usd: float = 0.0
    tokens: int = 0
    read_at: float | None = None

    def to_stored(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "topic": self.topic,
            "review_state": self.review_state,
            "steps": self.steps,
            "cost_usd": self.cost_usd,
            "tokens": self.tokens,
            "read_at": self.read_at,
        }

    @classmethod
    def from_stored(cls, raw: Any) -> SwarmWorkItem | None:
        if not isinstance(raw, Mapping):
            return None
        tid = raw.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            return None
        rs = raw.get("review_state")
        review_state: SwarmReviewState = (
            rs if rs in ("running", "pending_review", "reviewed") else "running"
        )
        raw_read = raw.get("read_at")
        read_at = (
            float(raw_read)
            if review_state == "reviewed" and isinstance(raw_read, (int, float)) and not isinstance(raw_read, bool)
            else None
        )
        return cls(
            task_id=tid.strip(),
            topic=_normalize_topic(raw.get("topic")),
            review_state=review_state,
            steps=_nonneg_int(raw.get("steps")),
            cost_usd=_nonneg_float(raw.get("cost_usd")),
            tokens=_nonneg_int(raw.get("tokens")),
            read_at=read_at,
        )


def _parse_work_items(raw: Any) -> tuple[SwarmWorkItem, ...]:
    if not isinstance(raw, list):
        return ()
    items = [item for entry in raw if (item := SwarmWorkItem.from_stored(entry)) is not None]
    return tuple(items[-MAX_WORK_ITEMS:])


@dataclass(frozen=True)
class SwarmState:
    """Persisted per-session swarm mode record (stored in ``sessions.model_config[KEY]``)."""

    role: SwarmRole = "standard"
    role_epoch: int = 0
    state_seq: int = 0
    brief_gen: int = -1
    sidebar_status: str | None = None
    nudge_pending: bool = False
    unanswered: bool = False
    budget_usd: float | None = None
    work_items: tuple[SwarmWorkItem, ...] = ()

    def to_stored(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "role_epoch": self.role_epoch,
            "state_seq": self.state_seq,
            "brief_gen": self.brief_gen,
            "sidebar_status": self.sidebar_status,
            "nudge_pending": self.nudge_pending,
            "unanswered": self.unanswered,
            "budget_usd": self.budget_usd,
            "work_items": [item.to_stored() for item in self.work_items],
        }

    @classmethod
    def from_stored(cls, raw: Any) -> SwarmState:
        """Parse persisted data once at the trust boundary into a valid ``SwarmState``."""
        if not isinstance(raw, Mapping):
            return cls()
        role: SwarmRole = "swarm" if raw.get("role") == "swarm" else "standard"
        sidebar_status = (
            _normalize_status(raw.get("sidebar_status") or "") or None if role == "swarm" else None
        )
        raw_budget = raw.get("budget_usd")
        budget = (
            float(raw_budget)
            if isinstance(raw_budget, (int, float)) and not isinstance(raw_budget, bool) and raw_budget > 0
            else None
        )
        brief_gen = raw.get("brief_gen")
        return cls(
            role=role,
            role_epoch=_nonneg_int(raw.get("role_epoch")),
            state_seq=_nonneg_int(raw.get("state_seq")),
            brief_gen=brief_gen if isinstance(brief_gen, int) and not isinstance(brief_gen, bool) else -1,
            sidebar_status=sidebar_status,
            nudge_pending=bool(raw.get("nudge_pending", False)) if role == "swarm" else False,
            unanswered=bool(raw.get("unanswered", False)) if role == "swarm" else False,
            budget_usd=budget,
            work_items=_parse_work_items(raw.get("work_items")),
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


@dataclass(frozen=True)
class SwarmBudgetStatus:
    spent_usd: float
    budget_usd: float | None
    total_steps: int
    total_tokens: int
    exceeded: bool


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
        sidebar_status=None,
        nudge_pending=False,
        unanswered=False,
    )
    return SwarmToggleResult(state=next_state, changed=True, previous_role=state.role)


def set_budget(state: SwarmState, budget_usd: float | None) -> SwarmState:
    """Set or clear the optional user spend cap (never silently downgrades models)."""
    normalized = float(budget_usd) if budget_usd is not None and budget_usd > 0 else None
    if normalized == state.budget_usd:
        return state
    return replace(state, budget_usd=normalized, state_seq=state.state_seq + 1)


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
    normalized = _normalize_status(text) or None
    next_state = replace(live_state, sidebar_status=normalized, state_seq=live_state.state_seq + 1)
    return SwarmStatusWriteResult(state=next_state, accepted=True)


def record_worker_progress(
    state: SwarmState,
    *,
    task_id: str,
    topic: str | None = None,
    completed: bool = False,
    steps: int = 0,
    cost_usd: float = 0.0,
    tokens: int = 0,
) -> SwarmState:
    """Record or update one worker item; completion moves it to ``pending_review`` (done != read)."""
    tid = task_id.strip()
    if not tid:
        return state
    norm_topic = _normalize_topic(topic)
    items = list(state.work_items)
    existing_idx = next((idx for idx, it in enumerate(items) if it.task_id == tid), None)
    if existing_idx is not None:
        prev = items[existing_idx]
        next_review: SwarmReviewState = (
            prev.review_state if prev.review_state == "reviewed" else ("pending_review" if completed else "running")
        )
        items[existing_idx] = SwarmWorkItem(
            task_id=tid,
            topic=norm_topic if topic else prev.topic,
            review_state=next_review,
            steps=max(prev.steps, _nonneg_int(steps)),
            cost_usd=max(prev.cost_usd, _nonneg_float(cost_usd)),
            tokens=max(prev.tokens, _nonneg_int(tokens)),
            read_at=prev.read_at,
        )
    else:
        items.append(
            SwarmWorkItem(
                task_id=tid,
                topic=norm_topic,
                review_state="pending_review" if completed else "running",
                steps=_nonneg_int(steps),
                cost_usd=_nonneg_float(cost_usd),
                tokens=_nonneg_int(tokens),
            )
        )
    return replace(state, work_items=tuple(items[-MAX_WORK_ITEMS:]), state_seq=state.state_seq + 1)


def mark_work_reviewed(
    state: SwarmState,
    *,
    read_at: float,
    task_id: str | None = None,
    topic: str | None = None,
) -> SwarmState:
    """Mark matching ``pending_review`` work items as reviewed with an explicit ``read_at``."""
    target_topic = _normalize_topic(topic) if topic else None
    changed = False
    updated: list[SwarmWorkItem] = []
    for item in state.work_items:
        matches = (
            item.review_state == "pending_review"
            and (task_id is None or item.task_id == task_id)
            and (target_topic is None or item.topic == target_topic)
        )
        if matches:
            updated.append(replace(item, review_state="reviewed", read_at=float(read_at)))
            changed = True
        else:
            updated.append(item)
    if not changed:
        return state
    return replace(state, work_items=tuple(updated), state_seq=state.state_seq + 1)


def pending_review_by_topic(state: SwarmState) -> dict[str, tuple[SwarmWorkItem, ...]]:
    """Derived view: unreviewed completed work grouped by topic (never stored redundantly)."""
    grouped: dict[str, list[SwarmWorkItem]] = {}
    for item in state.work_items:
        if item.review_state == "pending_review":
            grouped.setdefault(item.topic, []).append(item)
    return {topic: tuple(rows) for topic, rows in grouped.items()}


def budget_status(state: SwarmState) -> SwarmBudgetStatus:
    """Derived view: total worker spend, steps, tokens, and whether the user's cap was reached."""
    spent = round(sum(item.cost_usd for item in state.work_items), 6)
    steps = sum(item.steps for item in state.work_items)
    tokens = sum(item.tokens for item in state.work_items)
    exceeded = state.budget_usd is not None and spent >= state.budget_usd
    return SwarmBudgetStatus(
        spent_usd=spent,
        budget_usd=state.budget_usd,
        total_steps=steps,
        total_tokens=tokens,
        exceeded=exceeded,
    )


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
        return live_state, SwarmTurnOutcome(live_state, False, False, False, False)

    still_swarm = live_state.role == "swarm" and live_state.role_epoch == snapshot.role_epoch
    if interrupted_or_failed:
        cleared = live_state.sidebar_status is not None
        next_state = replace(
            live_state,
            sidebar_status=None,
            nudge_pending=False,
            unanswered=live_state.unanswered if still_swarm else False,
            state_seq=live_state.state_seq + 1,
        )
        return next_state, SwarmTurnOutcome(next_state, False, False, False, cleared)

    if not still_swarm:
        return live_state, SwarmTurnOutcome(live_state, False, False, False, False)

    schedule_nudge = snapshot.turn_kind == "user" and not user_visible_sent
    marked_unanswered = snapshot.turn_kind == "nudge" and not user_visible_sent
    quiet = snapshot.turn_kind == "worker_wake" and not user_visible_sent
    next_state = replace(
        live_state,
        nudge_pending=schedule_nudge,
        unanswered=marked_unanswered,
        state_seq=live_state.state_seq + 1,
    )
    return next_state, SwarmTurnOutcome(next_state, schedule_nudge, marked_unanswered, quiet, False)
