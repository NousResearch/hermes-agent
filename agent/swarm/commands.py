"""Single owner for ``/swarm`` slash-command parsing and user-facing summaries."""

from __future__ import annotations

from typing import Any

from agent.swarm.runtime import (
    load_state,
    mark_session_work_reviewed,
    set_session_budget,
    toggle_session,
)
from session_rules.swarm_mode import SwarmState, budget_status, pending_review_by_topic

_USAGE = "Usage: /swarm [on|off|status|review [topic]|budget <usd|off>]"


def _format_status(state: SwarmState) -> str:
    mode = "ON" if state.role == "swarm" else "OFF"
    parts = [f"Swarm mode is {mode}."]
    if state.sidebar_status:
        parts.append(f"Status: {state.sidebar_status}.")
    pending = pending_review_by_topic(state)
    if pending:
        summary = ", ".join(f"{topic} ({len(rows)})" for topic, rows in sorted(pending.items()))
        parts.append(f"Pending review: {summary}.")
    budget = budget_status(state)
    if budget.total_steps > 0 or budget.budget_usd is not None:
        cap = f" / ${budget.budget_usd:.2f} cap" if budget.budget_usd is not None else ""
        flag = " [CAP REACHED]" if budget.exceeded else ""
        parts.append(f"Workers: {budget.total_steps} steps, ${budget.spent_usd:.4f}{cap}{flag}.")
    return " ".join(parts)


def _handle_budget(db: Any, session_id: str, rest: str, *, persistence: Any) -> str:
    token = rest.strip().lower()
    if token in ("off", "none", "clear"):
        set_session_budget(db, session_id, None, persistence=persistence)
        return "Swarm worker spend cap cleared."
    try:
        value = float(token.lstrip("$"))
    except ValueError:
        return "Usage: /swarm budget <usd|off>"
    if value <= 0:
        return "Swarm budget must be a positive USD amount (or 'off')."
    set_session_budget(db, session_id, value, persistence=persistence)
    return f"Swarm worker spend cap set to ${value:.2f}."


def handle_swarm_command(
    db: Any,
    session_id: str | None,
    arg: str,
    *,
    persistence: Any = None,
) -> str:
    """Single owner for ``/swarm [on|off|status|review|budget]`` across CLI and gateway."""
    if not session_id:
        return "Swarm mode requires an active session."
    parts = (arg or "").strip().split(None, 1)
    sub = parts[0].lower() if parts else ""
    rest = parts[1] if len(parts) > 1 else ""

    if sub in ("", "status"):
        return _format_status(load_state(db, session_id, persistence=persistence))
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
    if sub == "review":
        topic = rest.strip() or None
        updated = mark_session_work_reviewed(db, session_id, topic=topic, persistence=persistence)
        remaining = sum(len(rows) for rows in pending_review_by_topic(updated).values())
        scope = f"topic '{topic}'" if topic else "all topics"
        return f"Marked pending deliverables reviewed for {scope} ({remaining} remaining)."
    if sub == "budget":
        return _handle_budget(db, session_id, rest, persistence=persistence)
    return _USAGE
