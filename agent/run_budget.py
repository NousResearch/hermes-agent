"""Shared deadline arithmetic for the optional per-turn wall-clock run budget."""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# One-time wrap-up notice appended when a wall-clock run budget (--run-budget) crosses 80%.
RUN_BUDGET_WRAPUP_NOTICE = (
    "[SYSTEM NOTICE — run time budget nearly exhausted] Run time budget nearly exhausted. "
    "Stop new discovery/verification work now. Produce the required final deliverable "
    "(answer/JSON/summary) from the state you already have, completing only mandatory writes."
)


def remaining_run_budget_seconds(agent: Any) -> float | None:
    """Return the active turn's remaining wall-clock budget, or ``None`` when disabled."""
    budget = getattr(agent, "run_budget_seconds", None)
    started = getattr(agent, "_run_budget_started_at", None)
    if (
        not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0
        or not isinstance(started, (int, float)) or isinstance(started, bool)
    ):
        return None
    return max(0.0, float(budget) - (time.time() - float(started)))


def run_budget_expired(agent: Any) -> bool:
    """Whether the configured turn deadline has elapsed."""
    remaining = remaining_run_budget_seconds(agent)
    return remaining is not None and remaining <= 0.0


def mark_expired(agent: Any, state: Any) -> bool:
    """Record the deadline outcome for turn finalization."""
    if run_budget_expired(agent):
        state.run_budget_exhausted = True
    return state.run_budget_exhausted


def cap_to_run_budget(agent: Any, timeout: float) -> float:
    """Keep any request watchdog inside the remaining hard run deadline."""
    remaining = remaining_run_budget_seconds(agent)
    if remaining is None:
        return timeout
    return min(timeout, remaining)


def require_remaining_time(agent: Any) -> None:
    """Raise before sending another model request once the turn deadline has elapsed."""
    if run_budget_expired(agent):
        raise TimeoutError("Configured run budget expired before model API dispatch")


def maybe_inject_run_budget_wrapup(agent: Any, messages: list[dict[str, Any]]) -> bool:
    """Inject the one-time wall-clock wrap-up notice when past 80% of budget.

    Appends to the NEWEST ``role:"tool"`` message (cache-safe, like /steer); latches
    ``_run_budget_wrapup_injected`` only on a successful append."""
    budget = getattr(agent, "run_budget_seconds", None)
    started = getattr(agent, "_run_budget_started_at", None)
    if not budget or not started or getattr(agent, "_run_budget_wrapup_injected", False) or (
        (time.time() - started) < 0.8 * float(budget)
    ):
        return False
    from agent.context_compressor import _DB_PERSISTED_MARKER
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            # Only the current tool-result tail is mutable; an older turn may already be
            # cached (same contract as _maybe_inject_iteration_budget_warning).
            if msg.get(_DB_PERSISTED_MARKER):
                return False
            existing = msg.get("content", "")
            if isinstance(existing, str):
                msg["content"] = existing + f"\n\n{RUN_BUDGET_WRAPUP_NOTICE}"
            else:  # multimodal content blocks — append a text block
                try:
                    msg["content"] = [*(existing or []), {"type": "text", "text": RUN_BUDGET_WRAPUP_NOTICE}]
                except Exception:
                    return False
            agent._run_budget_wrapup_injected = True
            logger.info(
                "Run budget wrap-up notice injected (budget=%.0fs, elapsed=%.0fs)",
                float(budget), time.time() - started,
            )
            return True
    return False
