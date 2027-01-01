"""Per-agent iteration budget — thread-safe consume/refund counter.

Each ``AIAgent`` (parent or subagent) holds its own :class:`IterationBudget`: the parent's
cap is ``agent.max_turns``, each subagent's ``delegation.max_iterations`` (both unlimited by default,
parsed by ``hermes_cli.config.resolve_turn_limit``), so total iterations across parent + subagents can
exceed the parent's cap.
"""

from __future__ import annotations

import math
import threading


def with_run_budget_notice(context: str, seconds: float | None) -> str:
    """Add opening guidance only to turns with a wall-clock budget."""
    if not seconds:
        return context
    notice = (
        f"[SYSTEM NOTICE — run time budget] This turn has a {seconds:g}s wall-clock budget. "
        "Produce a working result early, then use the remaining time to verify and refine it."
    )
    return f"{context}\n\n{notice}" if context else notice


def normalize_budget_warning_ratio(value) -> float | None:
    """A finite ratio strictly between zero and one, or None (feature off)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    return ratio if math.isfinite(ratio) and 0 < ratio < 1 else None


class IterationBudget:
    """Thread-safe iteration counter; ``execute_code`` (programmatic tool calling)
    iterations are refunded via :meth:`refund` so they don't eat into the budget."""

    def __init__(self, max_total: int):
        self.max_total = max_total
        self._used = 0
        self._lock = threading.Lock()

    def consume(self) -> bool:
        """Try to consume one iteration.  Returns True if allowed."""
        with self._lock:
            if self._used >= self.max_total:
                return False
            self._used += 1
            return True

    def refund(self) -> None:
        """Give back one iteration (e.g. for execute_code turns)."""
        with self._lock:
            if self._used > 0:
                self._used -= 1

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_total - self._used)


def take_back_iteration(agent, iteration_start: tuple[int, bool], budget_charged: bool) -> int:
    """Undo what ``begin_iteration`` took for an iteration whose call is made again: set back and return the call count
    from before it (*iteration_start*), and give back its budget charge, or the grace call it spent. A budget refund
    for a grace call gives nothing back, so a re-made last allowed call ends in the iteration-limit wrap-up."""
    calls, was_grace = iteration_start
    agent._api_call_count = calls
    if budget_charged:
        agent.iteration_budget.refund()
    elif was_grace:
        agent._budget_grace_call = True
    return calls


def allows_another_model_call(agent, api_call_count: int) -> bool:
    """The agent loop's test for making one more model call: under ``max_iterations`` with
    iteration budget left, or the one grace call after the budget ran out."""
    return (api_call_count < agent.max_iterations and agent.iteration_budget.remaining > 0) or bool(
        agent._budget_grace_call)


__all__ = ["IterationBudget", "allows_another_model_call", "take_back_iteration"]
