"""Per-agent iteration budget — thread-safe consume/refund counter.

Each ``AIAgent`` (parent or subagent) holds its own :class:`IterationBudget`: the parent's
cap is ``agent.max_turns``, each subagent's ``delegation.max_iterations`` (both unlimited by default,
parsed by ``hermes_cli.config.resolve_turn_limit``), so total iterations across parent + subagents can
exceed the parent's cap. An optional root budget bounds charged iterations across
one root turn and its in-process descendants without replacing their local caps.
"""

from __future__ import annotations

import math
import threading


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

    def __init__(self, max_total: int, *, shared: IterationBudget | None = None):
        if shared is not None and shared._shared is not None:
            raise ValueError("shared must be a root iteration budget")
        self.max_total = max_total
        self._used = 0
        self._shared = shared
        self._lock = shared._lock if shared is not None else threading.Lock()

    def consume(self) -> bool:
        """Try to consume one iteration.  Returns True if allowed."""
        return self._consume(grace=False)

    def consume_grace(self) -> bool:
        """Keep legacy free grace calls unless an aggregate cap was requested."""
        return self._shared is None or self._consume(grace=True)

    def _consume(self, *, grace: bool) -> bool:
        with self._lock:
            if not grace and self._used >= self.max_total:
                return False
            if self._shared is not None and self._shared._used >= self._shared.max_total:
                return False
            self._used += 1
            if self._shared is not None:
                self._shared._used += 1
            return True

    def refund(self) -> None:
        """Give back one iteration (e.g. for execute_code turns)."""
        with self._lock:
            if self._used > 0:
                self._used -= 1
                if self._shared is not None:
                    self._shared._used -= 1

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            remaining = max(0, self.max_total - self._used)
            if self._shared is not None:
                remaining = min(remaining, max(0, self._shared.max_total - self._shared._used))
            return remaining

    @property
    def allows_grace(self) -> bool:
        return self._shared is None or self._shared.remaining > 0


def init_iteration_budget(agent, max_iterations, iteration_budget, root_iteration_budget) -> None:
    agent.root_iteration_budget = root_iteration_budget
    agent._root_iteration_budget_inherited = root_iteration_budget is not None
    agent._root_iteration_limit = None
    agent.iteration_budget = iteration_budget or IterationBudget(max_iterations, shared=root_iteration_budget)


def configure_root_iteration_budget(agent, raw_limit) -> None:
    """Read the opt-in cap without replacing an inherited root."""
    from hermes_cli.config import TURN_LIMIT_UNLIMITED, resolve_turn_limit

    limit = resolve_turn_limit(raw_limit)
    agent._root_iteration_limit = None if limit == TURN_LIMIT_UNLIMITED else limit
    if not agent._root_iteration_budget_inherited and agent._root_iteration_limit is not None:
        agent.root_iteration_budget = IterationBudget(agent._root_iteration_limit)
    if agent.root_iteration_budget is not None:
        agent.iteration_budget = IterationBudget(agent.max_iterations, shared=agent.root_iteration_budget)


def reset_iteration_budget(agent) -> None:
    """A new root turn owns a new counter; running descendants retain the old one."""
    if not getattr(agent, "_root_iteration_budget_inherited", False):
        limit = getattr(agent, "_root_iteration_limit", None)
        agent.root_iteration_budget = IterationBudget(limit) if limit is not None else None
    agent.iteration_budget = IterationBudget(
        agent.max_iterations, shared=getattr(agent, "root_iteration_budget", None)
    )


def allows_another_model_call(agent, api_call_count: int) -> bool:
    """The agent loop's test for making one more model call: under ``max_iterations`` with
    iteration budget left, or the one grace call after the budget ran out."""
    return (api_call_count < agent.max_iterations and agent.iteration_budget.remaining > 0) or (
        bool(agent._budget_grace_call) and agent.iteration_budget.allows_grace)


__all__ = ["IterationBudget", "allows_another_model_call"]
