"""Per-agent iteration budget — thread-safe consume/refund counter.

Each ``AIAgent`` (parent or subagent) holds its own :class:`IterationBudget`: the parent's
cap is ``agent.max_turns``, each subagent's ``delegation.max_iterations`` (both unlimited by default,
parsed by ``hermes_cli.config.resolve_turn_limit``), so total iterations across parent + subagents can
exceed the parent's cap.
"""

from __future__ import annotations

import math
import threading
import time

from agent.spend_ceiling import stop_before_call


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


def allows_another_model_call(agent, api_call_count: int) -> bool:
    """The agent loop's test for making one more model call: under ``max_iterations`` with
    iteration budget left, or the one grace call after the budget ran out."""
    return (api_call_count < agent.max_iterations and agent.iteration_budget.remaining > 0) or bool(
        agent._budget_grace_call)


def may_call_model(agent, s) -> bool:
    """The loop's gate for one more model call: ``allows_another_model_call``, unless this
    invocation's spend ceiling (agent/spend_ceiling.py) stops the turn first. The stop becomes the
    turn's final response and exit reason, and its report reaches ``finalize_turn`` so the saved
    trajectory, ``on_session_end`` and the result all see a stopped, not completed, turn. At the turn
    limit the finalizer applies the same ceiling before its summary call."""
    if not allows_another_model_call(agent, s.api_call_count):
        return False
    stop = stop_before_call(agent, s.api_call_count)
    if stop is not None:
        s._turn_exit_reason, s.final_response, s.spend_ceiling_report = stop
    return stop is None


def summary_attempts(agent, messages, api_call_count, build_attempt, api_messages, request_id):
    """Allow one empty-response retry. Charge both replies, even if normalization rejects them."""
    from agent.turn_usage import record_response_usage

    def account(response):
        record_response_usage(agent, response, messages=messages, api_call_count=api_call_count,
                              api_duration=time.time() - started, compression_attempts=0,
                              max_compression_attempts=0)

    attempt = build_attempt(agent, api_messages, request_id, account)
    for retry_count in (0, 1):
        if (stop := stop_before_call(agent, api_call_count)) is not None:
            yield None, stop[1]
            return
        started = time.time()
        yield attempt(retry_count), None


__all__ = ["IterationBudget", "allows_another_model_call", "may_call_model", "summary_attempts"]
