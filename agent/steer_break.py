"""Stop a tool-call turn at its next tool boundary once the user steers it.

A ``/steer`` (or a redirect during tools) is delivered after the turn's last tool result, so every call still
waiting to start would run against the course the user just corrected. Those calls are skipped instead, each
with one result saying it never ran; running calls finish and keep their real results. The executors share one
``SteerBreak`` per tool-call turn, across its segments, terminal approval runs and concurrent workers.
"""

from __future__ import annotations

from typing import Callable, Optional

from agent.interrupt_control import has_pending_steer

# Opens like every skipped call ("[Tool execution skipped"): session_rules/tool_outcomes.py and
# agent/compaction/stubs.py read that prefix as "never ran". ``{name}`` is substituted with ``str.replace``.
STEER_SKIPPED_RESULT = ("[Tool execution skipped — {name} was not started. The user sent guidance while this batch "
                        "ran. Repeat the call only if it still fits what they asked.]")
# The terminal ``post_tool_call`` fields of such a call.
STEER_SKIP_OUTCOME = {
    "status": "cancelled", "error_type": "user_steer", "error_message": "Tool not started: the user steered the turn",
    "cancellation": {"issuer": "user", "phase": "not_started"},
}


class SteeredBeforeStart(BaseException):
    """A steer landed while the call was in its hooks or guardrails. A BaseException so ``except Exception``
    handlers in the middleware chain can't swallow it."""


class SteerBreak:
    """Whether the calls of one tool-call turn that have not started must be skipped for a steer.

    The turn's first call always may start: a steer typed while the model was still writing the batch arrives
    after the next tool call, as documented. Skipping is sticky: later calls may depend on a skipped one, so a
    steer withdrawn meanwhile (``withdraw_steer``) must not resume the batch halfway."""

    def __init__(self, agent) -> None:
        self._agent, self._started, self._skipping = agent, False, False

    def skips_rest(self) -> bool:
        if self._started and not self._skipping:
            self._skipping = has_pending_steer(self._agent)
        return self._skipping

    def skips_next(self) -> bool:
        """``skips_rest`` for the call about to start, which then counts as started. Concurrent workers ask
        inside the start-order gate, one at a time."""
        skips = self.skips_rest()
        self._started = True
        return skips

    def begin_sequential(self) -> Optional[Callable]:
        """The sequential path's ``begin_execution``: asks again right before dispatch, since the next call's hooks
        can wait on an approval. ``None`` for the turn's first call. Take it before ``skips_next``."""
        if not self._started:
            return None

        def begin(callback=None) -> None:
            if callback is not None:
                if self.skips_rest():
                    raise SteeredBeforeStart
                callback()
        return begin


def skip_calls_for_steer(agent, messages: list, remaining, effective_task_id: str) -> bool:
    """One skipped result per call a steer kept from starting; False when a flush failed."""
    from agent.tool_executor import _append_skipped_tool_results

    agent._vprint(f"{agent.log_prefix}↩ Steer: skipping {len(remaining)} tool call(s) not yet started", force=True)
    return _append_skipped_tool_results(
        agent, messages, remaining, effective_task_id, content=STEER_SKIPPED_RESULT,
        emit_cancelled_hook=True, hook_outcome=STEER_SKIP_OUTCOME, flush_stage="steer-skipped tool result",
    )
