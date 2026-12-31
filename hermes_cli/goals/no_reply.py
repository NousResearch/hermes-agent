"""A goal turn the model ended with no reply at all: the goal pauses and says so.

Any text such a turn carries is Hermes' own notice, which is no evidence for the judge: judging it asked the
model again, turn after turn. Inspired by Codex CLI 0.155 (openai/codex#44320), without its extra attempts:
the turn itself already retried.
"""
from __future__ import annotations

from typing import Any

from agent.turn_failure_copy import classify_turn_outcome

NO_REPLY_PAUSE = ("⏸ Goal paused — the model ended this turn without a reply. Use /goal resume to try again, "
                  "/model to switch model, or /goal clear to stop.")


def ended_without_reply(result: Any, *, goal_wake: bool = False) -> bool:
    """Whether the turn completed, but blank. A failed, cut-off or stopped turn is not (those keep their own
    handling), nor is a background notice the model had nothing to add to. An internal wake ends quietly
    either way, so the gateway says when the wake was the goal's own (``goal_wake``)."""
    if classify_turn_outcome(result) != "complete":
        return False
    reason = result.get("turn_exit_reason")
    return reason == "empty_response_exhausted" or (goal_wake and reason == "notification_no_reply")
