"""A goal turn that left nothing to judge: the model gave no reply, or the turn failed. The goal pauses and says so.

Any text such a turn carries is Hermes' own notice, which is no evidence for the judge: judging it asked the
model again, turn after turn. Inspired by Codex CLI 0.155 (openai/codex#44320), without its extra attempts:
the turn itself already retried. A failed turn queues nothing either, so its goal sat "active" with nothing coming.
"""
from __future__ import annotations

from typing import Any

from agent.turn_failure_copy import classify_turn_outcome, failure_cause_gloss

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


# The turn never ran to an outcome of its own (Hermes closing, the chat busy elsewhere, a refused start): the goal stays put.
_NEVER_RAN = frozenset({"interpreter_shutdown", "session_busy", "gateway_connection", "stale_turn_retry",
                        "workspace_unavailable", "launch_credentials_unavailable"})


def failed_turn_reason(result: Any) -> str:
    """The ``failure_reason`` of a turn that failed after its own retries, else "". A stopped turn, one that
    never ran and a conversation too long to send (it has its own recovery) are not failures of the goal's."""
    if classify_turn_outcome(result) != "unfinished" or not isinstance(result, dict) or result.get("compression_exhausted"):
        return ""
    reason = str(result.get("failure_reason") or "")
    return "" if reason in _NEVER_RAN else reason


def failed_turn_pause(reason: str) -> tuple[str, str]:
    """``(paused reason, notice)`` for a goal whose turn failed with ``reason``."""
    cause = failure_cause_gloss(reason) or f"the turn failed ({reason})"
    return cause, (f"⏸ Goal paused — {cause}. Use /goal resume to try again, /model to switch model, "
                   "or /goal clear to stop.")
