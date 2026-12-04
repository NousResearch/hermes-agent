"""Per-turn reply-text hold, separate from a profile's transform/security hold."""
from typing import Any


def export_pending_reply(agent: Any, result: Any) -> None:
    """Export the structurally selected current tail's exact durable address.

    The host owns the final verdict after media/advisories. Until then every
    candidate text row is hidden; history pollers cannot race the completion.
    """
    if getattr(agent, "_hold_silence_reply", False) is not True or not isinstance(result, dict):
        return
    messages = result.get("messages") or []
    start = result.get("current_turn_user_idx")
    if type(start) is not int or not 0 <= start < len(messages) - 1:
        return
    tail = messages[-1]
    if (tail.get("role") == "assistant" and type(tail.get("_row_id")) is int
            and (tail.get("display_metadata") or {}).get("pending_silence_turn") == agent._current_turn_id):
        result["silence_row_id"] = tail["_row_id"]
        result["silence_turn_id"] = agent._current_turn_id
