"""Decide whether a reference-only compaction handoff would drive the next model call (#80622)."""

from __future__ import annotations

from typing import Any, Optional

from agent.context_compressor import ContextCompressor, is_compaction_summary_message


def _handoff_carries_live_user_content(message: Any) -> bool:
    """True when a summary-bearing row still carries a live user ask (pre-filter with ``is_compaction_summary_message``)."""
    return isinstance(message, dict) and ContextCompressor._strip_context_summary_handoff_message(message) is not None


def reference_handoff_would_drive_next_model_call(
    messages: Optional[list[dict[str, Any]]], turn_platform_id: Optional[str] = None
) -> bool:
    """True when the next model call would be driven only by a handoff; trailing tool rows mean an in-flight exchange.

    ``turn_platform_id`` is the platform id of the message that started this turn, when it has one.
    """
    if not messages:
        return False

    last_driving_handoff = -1
    for index, message in enumerate(messages):
        if not is_compaction_summary_message(message):
            continue
        merged_completed_assistant = (
            isinstance(message, dict) and message.get("role") == "assistant"
            and ContextCompressor.classify_summary_content(message.get("content"), paraphrased=True) == "merged"
            and message.get("finish_reason") == "stop" and not message.get("tool_calls")
        )
        # Embedded live ask or pending tool_calls -> not a sole-handoff driver.
        if not (_handoff_carries_live_user_content(message) and not merged_completed_assistant):
            last_driving_handoff = index
    if last_driving_handoff < 0:
        return False
    following = messages[last_driving_handoff + 1 :]
    for message in following:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if (
            role == "tool" or (role == "assistant" and message.get("tool_calls"))
            or ContextCompressor._is_real_user_turn(message)
            or (is_compaction_summary_message(message) and _handoff_carries_live_user_content(message))
        ):
            return False
    # A machinery wake still owed its reply drives the call; an answered one leaves only the handoff, and so
    # does an older event: its words can be the same as this turn's, its platform id cannot.
    wake = ContextCompressor._find_inflight_user_task(following)
    if wake is None:
        return True
    wake_id = wake.get("platform_message_id") or wake.get("message_id")
    return bool(wake_id and turn_platform_id) and wake_id != turn_platform_id
