"""Recognise the one request that follows an action-stall nudge.

The turn loop appends ``_CODEX_ACK_CONTINUATION_NUDGE`` when a reply announced an action but called no
tool. A transport may force a tool call for that single retry.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from session_rules.turns import _CODEX_ACK_CONTINUATION_NUDGE, _content_text_for_contains


def is_action_stall_retry(messages: Optional[Sequence[Mapping[str, Any]]]) -> bool:
    """True when the request ends on the nudge and the segment before it is a plain assistant reply with
    no tool call or tool result. Once anything follows the nudge the model must be free to answer."""
    if not messages or messages[-1].get("role") != "user":
        return False
    if _content_text_for_contains(messages[-1].get("content")).strip() != _CODEX_ACK_CONTINUATION_NUDGE:
        return False
    saw_reply = False
    for message in reversed(messages[:-1]):
        role = message.get("role")
        if role == "tool" or message.get("tool_calls"):
            return False
        if role == "user":
            break
        saw_reply = saw_reply or role == "assistant"
    return saw_reply
