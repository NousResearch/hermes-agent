"""A user ask that rotation persisted twice (the parent's row, the child's composite carrier) is found once."""


from __future__ import annotations
import json
from typing import Any, Optional
from session_rules.turns import sidecar_steer_text, split_user_originated_turn


def _canonical_replayed_user_content(msg: dict[str, Any]) -> tuple[Any, bool]:
    """Return canonical live content and whether *msg* is composite. A steer row whose content holds the turn's
    prompt is its steer words: it shares the prompt's text and timestamp but is not a copy of it."""
    if msg.get("role") != "user":
        return None, False
    if (steer := sidecar_steer_text(msg)) is not None:
        return steer, False
    handoff, live_view = split_user_originated_turn(msg)
    is_composite = handoff is not None and live_view is not None
    return live_view.get("content") if is_composite else msg.get("content"), is_composite


def _exact_replayed_user_clone_key(timestamp: Any, content: Any) -> Optional[tuple[Any, str]]:
    """Return a hashable key for a column-exact rotation clone."""
    if timestamp is None or content in (None, "", []):
        return None
    try:
        return timestamp, json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _find_duplicate_replayed_user_message(messages: list[dict[str, Any]],
                                          msg: dict[str, Any]) -> Optional[tuple[int, bool]]:
    """Adjacent replay duplicate ``(index, prefer_current)`` or None. Rotation may persist the current ask
    in the parent and again inside a composite child carrier: carriers compare by canonical live payload,
    ordinary users by exact string. The child carrier wins (it owns the durable row id and scaffold)."""
    if msg.get("role") != "user":
        return None
    canonical = _canonical_replayed_user_content
    content, prefer_current = canonical(msg)
    if content in (None, "", []):
        return None
    for index in range(len(messages) - 1, -1, -1):
        prev = messages[index]
        if prev.get("role") == "user":
            prev_content, prev_is_composite = canonical(prev)
            if prev_content == content and (prefer_current or prev_is_composite or isinstance(content, str)):
                return index, prefer_current
        elif prev.get("role") == "assistant" and (prev.get("content") or prev.get("tool_calls")):
            return None
    return None
