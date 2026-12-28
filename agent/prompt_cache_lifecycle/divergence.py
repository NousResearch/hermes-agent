"""Where a request stopped extending the previous answered one: a closed name for the first piece that changed.

A provider prefix cache hits only while each request starts with the prompt the previous request
rendered. :func:`request_pieces` cuts a request into ordered pieces (``model``, ``tools``,
``system`` / ``instructions``, then one per message or Responses ``input`` item) and keeps a 16-byte
digest of each. :func:`diverged_at` names the first piece of the previous request the new one no
longer carries, by kind only (``tools``, ``system``, a message role), never by content.

The digest ignores what a provider never renders into the prompt: JSON key order, and moving a cache
breakpoint (``cache_control`` keys appear or vanish, a message's string content is wrapped in or
unwrapped from one text part). A live Claude route over Nous reads all of these as the same cached
prefix, and a run comparing raw bytes flagged a "break" there on every turn.

``none`` means Hermes resent the whole previous prompt, so a cold read after it is the provider's.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Chat Completions / Anthropic / Responses, plus the Bedrock Converse spellings (modelId, toolConfig).
_HEAD_KEYS = (("tools", "tools"), ("toolConfig", "tools"), ("system", "system"), ("instructions", "system"))
_BODY_KEYS = ("messages", "input")
# Every top-level key :func:`request_pieces` reads.
PIECE_KEYS = frozenset({"model", "modelId", *(key for key, _ in _HEAD_KEYS), *_BODY_KEYS})
# Message roles and Responses item types -> the piece kind reported.
_ITEM_KINDS = {
    "system": "system", "developer": "system", "user": "user", "assistant": "assistant", "tool": "tool",
    "function_call": "assistant", "reasoning": "assistant", "function_call_output": "tool",
}

Pieces = tuple[tuple[str, bytes], ...]


def _is_marker(key: str, value: Any) -> bool:
    """A cache breakpoint: an Anthropic ``cache_control`` marker (never a tool-schema property that
    happens to share the name) or a Bedrock ``cachePoint`` block."""
    return isinstance(value, dict) and (
        (key == "cache_control" and value.get("type") == "ephemeral") or (key == "cachePoint" and "type" in value))


def _rendered(value: Any) -> Any:
    """The value as the provider renders it: no breakpoint markers, a lone text part read as its text."""
    if isinstance(value, dict):
        rendered = {k: _rendered(v) for k, v in value.items() if not _is_marker(k, v)}
        content = rendered.get("content")
        part = content[0] if isinstance(content, list) and len(content) == 1 else None
        if isinstance(part, dict) and part.keys() == {"type", "text"} and part["type"] == "text":
            rendered["content"] = part["text"]
        return rendered
    if isinstance(value, list):  # a Bedrock cachePoint is its own list item: drop the emptied block
        return [_rendered(v) for v in value if not (isinstance(v, dict) and v and all(_is_marker(k, x) for k, x in v.items()))]
    return value


def _digest(value: Any) -> bytes:
    raw = json.dumps(_rendered(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)
    return hashlib.blake2b(raw.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def _item_kind(item: Any) -> str:
    kind = item.get("role") or item.get("type") if isinstance(item, dict) else None
    return _ITEM_KINDS.get(kind, "other") if isinstance(kind, str) else "other"


def request_pieces(api_kwargs: dict[str, Any]) -> Pieces:
    """The request in prefix order as (kind, digest); pieces the request does not carry are left out."""
    pieces = [("model", _digest(api_kwargs.get("model") or api_kwargs.get("modelId")))]
    pieces += [(kind, _digest(api_kwargs[key])) for key, kind in _HEAD_KEYS if api_kwargs.get(key)]
    for key in _BODY_KEYS:
        items = api_kwargs.get(key)
        if isinstance(items, list):
            pieces += [(_item_kind(item), _digest(item)) for item in items]
    return tuple(pieces)


def diverged_at(previous: Pieces | None, current: Pieces) -> str:
    """The kind of the first previous piece ``current`` lost: ``none`` while it extends ``previous``,
    ``truncated`` when it is shorter, ``unknown`` with nothing to compare against."""
    if not previous:
        return "unknown"
    for index, before in enumerate(previous):
        if index >= len(current):
            return "truncated"
        if current[index] != before:
            return before[0]
    return "none"
