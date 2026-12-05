"""Locate where a request stopped extending the previous one, and say what kind of change ended it.

A provider prefix cache hits only while each request starts with the prompt the previous request
rendered. This module cuts every primary request into ordered pieces (``model``, ``tools``,
``system`` / ``instructions``, then one piece per message or input item) and compares each piece
with the previous request's. The first piece that differs is where the cached prefix ended.

The comparison ignores what a provider never renders into the prompt: JSON key order, and moving a
cache breakpoint (``cache_control`` keys appear or vanish, a message's string content is wrapped in
or unwrapped from one text part). A live Claude route over Nous reads all of these as the same
cached prefix. A change of model starts a new baseline.

Each break gets one label:

- ``reformatted``: only the text of an embedded JSON string changed (tool-call ``arguments``
  re-serialized with other spacing or key order). Same call, different text: routes that render
  arguments verbatim (chat templates of open models) lose the cache for nothing.
- ``content``: the piece really changed (compression, a rebuilt system prompt, an edited row).
- ``truncated``: the request is shorter than the previous one at that point (compression, /undo).

Nothing is sent anywhere; the verdict is one INFO log line naming the piece, never its text.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

_STATE_ATTR = "_prompt_prefix_baseline"
_HEAD_KEYS = ("tools", "system", "instructions")
_BODY_KEYS = ("messages", "input")

DivergenceKind = Literal["reformatted", "content", "truncated"]


@dataclass(frozen=True)
class Piece:
    label: str
    raw: str


@dataclass(frozen=True)
class Divergence:
    index: int
    label: str
    kind: DivergenceKind
    previous_pieces: int
    current_pieces: int


def _rendered(value: Any) -> Any:
    """The value as the provider renders it: no breakpoint markers, a lone text part read as its text."""
    if isinstance(value, dict):
        rendered = {k: _rendered(v) for k, v in value.items() if k != "cache_control"}
        content = rendered.get("content")
        part = content[0] if isinstance(content, list) and len(content) == 1 else None
        if isinstance(part, dict) and part.keys() == {"type", "text"} and part["type"] == "text":
            rendered["content"] = part["text"]
        return rendered
    if isinstance(value, list):
        return [_rendered(v) for v in value]
    return value


def _wire(value: Any) -> str:
    return json.dumps(_rendered(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def _parsed_json_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _parsed_json_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_parsed_json_strings(v) for v in value]
    if isinstance(value, str) and value[:1] in "{[":
        try:
            return {"__json__": _parsed_json_strings(json.loads(value))}
        except ValueError:
            return value
    return value


def _piece_label(key: str, index: int, item: Any) -> str:
    role = (item.get("role") or item.get("type")) if isinstance(item, dict) else None
    return f"{key}[{index}]" + (f" ({role})" if role else "")


def request_pieces(api_kwargs: dict[str, Any]) -> list[Piece]:
    """The request in prefix order; pieces the request does not carry are left out."""
    pieces = [Piece("model", _wire(api_kwargs.get("model")))]
    pieces += [Piece(key, _wire(api_kwargs[key])) for key in _HEAD_KEYS if api_kwargs.get(key)]
    for key in _BODY_KEYS:
        items = api_kwargs.get(key)
        if isinstance(items, list):
            pieces += [Piece(_piece_label(key, i, item), _wire(item)) for i, item in enumerate(items)]
    return pieces


def find_divergence(previous: list[Piece], current: list[Piece]) -> Divergence | None:
    """None while ``current`` still starts with every piece of ``previous``."""
    for index, before in enumerate(previous):
        if index >= len(current):
            return Divergence(index, before.label, "truncated", len(previous), len(current))
        after = current[index]
        if after.raw == before.raw:
            continue
        same_call = _parsed_json_strings(json.loads(after.raw)) == _parsed_json_strings(json.loads(before.raw))
        kind: DivergenceKind = "reformatted" if same_call else "content"
        return Divergence(index, after.label, kind, len(previous), len(current))
    return None


def observe_request_prefix(agent: Any, api_kwargs: Any) -> Divergence | None:
    """Compare a completed primary request with the previous one on this agent, log a break, keep it as the baseline."""
    if not isinstance(api_kwargs, dict):
        return None
    current = request_pieces(api_kwargs)
    previous = getattr(agent, _STATE_ATTR, None)
    setattr(agent, _STATE_ATTR, current)
    if not previous or previous[0] != current[0]:
        return None
    divergence = find_divergence(previous, current)
    if divergence is not None:
        logger.info(
            "Prompt prefix diverged at piece %d/%d %s: %s (session=%s, now %d pieces)",
            divergence.index, divergence.previous_pieces, divergence.label, divergence.kind,
            getattr(agent, "session_id", None), divergence.current_pieces,
        )
    return divergence
