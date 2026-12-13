"""Detached JSON values for native middleware, never transport object copies."""

from __future__ import annotations

from math import isfinite
from types import MappingProxyType
from typing import Any

# This is a closed surface: clients, headers, extra_body, credentials, callbacks
# and new transport options stay with the owner, even when JSON-serializable.
_EDITABLE = frozenset(
    {
        "model",
        "messages",
        "input",
        "instructions",
        "system",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "temperature",
        "top_p",
        "top_k",
        "stop",
        "stop_sequences",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "stream",
        "stream_options",
        "response_format",
        "text",
        "reasoning",
        "reasoning_effort",
        "thinking",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "n",
    }
)


def tree(value: Any, *, freeze: bool = True, depth: int = 0) -> Any:
    """Copy finite JSON only; reject unsupported required data rather than truncate it."""
    if depth > 64:
        raise ValueError("middleware value too deep or cyclic")
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and isfinite(value):
        return value
    if type(value) in (list, tuple):
        items = [tree(item, freeze=freeze, depth=depth + 1) for item in value]
        return tuple(items) if freeze else items
    if type(value) in (dict, MappingProxyType):
        obj = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("middleware requires string keys")
            obj[key] = tree(item, freeze=freeze, depth=depth + 1)
        return MappingProxyType(obj) if freeze else obj
    raise ValueError("middleware requires finite JSON values")


def project(raw: dict[str, Any], model: bool) -> Any:
    """Detach even when the host had to fall back to a shallow request copy."""
    if type(raw) is not dict or any(type(key) is not str for key in raw):
        raise ValueError("unsupported middleware input")
    if model:
        raw = {key: value for key, value in raw.items() if key in _EDITABLE}
    return tree(raw)


def replace(raw: dict[str, Any], value: object, model: bool) -> dict[str, Any]:
    """Replace *all* modeled fields, preserving hidden fields by identity and position."""
    edits = tree(value, freeze=False)
    if type(edits) is not dict:
        raise TypeError("expected a middleware object")
    if not model:
        return edits
    if edits.keys() - _EDITABLE:
        raise ValueError("unsupported model request field")
    out = {}
    for key, item in raw.items():
        if key not in _EDITABLE:
            out[key] = item
        elif key in edits:
            out[key] = edits.pop(key)
    out.update(edits)
    return out
