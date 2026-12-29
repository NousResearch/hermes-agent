"""Tool-call arguments with their secrets hidden, for a progress line."""

from __future__ import annotations

from typing import Any

from agent.redact_structured import distinct_keys, redact_structured
from agent.redaction.cut import Hide, hidden_head

# Ends a string while it is checked as JSON. Rules that read a value up to the next space (``PASSWORD=***``)
# would take the closing quote along, and then the whole string has to be hidden. It counts as a space.
_END = "\u2003"


def hide_tool_args(args: Any, hide: Hide, *, limit: int | None = None) -> Any:
    """*args* with every string hidden by *hide*, then as a whole for what only a name gives away
    (``"password": ...``, ``["--token", ...]``). *limit* cuts each string, never through a secret.

    Strings go first and by themselves: in JSON a line break reads ``\\n``, and its letter in front of a key
    keeps the patterns from seeing the key."""
    return _without_end(redact_structured(_hide_strings(args, hide, limit), hide=hide))


def _hide_strings(value: Any, hide: Hide, limit: int | None) -> Any:
    if isinstance(value, dict):
        names = distinct_keys(value, [hide(k) if isinstance(k, str) else k for k in value])
        return {name: _hide_strings(v, hide, limit) for name, v in zip(names, value.values(), strict=True)}
    if isinstance(value, list):
        return [_hide_strings(v, hide, limit) for v in value]
    if isinstance(value, tuple):
        return tuple(_hide_strings(v, hide, limit) for v in value)
    if not isinstance(value, str):
        return value
    if limit is not None and len(value) > limit:
        # No clean cut (one long word with a key in it): then the hidden text is what gets cut.
        value = hidden_head(value, limit, hide) or hide(value)[:limit]
    text = hide(value)
    # A bare word keeps its shape: ``["--token", "abc"]`` is recognised by its exact elements.
    return text + _END if "=" in text or len(text.split(None, 1)) > 1 or text.endswith(_END) else text


def _without_end(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_end(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_end(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_without_end(v) for v in value)
    return value.removesuffix(_END) if isinstance(value, str) else value
