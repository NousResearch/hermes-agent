"""Slack Web API options and response normalization shared by text and file posts."""

from typing import Any, Optional

_BOOL_WORDS = frozenset({"1", "0", "true", "false", "yes", "no", "on", "off"})


def unfurl_kwargs(extra: Optional[dict[str, Any]]) -> dict[str, bool]:
    """Explicitly configured link-preview controls (omitted key = Slack default). String bools are
    coerced (config tooling persists YAML bools as strings); junk is dropped, NOT coerced to False,
    so bad config keeps Slack's default rather than suppressing previews."""
    settings = extra or {}
    kwargs: dict[str, bool] = {}
    for key in ("unfurl_links", "unfurl_media"):
        val = settings.get(key)
        if isinstance(val, bool):
            kwargs[key] = val
        elif isinstance(val, str) and val.strip().lower() in _BOOL_WORDS:
            kwargs[key] = val.strip().lower() in {"1", "true", "yes", "on"}
    return kwargs


def response_payload(response: Any) -> dict[str, Any]:
    """Return a Slack Web API response as a plain dict (``{}`` for unknown shapes).
    ``SlackResponse`` is mapping-like but not a ``dict``, so an ``isinstance(resp, dict)`` gate is
    always False at runtime and silently degrades results; normalize here instead."""
    if isinstance(response, dict):
        return response
    data = getattr(response, "data", None)
    return data if isinstance(data, dict) else {}
