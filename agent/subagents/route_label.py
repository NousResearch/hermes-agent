"""How every subagent surface names what a child runs on: ``model · provider · effort``."""

from __future__ import annotations

from typing import Any, Optional


def reasoning_word(reasoning_config: Any) -> Optional[str]:
    """``reasoning_config`` dict -> its level word (``none`` when disabled), None when unset (provider default)."""
    if not isinstance(reasoning_config, dict):
        return None
    if reasoning_config.get("enabled", True) is False:
        return "none"
    effort = reasoning_config.get("effort")
    return effort if isinstance(effort, str) and effort else None


def effective_effort(child: Any) -> Optional[str]:
    """The level the child runs at. A persistent setting (``ultra``) is resolved per request, so it reads the
    level last sent (None before the first request), never the setting."""
    from hermes_cli.reasoning_persistent import is_persistent

    reasoning = getattr(child, "reasoning_config", None)
    if isinstance(reasoning, dict) and reasoning.get("enabled", True) and is_persistent(reasoning.get("effort")):
        reasoning = getattr(child, "_wire_reasoning_config", None)
    return reasoning_word(reasoning)


def live_route(child: Any) -> dict[str, Optional[str]]:
    """``provider`` and ``reasoning_effort`` read off the live child (a fallback or a persistent level moves them)."""
    provider = getattr(child, "provider", None)
    return {"provider": provider if isinstance(provider, str) and provider else None,
            "reasoning_effort": effective_effort(child)}


def describe_child_model(model: Any, provider: Any, effort: Any) -> str:
    """``claude-haiku-4-5 · anthropic · low``. Empty parts are omitted; an unset effort reads ``default``."""
    parts = [str(part).strip() for part in (model, provider) if isinstance(part, str) and part.strip()]
    parts.append(effort.strip() if isinstance(effort, str) and effort.strip() else "default")
    return " · ".join(parts)
