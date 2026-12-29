"""OpenRouter web search plugin — bundled, auto-loaded."""
from __future__ import annotations

from plugins.web.openrouter.provider import OpenRouterWebSearchProvider


def register(ctx) -> None:
    ctx.register_web_search_provider(OpenRouterWebSearchProvider())
