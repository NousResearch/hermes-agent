"""Context.dev web search + extract plugin — bundled, auto-loaded; keyless-ring member."""
from __future__ import annotations
from plugins.web.context.provider import ContextWebSearchProvider


def register(ctx) -> None:
    ctx.register_web_search_provider(ContextWebSearchProvider())
