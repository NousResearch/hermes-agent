"""Exa web search + extract plugin — bundled, auto-loaded (sync SDK; dispatcher wraps async callers). Also
registers Exa's filtered search and Agent runs as tools, shown only when ``EXA_API_KEY`` is set."""
from __future__ import annotations
from plugins.web.exa.provider import ExaWebSearchProvider
from plugins.web.exa.tools import (
    ADVANCED_SEARCH_SCHEMA, AGENT_RUN_SCHEMA, handle_advanced_search, handle_agent_run, has_exa_key)


def register(ctx) -> None:
    ctx.register_web_search_provider(ExaWebSearchProvider())
    for schema, handler, emoji in ((ADVANCED_SEARCH_SCHEMA, handle_advanced_search, "🔎"),
                                   (AGENT_RUN_SCHEMA, handle_agent_run, "🧭")):
        ctx.register_tool(
            name=schema["name"], toolset="web", schema=schema, handler=handler, check_fn=has_exa_key,
            requires_env=["EXA_API_KEY"], emoji=emoji)
