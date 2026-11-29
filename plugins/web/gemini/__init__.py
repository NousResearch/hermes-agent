"""Google Gemini web search plugin — bundled, auto-loaded.

Google Search grounding through the Gemini API (generateContent with the
google_search tool): the model answers the query against live Google Search
and returns source links. Search-only — extraction stays on whichever
extract backend is selected (the grounding API returns an answer plus cited
sources, not page contents).
"""
from __future__ import annotations

from plugins.web.gemini.provider import GeminiWebSearchProvider


def register(ctx) -> None:
    ctx.register_web_search_provider(GeminiWebSearchProvider())