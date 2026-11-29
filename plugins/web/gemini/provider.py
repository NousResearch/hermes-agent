"""Google Gemini web search — native Google Search grounding via the Gemini API.

``POST /v1beta/models/<model>:generateContent`` with ``tools=[{"google_search": {}}]``:
the model grounds its answer against live Google Search and cites web sources.
Search-only (``supports_extract() -> False``); ``web_extract`` keeps its own backend.

Env::

    GEMINI_API_KEY=...           # required (https://aistudio.google.com/apikey)
    GEMINI_SEARCH_MODEL=...      # optional; default gemini-flash-latest (rolling alias)
    GEMINI_API_BASE_URL=...      # optional; default https://generativelanguage.googleapis.com/v1beta

Result mapping::

    candidates[0].content.parts[].text                     -> data.answer (the grounded text)
    groundingMetadata.groundingChunks[*].web              -> data.web hits (title/domain, uri)
    groundingMetadata.groundingSupports[*].segment.text   -> per-chunk description (the cited snippet)

``data.answer`` is an extra key beyond the historical ``{web: [...]}`` wire shape;
``web_search`` passes the provider dict through verbatim, so consumers that only
read ``data.web`` are unaffected. When grounding returns no web chunks (direct
factual answers), the search still succeeds with ``answer`` set and zero hits.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from plugins.web._common import (
    SEARCH_LIMIT_CAP,
    BaseWebSearchProvider,
    http_status_detail,
    provider_env,
    run_search,
    search_fail,
    search_ok,
    setup_schema,
    title_hit,
)

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-flash-latest"
_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_KEY_URL = "https://aistudio.google.com/apikey"

# Keep one grounded answer + its citations inside a tool result without flooding
# the context window with the full multi-section response text.
_ANSWER_BUDGET = 4000
_SNIPPET_BUDGET = 500


class GeminiWebSearchProvider(BaseWebSearchProvider):
    """Google Search grounding via the Gemini API (search-only)."""

    NAME = "gemini"
    DISPLAY_NAME = "Google Gemini (grounded Google Search)"
    KEY_ENV = "GEMINI_API_KEY"
    EXTRACT = False

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        def _body() -> dict[str, Any]:
            api_key = provider_env(self.KEY_ENV)
            if not api_key:
                return search_fail(f"{self.KEY_ENV} is not set. Get a key at {_KEY_URL}")
            model = provider_env("GEMINI_SEARCH_MODEL") or _DEFAULT_MODEL
            base_url = (provider_env("GEMINI_API_BASE_URL") or _DEFAULT_BASE_URL).rstrip("/")
            url = f"{base_url}/models/{model}:generateContent"
            payload = {
                "contents": [{"role": "user", "parts": [{"text": query}]}],
                "tools": [{"google_search": {}}],
            }
            logger.info("Gemini grounded search: '%s' (model=%s, limit=%d)", query, model, limit)
            # Key rides the x-goog-api-key header, never the URL.
            response = httpx.post(
                url,
                json=payload,
                timeout=90,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            )
            if response.status_code >= 400:
                raise ValueError(http_status_detail(response))
            return self._normalize(response.json(), min(limit, SEARCH_LIMIT_CAP))

        return run_search("Gemini", logger, _body)

    @staticmethod
    def _normalize(data: dict[str, Any], limit: int) -> dict[str, Any]:
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or data.get("error") or "no candidates returned"
            return search_fail(f"Gemini grounding returned no candidates: {feedback}")

        candidate = candidates[0]
        answer = "".join(
            str(part.get("text", "")) for part in (candidate.get("content", {}).get("parts") or [])
        ).strip()
        grounding = candidate.get("groundingMetadata") or {}

        # Per-chunk cited snippet: groundingSupports segments index into groundingChunks.
        snippets: list[str] = [""] * len(grounding.get("groundingChunks") or [])
        for support in grounding.get("groundingSupports") or []:
            text = str((support.get("segment") or {}).get("text", "")).strip()
            if not text:
                continue
            for index in support.get("groundingChunkIndices") or []:
                if isinstance(index, int) and 0 <= index < len(snippets):
                    snippets[index] = f"{snippets[index]} {text}".strip()

        web_results = []
        for chunk, snippet in zip(grounding.get("groundingChunks") or [], snippets):
            web = chunk.get("web") or {}
            uri = str(web.get("uri", "")).strip()
            if not uri:
                continue
            web_results.append(
                title_hit(
                    str(web.get("title") or web.get("domain") or "")[:300],
                    uri,
                    snippet[:_SNIPPET_BUDGET],
                    len(web_results) + 1,
                )
            )
            if len(web_results) >= limit:
                break

        result = search_ok(web_results)
        if answer:
            # Extra key on data: verbatim pass-through in web_search_tool.
            result["data"]["answer"] = answer[:_ANSWER_BUDGET]
        elif not web_results:
            return search_fail("Gemini grounding returned neither an answer nor web sources")
        return result

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "Google Gemini", "search · grounding", "Grounded Google Search via the Gemini API (answer + cited sources). Search-only.",
            self.KEY_ENV, "Google AI Studio API key", _KEY_URL,
        )