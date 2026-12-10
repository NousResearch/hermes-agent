"""Context.dev (https://www.context.dev) web search + page extraction — keyless-ring member.

Env: ``CONTEXT_DEV_API_KEY`` (optional; the keyless free tier works without it).
Config: ``web.provider_tier.context: free|paid`` pins the tier (unset = auto).
Keyed and keyless calls hit the same two endpoints; keyless simply omits ``Authorization``.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from plugins.web._common import (
    SEARCH_LIMIT_CAP, BaseWebSearchProvider, document, keyless_extract, keyless_search, keyless_variant_schema,
    origin_http_error, page_error, provider_env, run_extract, run_search, search_fail, search_ok, use_keyless, web_hit,
)

logger = logging.getLogger(__name__)

_API_URL = "https://api.context.dev/v1"
_SIGNUP_URL = "https://www.context.dev/signup"
_KEY_ENV = "CONTEXT_DEV_API_KEY"
_MISSING_KEY = f"{_KEY_ENV} is not set. Create a free key at {_SIGNUP_URL}, or select Context.dev · Free (keyless) in `hermes tools`."
_TIMEOUT_SECONDS = 60
# Names the integration for Context.dev's per-client usage stats; no user identifiers are sent.
_AGENT_HEADER = "hermes-agent"
_SCRAPE_BODY = {
    "formats": {"markdown": True},
    "sharedParams": {"mainContentOnly": True},
    "markdownParams": {"includeLinks": True, "includeImages": False},
}
# Scrape reports a target page's own answer as a per-format error code, not as its HTTP status.
_ORIGIN_STATUS_BY_ERROR_CODE = {"NOT_FOUND": 404}


def search_rows(query: str, limit: int, api_key: str) -> list[dict[str, Any]]:
    """``POST /web/search`` rows, at most *limit*. Keyless omits ``numResults``: the free tier caps the
    count itself and refuses an explicit count above its cap."""
    wanted = min(max(1, int(limit)), SEARCH_LIMIT_CAP)
    payload: dict[str, Any] = {"query": query, "numResults": wanted} if api_key else {"query": query}
    results = _post("/web/search", payload, api_key).get("results") or []
    return [
        web_hit(r.get("url") or "", r.get("title") or "", r.get("description") or "", i + 1)
        for i, r in enumerate(results[:wanted])
    ]


def scrape_page(url: str, api_key: str) -> dict[str, Any]:
    """``POST /web/scrape`` as Markdown; ``url`` is the post-redirect page, ``sourceURL`` the requested one."""
    data = _post("/web/scrape", {"url": url, **_SCRAPE_BODY}, api_key)
    markdown = data.get("markdown") or {}
    if markdown.get("success"):
        title = (data.get("metadata") or {}).get("title") or ""
        return document(data.get("url") or url, title, markdown.get("data") or "", source_url=url)
    reason = markdown.get("message") or "no Markdown returned"
    origin = origin_http_error(_ORIGIN_STATUS_BY_ERROR_CODE.get(markdown.get("error_code")))
    return page_error(url, origin or f"Context.dev extract failed: {reason}")


def _post(path: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Non-2xx raises ValueError led by the status, so the keyless ring reads 401/402/429/5xx refusals and
    Context.dev's own message (rate limit, signup link) reaches the model."""
    headers = {"X-Context-Agent": _AGENT_HEADER}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = httpx.post(f"{_API_URL}{path}", json=payload, headers=headers, timeout=_TIMEOUT_SECONDS)
    if response.status_code >= 400:
        body = (response.text or "").strip()[:300]
        raise ValueError(f"HTTP {response.status_code}: {body}" if body else f"HTTP {response.status_code}")
    return response.json()


class ContextWebSearchProvider(BaseWebSearchProvider):
    """Context.dev search + extract provider (keyed or keyless)."""

    NAME = "context"
    DISPLAY_NAME = "Context.dev"
    KEY_ENV = _KEY_ENV
    EXTRACT = True
    KEYLESS = True

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        def _body() -> dict[str, Any]:
            api_key = provider_env(_KEY_ENV)
            if use_keyless("context", api_key):
                return keyless_search("Context.dev", "context", query, limit, logger)
            if not api_key:
                return search_fail(_MISSING_KEY)
            logger.info("Context.dev search: '%s' (limit=%d)", query, limit)
            return search_ok(search_rows(query, limit, api_key))

        return run_search("Context.dev", logger, _body, verbatim_value_error=False)

    def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        def _body() -> list[dict[str, Any]]:
            api_key = provider_env(_KEY_ENV)
            if use_keyless("context", api_key):
                return keyless_extract("Context.dev", "context", urls, logger)
            if not api_key:
                return [page_error(url, _MISSING_KEY) for url in urls]
            logger.info("Context.dev extract: %d URL(s)", len(urls))
            return [_scrape_or_error(url, api_key) for url in urls]

        return run_extract("Context.dev", logger, urls, _body, verbatim_value_error=False)

    def get_setup_schema(self) -> dict[str, Any]:
        return keyless_variant_schema(
            "Context.dev", _KEY_ENV, _SIGNUP_URL,
            free_tag="Live web search + page-to-Markdown extraction on Context.dev's anonymous free tier.",
            paid_tag="Live web search + page-to-Markdown extraction with a free Context.dev key: higher limits, no card required.",
        )


def _scrape_or_error(url: str, api_key: str) -> dict[str, Any]:
    try:
        return scrape_page(url, api_key)
    except (httpx.HTTPError, ValueError) as exc:  # transport failure; HTTP >= 400 or a non-JSON body
        return page_error(url, f"Context.dev extract failed: {exc}")
