"""SearXNG search via a user-hosted instance (``/search?format=json``, HTML fallback).

The JSON API is the primary path: it returns structured hits with a ``score``
field, so results can be ordered by relevance score. A self-hosted instance
that does not list ``json`` in ``search.formats`` (the shipped default) answers
HTTP 403 on that request — in that case the provider asks for ``format=html``,
the same rendered page a browser gets, and parses the result list. The fallback
works on every instance, private or public, with no ``formats`` config edit and
no ``link_token`` handshake.

Search-only — SearXNG aggregates upstream engines but does not fetch URLs.
Env: ``SEARXNG_URL=http://localhost:8080``.
"""

from __future__ import annotations

import html
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from plugins.web._common import (
    BaseWebSearchProvider,
    provider_env,
    search_fail,
    search_ok,
    setup_schema,
    titled_rows,
)

logger = logging.getLogger(__name__)

# --- HTML fallback parsing --------------------------------------------------
# SearXNG renders each hit as <article class="result ...">; the ``result``
# prefix covers every type variant (result-default, result-images, ...).
_ARTICLE_RE = re.compile(r'<article[^>]*class="result[^"]*"[^>]*>(.*?)</article>', re.DOTALL)
_TITLE_URL_RE = re.compile(r'<h3[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.+?)</a>', re.DOTALL)
# SearXNG renders ``content empty_element`` for a hit whose engine supplied no
# description; its body is a UI placeholder ("This site did not provide any
# description."), so it must not be reported as snippet text.
_SNIPPET_RE = re.compile(r'<p[^>]+class="content(?! empty_element)[^"]*"[^>]*>(.+?)</p>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
# A rendered result page wraps its hits in <div id="urls" role="main">. A body
# without that container is not a result page at all — a proxy or bot-challenge
# page, or a Werkzeug error page served with 200.
_RESULTS_CONTAINER = 'id="urls"'
# Zero hits render this alert block inside the results container ("No results
# were found."). The sentence is translated per locale; the markup is not.
_NO_RESULTS_RE = re.compile(r'<div[^>]+class="dialog-error-block"[^>]*>')

# No Accept-Language: the instance decides the language from its own
# ``search.default_lang`` (or the browser-style ``language`` query parameter a
# caller may pass). A fixed header here would bias every user's results toward
# one locale.
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Hermes SearXNG Provider) AppleWebKit/537.36 Chrome/126.0",
    "Accept": "text/html, application/xhtml+xml, */*",
}


def _plain_text(fragment: str) -> str:
    """Strip inline markup, decode HTML entities, collapse runs of whitespace.

    SearXNG renders title and snippet with Jinja's ``|safe``, so engines that
    return entity-encoded text ("&quot;", "&#x27;") reach us verbatim. Tags are
    removed before unescaping so an engine-supplied ``&lt;b&gt;`` survives as
    literal text instead of being stripped as markup.
    """
    text = html.unescape(_TAG_RE.sub("", fragment))
    return re.sub(r"\s+", " ", text).strip()


def _parse_html_results(body: str, limit: int) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Parse a SearXNG HTML result page into ``titled_rows`` input.

    Returns ``(rows, error)``. ``error`` is None for a real result page —
    including a genuine no-results page, which yields an empty list — and a
    message when the body is not a parseable result page. The distinction
    matters: a page that cannot be parsed must fail so the caller's failure
    handling (and the search memo) see an error instead of an empty success.

    HTML output is already relevance-ordered, so nothing is re-sorted;
    ``limit`` is a hard cap.
    """
    blocks = _ARTICLE_RE.findall(body)
    rows: List[Dict[str, str]] = []
    for block in blocks:
        match = _TITLE_URL_RE.search(block)
        if match is None:
            continue  # container without a parsable title link
        # The href is attribute-encoded in the markup: ``?a=1&amp;b=2`` must
        # come back as ``?a=1&b=2`` or the second query parameter is corrupted.
        url = html.unescape(match.group(1).strip())
        title = _plain_text(match.group(2))
        if not url or not title:
            continue
        snippet_match = _SNIPPET_RE.search(block)
        snippet = _plain_text(snippet_match.group(1)) if snippet_match else ""
        rows.append({"title": title, "url": url, "content": snippet})
        if len(rows) >= limit:
            break
    if rows:
        return rows, None
    if blocks:
        return [], "SearXNG returned results that could not be parsed"
    if _RESULTS_CONTAINER in body and _NO_RESULTS_RE.search(body):
        return [], None  # genuine "No results were found." page
    return [], "SearXNG did not return a result page"


def _html_search(base_url: str, query: str, limit: int) -> Tuple[Optional[List[Dict[str, Any]]], Optional[dict[str, Any]]]:
    """HTML fallback: fetch the rendered result page and parse it."""
    try:
        resp = httpx.get(
            f"{base_url}/search",
            params={"q": query, "format": "html", "pageno": 1},
            headers=_BROWSER_HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.warning("SearXNG HTTP error: %s", exc)
        return None, search_fail(f"SearXNG returned HTTP {exc.response.status_code}")
    except httpx.RequestError as exc:
        logger.warning("SearXNG request error: %s", exc)
        return None, search_fail(f"Could not reach SearXNG at {base_url}: {exc}")

    rows, error = _parse_html_results(resp.text, limit)
    if error is not None:
        logger.warning("SearXNG HTML fallback: %s", error)
        return None, search_fail(error)
    logger.info("SearXNG search '%s': %d results (html fallback, limit %d)", query, len(rows), limit)
    return titled_rows(rows, "content"), None


class SearXNGWebSearchProvider(BaseWebSearchProvider):
    """Search via a user-hosted SearXNG instance."""

    NAME = "searxng"
    DISPLAY_NAME = "SearXNG"
    KEY_ENV = "SEARXNG_URL"

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        base_url = provider_env("SEARXNG_URL").rstrip("/")
        if not base_url:
            return search_fail("SEARXNG_URL is not set")

        web_results, failure = self._json_search(base_url, query, limit)
        if failure is not None:
            return failure
        if web_results is None:
            web_results, failure = _html_search(base_url, query, limit)
            if failure is not None:
                return failure
        return search_ok(web_results)

    def _json_search(
        self, base_url: str, query: str, limit: int,
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[dict[str, Any]]]:
        """JSON API path.

        ``(rows, None)`` on success; ``(None, None)`` when the instance does
        not serve JSON (403 — ``json`` missing from ``search.formats`` — or a
        non-JSON body), which tells the caller to fall back to HTML; otherwise
        ``(None, failure)``.
        """
        try:
            resp = httpx.get(
                f"{base_url}/search",
                params={"q": query, "format": "json", "pageno": 1},
                headers={"Accept": "application/json"},
                timeout=15,
            )
            if resp.status_code == 403:
                return None, None
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.warning("SearXNG HTTP error: %s", exc)
            return None, search_fail(f"SearXNG returned HTTP {exc.response.status_code}")
        except httpx.RequestError as exc:
            logger.warning("SearXNG request error: %s", exc)
            return None, search_fail(f"Could not reach SearXNG at {base_url}: {exc}")
        try:
            data = resp.json()
        except ValueError:
            return None, None  # not JSON despite format=json — try the HTML page

        raw_results = data.get("results", [])
        # SearXNG may return a score field; sort descending and cap to limit.
        sorted_results = sorted(raw_results, key=lambda r: float(r.get("score", 0)), reverse=True)[:limit]
        web_results = titled_rows(sorted_results, "content")
        logger.info("SearXNG search '%s': %d results (from %d raw, limit %d)", query, len(web_results), len(raw_results), limit)
        return web_results, None

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "SearXNG", "free · self-hosted", "Free, privacy-respecting metasearch. Point SEARXNG_URL at your instance.",
            "SEARXNG_URL", "SearXNG instance URL (e.g. http://localhost:8080)", "https://searx.space/",
        )
