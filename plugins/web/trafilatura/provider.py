"""Local page-to-text extraction with Trafilatura (extract only, no key).

Hermes fetches the page itself (httpx, honoring HTTP(S)_PROXY, SSRF check on every redirect hop and the
website policy on the final URL); only the HTML goes to Trafilatura, which runs in a separate interpreter
(``TRAFILATURA_PYTHON``, default ``/opt/trafilatura/bin/python``) so its lxml stack never enters the sealed
Hermes venv. Pages Trafilatura cannot handle well (PDFs, JS-only pages, near-empty text) come back as
per-URL errors, which ``web.extract_fallback_backend`` (e.g. firecrawl) retries.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from typing import Any
from urllib.parse import urljoin

from agent.web_search_provider import WebSearchProvider
from plugins.web._common import document, page_error, setup_schema

logger = logging.getLogger(__name__)

_DEFAULT_PYTHON = "/opt/trafilatura/bin/python"
_MAX_BYTES = 8 * 1024 * 1024
_MAX_REDIRECTS = 5
_FETCH_TIMEOUT_S = 20.0
_PARSE_TIMEOUT_S = 30.0
_MIN_TEXT_CHARS = 200
# Bot-check / JS-wall pages: hand them to the fallback (Firecrawl renders JS) instead of returning the wall.
_CHALLENGE_MARKERS = ("enable javascript", "javascript is disabled", "javascript is required", "just a moment",
                      "checking your browser", "verify you are human", "habilite o javascript", "ative o javascript")
_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0"

# Runs in the Trafilatura interpreter: HTML on stdin, JSON {title, text} on stdout.
_PARSE_SCRIPT = r"""
import json, sys
import trafilatura
url, fmt = sys.argv[1], sys.argv[2]
html = sys.stdin.buffer.read().decode("utf-8", "replace")
text = trafilatura.extract(html, url=url, output_format=fmt, include_links=True, include_tables=True,
                           include_comments=False, favor_recall=True) or ""
meta = trafilatura.extract_metadata(html, default_url=url)
title = (meta.title if meta and meta.title else "") or ""
date = (meta.date if meta and meta.date else "") or ""
sys.stdout.write(json.dumps({"title": title, "date": date, "text": text}))
"""


def _python() -> str:
    return os.getenv("TRAFILATURA_PYTHON", "").strip() or _DEFAULT_PYTHON


def _fetch(url: str) -> tuple[str, str, str]:
    """Return (final_url, content_type, html). Raises ValueError with a user-facing reason."""
    import httpx
    from tools.url_safety import is_safe_url
    from tools.website_policy import check_website_access

    headers = {"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
               "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8"}
    current = url
    with httpx.Client(timeout=_FETCH_TIMEOUT_S, follow_redirects=False, headers=headers) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            if not is_safe_url(current):
                raise ValueError("Blocked: URL targets a private or internal network address")
            if blocked := check_website_access(current):
                raise ValueError(blocked.get("message") or "Blocked by website policy")
            with client.stream("GET", current) as resp:
                if resp.is_redirect and resp.headers.get("location"):
                    current = urljoin(current, resp.headers["location"])
                    continue
                if resp.status_code >= 400:
                    raise ValueError(f"HTTP {resp.status_code} from origin")
                ctype = resp.headers.get("content-type", "").lower()
                if "html" not in ctype and "xml" not in ctype and "text/plain" not in ctype:
                    raise ValueError(f"Unsupported content type for Trafilatura: {ctype or 'unknown'}")
                body = bytearray()
                for chunk in resp.iter_bytes():
                    body.extend(chunk)
                    if len(body) > _MAX_BYTES:
                        raise ValueError("Page too large for local extraction")
                encoding = resp.encoding or "utf-8"
                return current, ctype, bytes(body).decode(encoding, "replace")
    raise ValueError("Too many redirects")


def _parse(html: str, url: str, fmt: str) -> dict[str, Any]:
    proc = subprocess.run(
        [_python(), "-I", "-W", "ignore", "-c", _PARSE_SCRIPT, url, fmt], input=html.encode("utf-8"),
        capture_output=True, timeout=_PARSE_TIMEOUT_S, check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"Trafilatura failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return json.loads(proc.stdout.decode("utf-8") or "{}")


def _extract_one(url: str, fmt: str) -> dict[str, Any]:
    try:
        final_url, _ctype, html = _fetch(url)
        if "text/plain" in _ctype:
            parsed = {"title": "", "text": html}
        else:
            parsed = _parse(html, final_url, fmt)
    except subprocess.TimeoutExpired:
        return page_error(url, "Trafilatura timed out")
    except Exception as exc:  # network errors, blocks, unsupported types
        return page_error(url, str(exc)[:300] or exc.__class__.__name__)
    text = (parsed.get("text") or "").strip()
    if len(text) < _MIN_TEXT_CHARS:
        return page_error(url, "Trafilatura found no main text (JS-rendered or empty page)")
    if len(text) < 2000 and any(marker in text.casefold() for marker in _CHALLENGE_MARKERS):
        return page_error(url, "Page is a JavaScript/bot-check wall; needs a rendering extractor")
    if parsed.get("date"):
        text = f"Data: {parsed['date']}\n\n{text}"
    return document(final_url, parsed.get("title") or "", text, source_url=url)


class TrafilaturaWebExtractProvider(WebSearchProvider):
    """Extract-only provider."""

    @property
    def name(self) -> str:
        return "trafilatura"

    @property
    def display_name(self) -> str:
        return "Trafilatura"

    def is_available(self) -> bool:
        return os.path.exists(_python())

    def supports_search(self) -> bool:
        return False

    def supports_extract(self) -> bool:
        return True

    async def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        fmt = "markdown" if kwargs.get("format") in (None, "markdown") else "txt"
        logger.info("Trafilatura extract: %d URL(s)", len(urls))
        return list(await asyncio.gather(*(asyncio.to_thread(_extract_one, u, fmt) for u in urls)))

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "Trafilatura", "free · local", "Local main-text extraction (no key). Needs the Trafilatura interpreter (TRAFILATURA_PYTHON).",
        )
