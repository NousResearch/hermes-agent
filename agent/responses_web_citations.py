"""Project trusted-by-association Responses web annotations as inert Markdown links."""

from __future__ import annotations

import logging
import re
import string
from collections.abc import Callable
from typing import Any, TypedDict
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_REF = r"turn[0-9]+[a-z]{1,24}[0-9]+"
_MARKER = re.compile(rf"\ue200(?:cite)?(?:\ue202?{_REF})+\ue201|cite(?:{_REF})+")
_MAX_CITATIONS = 128


class WebCitation(TypedDict):
    type: str
    url: str
    title: str
    start_index: int
    end_index: int


def _get(annotation: Any, key: str) -> Any:
    return annotation.get(key) if isinstance(annotation, dict) else getattr(annotation, key, None)


def _http_host(url: Any) -> str | None:
    # Reject characters that can change the Markdown destination or that a
    # browser might normalize differently from urllib (notably backslashes).
    if not isinstance(url, str) or not url or len(url) > 4096 or any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 or char in "<>\\" for char in url
    ):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.username is None and parsed.port != 0:
            return parsed.hostname
    except ValueError:
        pass
    return None


def collect_web_citations(raw_annotations: Any) -> list[WebCitation]:
    """Keep the association from the provider, never order-match URLs to naked IDs."""
    if not isinstance(raw_annotations, list):
        return []
    citations: list[WebCitation] = []
    rejected = 0
    for annotation in raw_annotations[:_MAX_CITATIONS]:
        if _get(annotation, "type") != "url_citation":
            continue
        url, title = _get(annotation, "url"), _get(annotation, "title")
        start, end = _get(annotation, "start_index"), _get(annotation, "end_index")
        if not (host := _http_host(url)):
            rejected += 1
            continue
        citations.append({
            "type": "url_citation", "url": url, "title": title[:512] if isinstance(title, str) and title.strip() else host,
            "start_index": start if type(start) is int else -1, "end_index": end if type(end) is int else -1,
        })
    if rejected:
        logger.debug("Ignored %d invalid Responses citation URL(s).", rejected)
    return citations


def _link(citation: WebCitation) -> str:
    title = " ".join(citation["title"].split()) or "Source"
    label = "".join("\\" + char if char in string.punctuation else char for char in title)
    return f"[{label}](<{citation['url']}>)"


def project_web_citations(
    parts: list[dict[str, Any]], *, clean_text: Callable[[str], str],
) -> tuple[str, dict[str, str]]:
    """Replace exact marker spans; offer valid sources with ambiguous offsets separately.

    Offsets are scoped to one output-text part. Never slice human-readable
    content or infer a mapping from the order of markers and annotations.
    For parts containing code or math, list sources below the answer instead
    of inserting inline links. Clean unmatched transport markup only in the
    original text, never in the Markdown generated from citation metadata.
    """
    chunks: list[str] = []
    fallback: dict[str, str] = {}
    for part in parts:
        text = part["text"]
        by_span: dict[tuple[int, int], dict[str, str]] = {}
        for citation in part.get("annotations", []):
            start, end = citation["start_index"], citation["end_index"]
            url, link = citation["url"], _link(citation)
            if (0 <= start < end <= len(text) and end - start <= 2048 and "`" not in text and "~" not in text
                    and "$" not in text and "\\(" not in text and "\\[" not in text and _MARKER.fullmatch(text, start, end)):
                by_span.setdefault((start, end), {})[url] = link
            else:
                fallback.setdefault(url, link)
        cursor = 0
        for (start, end), links in sorted(by_span.items()):
            if start < cursor:
                for url, link in links.items():
                    fallback.setdefault(url, link)
                continue
            chunks.extend((clean_text(text[cursor:start]), " (" + "; ".join(links.values()) + ")"))
            cursor = end
        chunks.append(clean_text(text[cursor:]))
    return "".join(chunks), fallback
