"""Firecrawl search rows carry the ``web_search`` contract keys even when a page has no snippet.

``execute_code`` documents rows as ``{url, title, description}``, so scripts index them directly.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from plugins.web import keyless_mcp
from plugins.web.firecrawl import provider

_REST_ROWS = [
    {"url": "https://a.example", "title": "A", "description": "snippet", "position": 1},
    {"url": "https://b.example", "position": 2, "category": "pdf"},
]


class _SdkRow:
    """An SDK ``SearchResultWeb``: optional fields are dumped as ``None`` instead of left out."""

    def __init__(self, **fields):
        self._fields = {"title": None, "description": None, "position": None, "category": None, **fields}

    def model_dump(self):
        return dict(self._fields)


@pytest.mark.parametrize("response", [
    {"success": True, "data": {"web": _REST_ROWS}},
    {"success": True, "data": _REST_ROWS},
    SimpleNamespace(web=[_SdkRow(**row) for row in _REST_ROWS]),
], ids=["rest", "gateway-list", "sdk"])
def test_rows_without_a_snippet_keep_string_title_and_description(response):
    full, bare = provider._extract_web_search_results(response)

    assert (full["title"], full["description"]) == ("A", "snippet")
    assert (bare["title"], bare["description"]) == ("", "")
    assert (bare["url"], bare["position"], bare["category"]) == ("https://b.example", 2, "pdf")


def test_keyless_ring_rows_can_be_indexed(monkeypatch):
    class Client:
        def search(self, *, query, limit):
            return {"success": True, "data": {"web": _REST_ROWS}}

    monkeypatch.setattr(provider, "_KeylessFirecrawlClient", Client)

    rows = keyless_mcp.firecrawl_search_keyless("q", 2)["data"]["web"]

    assert [row["description"][:200] for row in rows] == ["snippet", ""]
