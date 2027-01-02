"""Perplexity web backend — search + snippets dispatch through the real tools."""

import asyncio
import json
import os
from unittest.mock import MagicMock, patch

from tests.tools.conftest import register_all_web_providers


def _ok(payload):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.text = json.dumps(payload)
    return resp


def _assert_hermes_identity_headers(headers):
    """Both Perplexity endpoints carry the Hermes identity headers (same set as Kimi/OpenCode)
    plus Perplexity's integration header."""
    from hermes_cli.version_info import get_version_info

    assert headers["HTTP-Referer"] == "https://hermes-agent.nousresearch.com"
    assert headers["X-Title"] == "Hermes Agent"
    assert headers["User-Agent"] == f"HermesAgent/{get_version_info().base_version}"
    assert headers["X-Pplx-Integration"] == "hermes-agent"


def test_search_dispatch_maps_search_api_shape():
    """web_search on backend=perplexity hits /search with Bearer auth and maps snippet→description."""
    import tools.web_tools as wt

    register_all_web_providers()
    payload = {
        "results": [
            {"title": "Bloom filter", "url": "https://en.wikipedia.org/wiki/Bloom_filter",
             "snippet": "space-efficient probabilistic structure", "date": "2004-04-17"},
        ],
        "id": "abc",
    }
    with patch.dict(os.environ, {"PERPLEXITY_API_KEY": "pplx-test"}), \
         patch.object(wt, "_get_search_backend", return_value="perplexity"), \
         patch("plugins.web.perplexity.provider.httpx.post", return_value=_ok(payload)) as post:
        out = json.loads(wt.web_search_tool("bloom filter", limit=3))

    assert post.call_args.args[0] == "https://api.perplexity.ai/search"
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer pplx-test"
    _assert_hermes_identity_headers(post.call_args.kwargs["headers"])
    body = post.call_args.kwargs["json"]
    assert body["query"] == "bloom filter"
    assert 1 <= body["max_results"] <= 20  # dispatcher bucket-rounds the fetch limit
    assert body["search_context_size"] == "low"
    assert out["success"] is True
    assert out["data"]["web"][0] == {
        "title": "Bloom filter",
        "url": "https://en.wikipedia.org/wiki/Bloom_filter",
        "description": "space-efficient probabilistic structure",
        "position": 1,
    }


def test_extract_dispatch_snippets_per_url_and_missing_key(public_dns):
    """web_extract on backend=perplexity posts every URL to /sdk/content/snippets;
    a URL the backend failed carries ``error`` instead of content; no key → error, no HTTP.
    ``public_dns`` serves the SSRF guard's lookups of tokio.rs / docs.rs."""
    import tools.web_tools as wt

    register_all_web_providers()
    urls = ["https://tokio.rs/tokio/tutorial", "https://docs.rs/smol"]
    payload = {"results": [
        {"url": urls[0], "text": "Tokio is an asynchronous runtime … for Rust.", "tokens_count": 12},
        {"url": urls[1], "error": "Page not found or unavailable."},
    ]}
    with patch.dict(os.environ, {"PERPLEXITY_API_KEY": "pplx-test"}), \
         patch.object(wt, "_get_extract_backend", return_value="perplexity"), \
         patch("plugins.web.perplexity.provider.httpx.post", return_value=_ok(payload)) as post:
        out = json.loads(asyncio.run(wt.web_extract_tool(urls)))

    assert post.call_args.args[0] == "https://api.perplexity.ai/sdk/content/snippets"
    _assert_hermes_identity_headers(post.call_args.kwargs["headers"])
    body = post.call_args.kwargs["json"]
    assert body["urls"] == urls
    assert body["query"] == "tokio tutorial smol"
    assert body["max_tokens_per_page"] <= body["max_tokens"]
    by_url = {r["url"]: r for r in out["results"]}
    assert "Tokio is an asynchronous runtime" in by_url[urls[0]]["content"]
    assert by_url[urls[1]]["error"] == "Page not found or unavailable."

    with patch.dict(os.environ, {}, clear=False), \
         patch("plugins.web.perplexity.provider.httpx.post") as post:
        os.environ.pop("PERPLEXITY_API_KEY", None)
        from plugins.web.perplexity.provider import PerplexityWebSearchProvider
        p = PerplexityWebSearchProvider()
        assert p.is_available() is False
        res = p.search("x")
        assert res["success"] is False and "PERPLEXITY_API_KEY" in res["error"]
        docs = p.extract(["https://example.com"])
        assert "PERPLEXITY_API_KEY" in docs[0]["error"]
        post.assert_not_called()


def test_an_error_that_quotes_our_header_does_not_carry_the_key(monkeypatch, public_dns):
    """Perplexity builds its error results by hand; a refused call and a per-URL error can both quote the key."""
    import tools.web_tools as wt
    from tools import web_tools_rescue

    register_all_web_providers()
    key = "pplx-" + "Q7" * 12
    url = "https://docs.rs/smol"
    quoted = f"Invalid credentials: Bearer {key}. See the API settings"
    refused = MagicMock(status_code=401, text=quoted)
    monkeypatch.setenv("PERPLEXITY_API_KEY", key)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setattr(web_tools_rescue, "_keyless_rescue_enabled", lambda: False)
    monkeypatch.setattr(wt, "_get_search_backend", lambda: "perplexity")
    monkeypatch.setattr(wt, "_get_extract_backend", lambda: "perplexity")

    errors = []
    with patch("plugins.web.perplexity.provider.httpx.post", return_value=refused):
        errors.append(json.loads(wt.web_search_tool("q"))["error"])
        errors.append(json.loads(asyncio.run(wt.web_extract_tool([url])))["results"][0]["error"])
    with patch("plugins.web.perplexity.provider.httpx.post", return_value=_ok({"results": [{"url": url, "error": quoted}]})):
        errors.append(json.loads(asyncio.run(wt.web_extract_tool([url])))["results"][0]["error"])

    for error in errors:
        assert key not in error
        assert error.startswith("Invalid credentials: Bearer ")
        assert error.endswith("See the API settings")
