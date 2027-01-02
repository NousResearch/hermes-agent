"""Keenable may answer a fetch from a stored page copy of any age, unmarked, unless ``max_age_hours`` is sent."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from plugins.web import keyless_mcp
from plugins.web.keenable import provider as keenable
from tools import web_result_cache, web_tools
from tools.web_tools_extract import EMPTY_CONTENT_ERROR

URL = "https://t.test/x"


@pytest.fixture(params=["keyless", "keyed"])
def extract(request, monkeypatch):
    if request.param == "keyless":
        return keyless_mcp.keenable_extract_keyless
    monkeypatch.setattr(keenable, "provider_env", lambda _k: "test-key")
    monkeypatch.setattr(keenable, "use_keyless", lambda *_a: False)
    return keenable.KeenableWebSearchProvider().extract


def _fetch(extract, url=URL, **page):
    body = json.dumps({"results": [{"url": url, "title": "T", "content": "body", **page}]})
    reply = SimpleNamespace(status_code=200, headers={"Content-Type": "application/json"},
                            content=body.encode(), text=body, json=lambda: json.loads(body))
    with patch("requests.post", return_value=reply) as post:
        [entry] = extract([url])
    return entry, post.call_args.kwargs["json"]


@pytest.mark.parametrize(("config", "url", "hours"), [
    ({}, URL, 20 / 60),
    ({"cache_ttl_minutes": 60}, URL, 1),
    ({"cache_ttl_minutes": 999_999}, URL, 24),  # the cache's own ceiling, inside what the API accepts
    ({"cache_enabled": False}, URL, 0),
    ({"cache_exempt_hosts": ["t.test"]}, URL, 0),
    ({}, "http://localhost:3000/x", 0),
])
def test_request_bounds_the_stored_copys_age(extract, monkeypatch, config, url, hours):
    monkeypatch.setattr(web_result_cache, "_web_config", lambda: config)
    _, sent = _fetch(extract, url)
    assert sent["urls"] == [url]
    assert sent["retrieval"]["max_age_hours"] == pytest.approx(hours)


@pytest.mark.parametrize(("page", "stale"), [({}, False), ({"stale": False}, False), ({"stale": True}, True)])
def test_entry_carries_the_stale_flag_and_the_page_untouched(extract, page, stale):
    entry, _ = _fetch(extract, **page)
    assert (entry.get("stale", False), entry["content"], entry["raw_content"]) == (stale, "body", "body")


@pytest.fixture
def web_extract(monkeypatch, tmp_path):
    """``web_extract`` over a backend that returns *entry*; the real cache, in a temp dir. Returns (result, calls)."""
    calls = []

    class _Backend:
        name = display_name = "stub"

        def extract(self, urls, format=None):
            calls.append(urls)
            return [{"url": URL, "title": "T", "error": None, **self.entry}]

    async def safe(_url):
        return True

    backend = _Backend()
    monkeypatch.setattr(web_result_cache, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(web_result_cache, "_web_config", dict)
    monkeypatch.setattr(web_tools, "_get_extract_backend", lambda: "stub")
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_resolve_extract_provider", lambda _b: (backend, None))
    monkeypatch.setattr(web_tools, "async_is_safe_url", safe)
    monkeypatch.setattr("tools.web_tools_extract._rescue_eligible", lambda _p: False)

    def run(**entry):
        backend.entry = entry
        [result] = json.loads(asyncio.run(web_tools.web_extract_tool([URL])))["results"]
        return result, len(calls)

    return run


def test_model_is_told_and_the_next_call_retries_live(web_extract):
    result, _ = web_extract(content="old body", stale=True)
    assert "may be out of date" in result["content"] and result["content"].endswith("old body")
    result, calls = web_extract(content="new body")
    assert (result["content"], calls) == ("new body", 2)
    assert web_extract(content="unused")[1] == 2  # control: a fresh page is cached


def test_stale_keenable_page_reaches_the_model_through_the_real_adapter(web_extract, monkeypatch):
    """Keenable's reply to the tool's output: a long page, reported under a URL other than the one asked for."""
    monkeypatch.setattr(keenable, "provider_env", lambda _k: "test-key")
    monkeypatch.setattr(keenable, "use_keyless", lambda *_a: False)
    provider = keenable.KeenableWebSearchProvider()
    monkeypatch.setattr(web_tools, "_resolve_extract_provider", lambda _b: (provider, None))

    async def safe(_url):
        return True

    monkeypatch.setattr("utils.url_safety.async_is_safe_url", safe)
    monkeypatch.setattr("tools.website_policy.check_website_access", lambda *_a, **_k: None)
    body = json.dumps({"results": [{"url": "https://t.test/", "title": "T", "content": "line\n" * 20_000, "stale": True}]})
    reply = SimpleNamespace(status_code=200, headers={"Content-Type": "application/json"},
                            content=body.encode(), text=body, json=lambda: json.loads(body))
    with patch("requests.post", return_value=reply) as post:
        for _ in range(2):
            [result] = json.loads(asyncio.run(web_tools.web_extract_tool([URL])))["results"]
            assert "may be out of date" in result["content"][:200] and "TRUNCATED" in result["content"]
    assert post.call_count == 2  # not cached: the second call asked again


@pytest.mark.parametrize(("title", "content", "error"), [
    ("T", "SQLite format 3\x00 rows", "binary content"),
    ("Just a moment...", "x" * 1950, "anti-bot verification"),
    ("T", " \n", EMPTY_CONTENT_ERROR),
])
def test_stale_copy_still_meets_the_content_checks(web_extract, title, content, error):
    result, _ = web_extract(title=title, content=content, stale=True)
    assert error in result["error"] and "out of date" not in result["content"]
