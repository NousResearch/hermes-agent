"""Context.dev web provider: keyed and keyless search/extract against the real request and ring code.

Only the HTTP call is stubbed; resolution, the keyless ring hand-off, failover classification and the
result shapes run for real.
"""

from types import SimpleNamespace

import pytest

from plugins.web import keyless_mcp
from plugins.web.context import provider as context_provider
from plugins.web.context.provider import ContextWebSearchProvider

_SEARCH_RESULTS = {"results": [
    {"url": f"https://r{i}.test/", "title": f"R{i}", "description": f"about r{i}"} for i in range(10)
]}


def _scrape_ok(url: str, final_url: str) -> dict:
    return {
        "url": final_url,
        "markdown": {"requested": True, "success": True, "data": "# Page"},
        "metadata": {"title": "Page"},
    }


def _scrape_failed(error_code: str, message: str) -> dict:
    return {"url": "https://t.test/x", "markdown": {"requested": True, "success": False, "data": None,
                                                     "error_code": error_code, "message": message}}


class _Api:
    """Records every request and answers from a (path -> response) table."""

    def __init__(self, routes: dict):
        self.routes = routes
        self.calls: list[SimpleNamespace] = []

    def post(self, url, *, json, headers, timeout):
        self.calls.append(SimpleNamespace(url=url, json=json, headers=headers))
        status, body = self.routes[url.removeprefix("https://api.context.dev/v1")](json)
        return SimpleNamespace(status_code=status, text=str(body), json=lambda: body)


@pytest.fixture
def api(monkeypatch):
    def _install(routes: dict) -> _Api:
        fake = _Api(routes)
        monkeypatch.setattr(context_provider.httpx, "post", fake.post)
        return fake

    return _install


@pytest.fixture
def key(monkeypatch):
    def _set(value: str) -> None:
        monkeypatch.setattr(context_provider, "provider_env", lambda name: value)
        monkeypatch.setattr(keyless_mcp, "provider_tier", lambda name: "auto")
        monkeypatch.setattr(keyless_mcp, "keyless_enabled", lambda: True)
        # Pin the ring to Context.dev so a keyless call starts here deterministically.
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda name: name == "context")

    return _set


def test_keyless_search_sends_no_credential_and_lets_the_free_tier_size_results(api, key):
    key("")
    fake = api({"/web/search": lambda body: (200, _SEARCH_RESULTS)})

    out = ContextWebSearchProvider().search("hermes agent", limit=3)

    assert out == {"success": True, "data": {"web": [
        {"url": f"https://r{i}.test/", "title": f"R{i}", "description": f"about r{i}", "position": i + 1}
        for i in range(3)
    ]}}
    [call] = fake.calls
    assert call.json == {"query": "hermes agent"}
    assert "Authorization" not in call.headers
    assert call.headers["X-Context-Agent"] == "hermes-agent"


def test_keyed_search_sends_the_key_and_requests_the_limit(api, key):
    key("ctx-key")
    fake = api({"/web/search": lambda body: (200, _SEARCH_RESULTS)})

    out = ContextWebSearchProvider().search("hermes agent", limit=7)

    assert len(out["data"]["web"]) == 7
    [call] = fake.calls
    assert call.json == {"query": "hermes agent", "numResults": 7}
    assert call.headers["Authorization"] == "Bearer ctx-key"


@pytest.mark.parametrize("status", [401, 402, 429, 503])
def test_keyless_search_refusal_walks_the_ring(api, key, monkeypatch, status):
    key("")
    api({"/web/search": lambda body: (status, '{"message":"Keyless access isn\'t available for this request."}')})
    monkeypatch.setitem(
        keyless_mcp._KEYLESS_SEARCHERS, "exa",
        lambda q, l: {"success": True, "data": {"web": [{"url": "https://exa.test/"}]}},
    )

    out = ContextWebSearchProvider().search("q")

    assert out["success"] is True
    assert out["data"]["served_by"] == "exa"


def test_keyless_search_bad_request_does_not_walk_the_ring(api, key, monkeypatch):
    key("")
    api({"/web/search": lambda body: (400, '{"message":"query is required"}')})
    monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, "exa", lambda q, l: pytest.fail("ring walked on a 400"))

    out = ContextWebSearchProvider().search("q")

    assert out["success"] is False
    assert out["error"].startswith("Keyless Context.dev search failed: HTTP 400: ")
    assert "CONTEXT_DEV_API_KEY" in out["error"]


def test_paid_tier_without_key_reports_the_missing_key_and_calls_nothing(api, key, monkeypatch):
    key("")
    monkeypatch.setattr(keyless_mcp, "provider_tier", lambda name: "paid")
    fake = api({})

    out = ContextWebSearchProvider().search("q")

    assert out["success"] is False
    assert out["error"].startswith("CONTEXT_DEV_API_KEY is not set.")
    assert fake.calls == []


def test_keyless_extract_reports_the_redirect_target_and_the_requested_url(api, key):
    key("")
    fake = api({"/web/scrape": lambda body: (200, _scrape_ok(body["url"], "https://t.test/final"))})

    [entry] = ContextWebSearchProvider().extract(["https://t.test/x"])

    assert entry == {
        "url": "https://t.test/final", "title": "Page", "content": "# Page", "raw_content": "# Page",
        "metadata": {"sourceURL": "https://t.test/x", "title": "Page"},
    }
    [call] = fake.calls
    assert call.json["formats"] == {"markdown": True}
    assert "Authorization" not in call.headers


def test_extract_names_a_target_404_as_an_origin_error(api, key):
    key("ctx-key")
    api({"/web/scrape": lambda body: (200, _scrape_failed("NOT_FOUND", "The page returned HTTP 404."))})

    [entry] = ContextWebSearchProvider().extract(["https://t.test/x"])

    assert entry["error"] == "HTTP 404 from origin"


def test_extract_keeps_context_dev_reason_for_other_page_failures(api, key):
    key("ctx-key")
    api({"/web/scrape": lambda body: (200, _scrape_failed("WEBSITE_BLOCKED", "The site served an anti-bot challenge."))})

    [entry] = ContextWebSearchProvider().extract(["https://t.test/x"])

    assert entry["error"] == "Context.dev extract failed: The site served an anti-bot challenge."


def test_keyless_extract_rate_limit_on_every_url_walks_the_ring(api, key, monkeypatch):
    key("")
    api({"/web/scrape": lambda body: (429, '{"message":"Too many keyless requests."}')})
    monkeypatch.setitem(
        keyless_mcp._KEYLESS_EXTRACTORS, "exa",
        lambda urls: [{"url": u, "title": "", "content": "from exa"} for u in urls],
    )

    entries = ContextWebSearchProvider().extract(["https://t.test/a", "https://t.test/b"])

    assert [e["content"] for e in entries] == ["from exa", "from exa"]


def test_keyed_extract_failure_on_one_url_leaves_the_others(api, key):
    key("ctx-key")

    def _scrape(body):
        if body["url"].endswith("/bad"):
            return 500, '{"message":"Internal Server Error"}'
        return 200, _scrape_ok(body["url"], body["url"])

    api({"/web/scrape": _scrape})

    good, bad = ContextWebSearchProvider().extract(["https://t.test/good", "https://t.test/bad"])

    assert good["content"] == "# Page"
    assert bad["error"].startswith("Context.dev extract failed: HTTP 500: ")


def test_picker_offers_free_and_paid_rows():
    schema = ContextWebSearchProvider().get_setup_schema()

    assert (schema["name"], schema["web_tier"], schema["env_vars"]) == ("Context.dev · Free (keyless)", "free", [])
    [paid] = schema["variants"]
    assert paid["web_tier"] == "paid"
    assert [v["key"] for v in paid["env_vars"]] == ["CONTEXT_DEV_API_KEY"]
