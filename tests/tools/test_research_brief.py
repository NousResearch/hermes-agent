"""Research briefs bound the web tools: review before retrieval, hard domain limits, ranked
preferences and quarantine of pages fetched under an amended brief."""

import json

import pytest

from agent import web_search_registry
from agent.web_search_provider import WebSearchProvider
from hermes_cli.research_command import dispatch_research_command
from tools import web_tools

SESSION = "research-brief-test-session"


class _FakeWeb(WebSearchProvider):
    def __init__(self, *, domain_filter: bool, hits: list[str], during_extract=None):
        self.domain_filter, self.hits, self.during_extract = domain_filter, hits, during_extract
        self.search_calls: list[tuple] = []
        self.extract_calls: list[list[str]] = []
        self.redirects: dict[str, str] = {}

    @property
    def name(self) -> str:
        return "brief-fake"

    @property
    def display_name(self) -> str:
        return "Brief Fake"

    def is_available(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return True

    def supports_domain_filter(self) -> bool:
        return self.domain_filter

    def _result(self, urls):
        return {"success": True, "data": {"web": [
            {"url": u, "title": u, "description": "", "position": i + 1} for i, u in enumerate(urls)]}}

    def search(self, query, limit=5):
        self.search_calls.append((query, None))
        return self._result(self.hits)

    def search_within(self, query, limit, domains):
        self.search_calls.append((query, tuple(domains)))
        return self._result([u for u in self.hits if any(web_tools._url_host(u).endswith(d) for d in domains)])

    async def extract(self, urls, **kwargs):
        self.extract_calls.append(list(urls))
        if self.during_extract:
            self.during_extract()
        return [{"url": self.redirects.get(u, u), "title": "", "content": "page text"} for u in urls]


@pytest.fixture
def web(monkeypatch):
    with web_search_registry._lock:
        previous = dict(web_search_registry._providers)
        web_search_registry._providers.clear()
    monkeypatch.setenv("HERMES_SESSION_ID", SESSION)
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)

    async def _safe(_url):
        return True

    monkeypatch.setattr(web_tools, "async_is_safe_url", _safe)

    def install(**kwargs):
        provider = _FakeWeb(**kwargs)
        with web_search_registry._lock:
            web_search_registry._providers.clear()
        web_search_registry.register_provider(provider)
        monkeypatch.setattr(web_tools, "_load_web_config",
                            lambda: {"search_backend": provider.name, "extract_backend": provider.name})
        return provider

    yield install
    with web_search_registry._lock:
        web_search_registry._providers.clear()
        web_search_registry._providers.update(previous)


def _research(arg):
    return dispatch_research_command(SESSION, arg)


def _search(query="q", limit=5):
    return json.loads(web_tools.web_search_tool(query, limit))


async def _extract(urls):
    return json.loads(await web_tools.web_extract_tool(urls))


@pytest.mark.asyncio
async def test_brief_under_review_charges_nothing_and_survives_cancel_and_reopen(web):
    provider = web(domain_filter=True, hits=["https://a.example.com/x"])
    _research("How do heat pumps perform in cold climates?")
    _research("set geography Nordic countries")

    assert "Paused" in _search()["error"]
    assert "Paused" in (await _extract(["https://a.example.com/x"]))["error"]
    assert provider.search_calls == [] and provider.extract_calls == []  # nothing retrieved before review

    assert "cancelled" in _research("cancel").output.lower()
    reopened = _research("reopen")
    assert "Nordic countries" in reopened.output and _search()["error"].startswith("Paused")
    approved = _research("approve")
    assert "Geography: Nordic countries" in approved.prompt and approved.prompt.startswith("Research brief, revision 1")
    assert _search()["success"] and len(provider.search_calls) == 1


@pytest.mark.asyncio
async def test_only_domains_are_a_hard_limit_on_search_fetch_and_redirects(web):
    hits = ["https://docs.example.org/a", "https://api.docs.example.org/b", "https://docs.example.org.evil.test/c"]
    _research("What changed in the v2 API?")
    _research("set only docs.example.org")
    _research("approve")

    unfiltered = web(domain_filter=False, hits=hits)
    refused = _search("v2 changes")
    assert not refused["success"] and "cannot restrict results to domains" in refused["error"]
    assert unfiltered.search_calls == []  # never silently broadened

    provider = web(domain_filter=True, hits=hits)
    result = _search("v2 changes")
    assert provider.search_calls == [("v2 changes", ("docs.example.org",))]
    assert [h["url"] for h in result["data"]["web"]] == hits[:2]

    provider.redirects["https://docs.example.org/moved"] = "https://93.184.215.14/landing"
    pages = (await _extract(["https://docs.example.org.evil.test/c", "https://docs.example.org/moved"]))["results"]
    assert provider.extract_calls == [["https://docs.example.org/moved"]]  # off-domain refused before fetch
    assert "outside the research brief's domains" in pages[0]["error"]
    assert pages[1]["blocked_by_policy"]["rule"] == "quarantined" and pages[1]["content"] == ""  # redirect off the allowed domains


def test_preferred_domains_rank_first_without_restricting(web):
    _research("Best practices for zero-downtime database migrations")
    _research("set prefer postgresql.org")
    _research("approve")

    provider = web(domain_filter=True, hits=["https://blog.example.com/m", "https://www.example.net/z"])
    provider.search_within = lambda query, limit, domains: provider._result(provider.hits)  # a filter that leaks
    empty = _search()
    assert [h["source_group"] for h in empty["data"]["web"]] == ["general", "general"]
    meta = empty["research_brief"]
    assert meta["preferred"]["results"] == 0 and "No result came from the preferred domains" in meta["note"]

    web(domain_filter=True, hits=["https://blog.example.com/m", "https://www.postgresql.org/docs/", "https://postgresql.org/docs"])
    ranked = _search("migrations")["data"]["web"]
    assert [h["source_group"] for h in ranked] == ["preferred", "general"]  # deduplicated canonical URL
    assert ranked[0]["url"].endswith("postgresql.org/docs/")


@pytest.mark.asyncio
async def test_page_fetched_after_an_amendment_is_quarantined(web):
    _research("Compare grid storage costs")
    _research("approve")
    web(domain_filter=True, hits=[],
        during_extract=lambda: (_research("set avoid storage-vendor.example"), _research("approve")))

    pages = (await _extract(["https://storage-vendor.example/report", "https://iea.example.org/x"]))["results"]
    assert pages[0]["blocked_by_policy"]["rule"] == "quarantined" and "revision 2" in pages[0]["error"]
    assert pages[1]["content"] == "page text"
