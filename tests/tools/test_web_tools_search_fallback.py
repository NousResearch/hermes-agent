"""``web.search_fallback_backend`` as a list walks every backend in order until one has results."""

import pytest

import tools.web_tools as wt


class _Provider:
    def __init__(self, name):
        self.name = name

    def supports_search(self):
        return True


def _ok(name):
    return {"success": True, "data": {"web": [{"url": f"https://{name}.example", "title": name}]}}


@pytest.fixture
def providers(monkeypatch):
    registry = {n: _Provider(n) for n in ("searxng", "ddgs", "brave-free")}
    monkeypatch.setattr("agent.web_search_registry.get_provider", lambda name: registry.get(name))
    return registry


@pytest.mark.parametrize("value", [["ddgs", "brave-free"], "ddgs, brave-free", "ddgs,brave-free"])
def test_fallback_walks_list_until_results(value, providers, monkeypatch):
    calls = []

    def search(provider, query, limit):
        calls.append(provider.name)
        if provider.name == "ddgs":
            raise RuntimeError("ddgs rate limited")
        return _ok(provider.name)

    monkeypatch.setattr(wt, "_load_web_config", lambda: {"search_fallback_backend": value})
    monkeypatch.setattr(wt, "_memoized_search", search)
    out = wt._search_with_configured_fallback(providers["searxng"], "q", 5, {"success": False, "error": "searxng down"})
    assert calls == ["ddgs", "brave-free"]
    assert out["data"]["web"][0]["title"] == "brave-free"
    assert out["fallback_from"]["backend"] == "searxng"


def test_fallback_skips_empty_results_and_unknown_backends(providers, monkeypatch):
    calls = []

    def search(provider, query, limit):
        calls.append(provider.name)
        return {"success": True, "data": {"web": []}} if provider.name == "ddgs" else _ok(provider.name)

    monkeypatch.setattr(wt, "_load_web_config", lambda: {"search_fallback_backend": ["nope", "searxng", "ddgs", "brave-free"]})
    monkeypatch.setattr(wt, "_memoized_search", search)
    out = wt._search_with_configured_fallback(providers["searxng"], "q", 5, {"success": True, "data": {"web": []}})
    assert calls == ["ddgs", "brave-free"]  # unknown and the primary itself are skipped
    assert out["data"]["web"][0]["title"] == "brave-free"


def test_primary_results_are_kept(providers, monkeypatch):
    monkeypatch.setattr(wt, "_memoized_search", lambda *a: pytest.fail("no fallback when the primary has results"))
    primary = _ok("searxng")
    assert wt._search_with_configured_fallback(providers["searxng"], "q", 5, primary) is primary


def test_all_fail_returns_primary_error(providers, monkeypatch):
    monkeypatch.setattr(wt, "_load_web_config", lambda: {"search_fallback_backend": ["ddgs", "brave-free"]})
    monkeypatch.setattr(wt, "_memoized_search", lambda p, q, l: {"success": False, "error": f"{p.name} failed"})
    primary = {"success": False, "error": "searxng down"}
    assert wt._search_with_configured_fallback(providers["searxng"], "q", 5, primary) is primary
