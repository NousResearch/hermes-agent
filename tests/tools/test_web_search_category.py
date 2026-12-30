"""Exercise the Exa category argument through the registered web search tool."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import tools.web_result_cache as result_cache
from agent import web_search_registry
from plugins.web.exa import provider as exa
from tools import web_tools
from tools.registry import registry


@pytest.fixture
def exa_search(monkeypatch):
    search = Mock(return_value=SimpleNamespace(results=[
        SimpleNamespace(url="https://example.com/result", title="Result", highlights=["Excerpt"]),
    ]))
    monkeypatch.setattr(exa, "_get_exa_client", lambda: SimpleNamespace(search=search))
    monkeypatch.setattr(exa, "provider_env", lambda _key: "test-key")
    monkeypatch.setattr(exa, "use_keyless", lambda *_args: False)
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_get_search_backend", lambda: "exa")
    monkeypatch.setattr(web_search_registry, "get_provider", lambda _name: exa.ExaWebSearchProvider())
    monkeypatch.setattr(result_cache, "search_memo", result_cache.SearchMemo())
    monkeypatch.setattr(result_cache, "_web_config", dict)
    monkeypatch.setattr(web_tools, "_load_web_config", dict)
    return search


def _search(**args):
    return json.loads(registry.dispatch("web_search", {"query": "Hermes docs", "limit": 2, **args}))


def test_exa_category_is_forwarded_and_cached_separately(exa_search):
    for value in ('people', 'company', 'people'):
        assert _search(category=value)["success"]
    assert _search()["success"]
    args = {"num_results": 10, "contents": {"highlights": True}}
    assert exa_search.call_args_list == [
        call("Hermes docs", **args, category='people'),
        call("Hermes docs", **args, category='company'),
        call("Hermes docs", **args),
    ]


def test_exa_category_signals_an_empty_search(exa_search):
    exa_search.return_value = SimpleNamespace(results=[])
    result = _search(category="people")
    assert exa_search.call_args.kwargs["category"] == "people"
    assert result["data"]["web"] == []
    assert result["gather_aborted"] is True


def test_exa_category_validates_the_request_and_respects_free_tier(exa_search, monkeypatch):
    assert _search(category="bogus")["success"] is False
    assert _search(category='people')["success"]
    monkeypatch.setattr(exa, "use_keyless", lambda *_args: True)
    result = _search(category='people')
    assert result["success"] is False
    assert "Exa" in result["error"] and "Paid" in result["error"]
    exa_search.assert_called_once()


def test_exa_category_does_not_fall_back_without_the_argument(exa_search, monkeypatch):
    exa_search.side_effect = RuntimeError("HTTP 503")
    rescue = Mock(side_effect=AssertionError("a fallback would drop the category"))
    monkeypatch.setattr(web_tools, "_rescue_eligible", lambda _provider: True)
    monkeypatch.setattr(web_tools, "_rescue_search", rescue)
    assert _search(category='people')["success"] is False
    rescue.assert_not_called()
