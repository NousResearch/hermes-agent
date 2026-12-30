"""Exercise the Exa depth argument through the registered web search tool."""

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
    monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"max_depth": "deep"})
    return search


def _search(**args):
    return json.loads(registry.dispatch("web_search", {"query": "Hermes docs", "limit": 2, **args}))


def test_exa_depth_is_forwarded_and_cached_separately(exa_search):
    for value in ('quick', 'deep', 'quick'):
        assert _search(depth=value)["success"]
    assert _search()["success"]
    args = {"num_results": 10, "contents": {"highlights": True}}
    assert exa_search.call_args_list == [
        call("Hermes docs", **args, type='lite'),
        call("Hermes docs", **args, type='deep'),
        call("Hermes docs", **args),
    ]


def test_exa_deep_signals_an_empty_search(exa_search):
    exa_search.return_value = SimpleNamespace(results=[])
    result = _search(depth="deep")
    assert exa_search.call_args.kwargs["type"] == "deep"
    assert result["data"]["web"] == []
    assert result["gather_aborted"] is True


def test_exa_deep_requires_user_opt_in(exa_search, monkeypatch):
    monkeypatch.setattr(web_tools, "_load_web_config", dict)
    capped = _search(depth="deep")
    assert capped["success"]
    assert "web.max_depth" in capped["data"]["depth_note"]
    assert "type" not in exa_search.call_args.kwargs
