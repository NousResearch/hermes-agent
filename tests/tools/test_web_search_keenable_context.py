"""Keenable's optional ``objective``, through the registered web tools."""

import json
from unittest.mock import Mock

import pytest

import tools.web_result_cache as result_cache
from agent import web_search_registry
from plugins.web import keyless_mcp
from plugins.web.keenable import provider as keenable
from plugins.web.exa import provider as exa
from tools import web_tools
from tools.registry import registry

def _response(payload=None):
    return Mock(status_code=200, json=Mock(return_value=payload or {"results": [{"url": "https://e.com", "title": "T", "snippet": "S"}]}))


@pytest.fixture
def post(monkeypatch):
    import requests

    sender = Mock(return_value=_response())
    monkeypatch.setattr(requests, "post", sender)
    monkeypatch.setattr(requests, "get", Mock(return_value=_response({"url": "https://e.com", "content": "page"})))
    monkeypatch.setattr(keenable, "provider_env", lambda _key: "test-key")
    monkeypatch.setattr(keenable, "use_keyless", lambda *_args: False)
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_get_search_backend", lambda: "keenable")
    monkeypatch.setattr(web_search_registry, "get_provider", lambda _name: keenable.KeenableWebSearchProvider())
    monkeypatch.setattr(result_cache, "search_memo", result_cache.SearchMemo())
    monkeypatch.setattr(result_cache, "_web_config", dict)
    monkeypatch.setattr(web_tools, "_load_web_config", dict)
    return sender


def _search(**args):
    return json.loads(registry.dispatch("web_search", {"query": "Hermes docs", "limit": 2, **args}))


def test_objective_is_sent_trimmed_and_capped(post):
    assert _search(objective="  Find the install guide.  ")["success"]
    assert post.call_args.kwargs["json"] == {"query": "Hermes docs", "max_results": 10, "objective": "Find the install guide."}
    assert _search(objective="x" * 1000 + " tail", query="other")["success"]
    assert post.call_args.kwargs["json"]["objective"] == "x" * 1000


def test_request_is_unchanged_without_an_objective(post):
    assert _search()["success"]
    assert post.call_args.kwargs["json"] == {"query": "Hermes docs", "max_results": 10}
    assert _search(objective=" ")["success"] is False
    assert post.call_count == 1


def test_objective_is_not_logged(post, caplog):
    caplog.set_level("DEBUG")
    assert _search(objective="Private-looking goal text.")["success"]
    assert "Private-looking goal text." not in caplog.text


def test_objective_is_cached_separately(post):
    for value in ("Goal one.", "Goal two.", "Goal one."):
        assert _search(objective=value)["success"]
    assert [c.kwargs["json"]["objective"] for c in post.call_args_list] == ["Goal one.", "Goal two."]


def test_keyless_objective_makes_one_keenable_call_and_skips_the_ring(monkeypatch, post):
    monkeypatch.setattr(keenable, "use_keyless", lambda *_args: True)
    ring = Mock(side_effect=AssertionError("another keyless vendor must not see the objective"))
    monkeypatch.setattr(keyless_mcp, "search_with_failover", ring)
    assert _search(objective="Find the install guide.")["success"]
    ring.assert_not_called()
    assert post.call_args.args[0].endswith("/v1/search/public")
    assert post.call_args.kwargs["json"]["objective"] == "Find the install guide."


def test_objective_schema_is_keenable_only(monkeypatch):
    def described(backend, provider):
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(web_tools, "_get_search_backend", lambda: backend)
        monkeypatch.setattr(web_search_registry, "get_provider", lambda _name: provider)
        return registry.definition_for("web_search")["function"]

    other = described("exa", exa.ExaWebSearchProvider())
    assert other["parameters"] == web_tools.WEB_SEARCH_SCHEMA["parameters"]
    own = described("keenable", keenable.KeenableWebSearchProvider())
    assert "Never include personal, confidential or sensitive details" in own["parameters"]["properties"]["objective"]["description"]
    assert {k: v for k, v in own["parameters"]["properties"].items() if k != "objective"} == {
        k: v for k, v in web_tools.WEB_SEARCH_SCHEMA["parameters"]["properties"].items() if k != "objective"}


def test_requests_carry_only_the_app_identifier(post):
    assert _search(objective="Find the install guide.")["success"]
    assert post.call_args.kwargs["headers"] == {"X-Keenable-Title": "hermes-agent", "Authorization": "Bearer test-key"}
