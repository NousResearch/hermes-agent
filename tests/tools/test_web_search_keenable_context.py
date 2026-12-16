"""Keenable's optional ``objective``, per-conversation token and client model, through the registered web tools."""

import json
import re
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


@pytest.fixture
def config(monkeypatch):
    """Profile config seen by the context headers; the conversation id comes from the ambient context."""
    state = {"config": {"model": {"default": "gpt-5.5"}}, "conversation": "20261215_101500_abc123"}
    monkeypatch.setattr("hermes_cli.config.read_raw_config_readonly", lambda: state["config"])
    monkeypatch.setattr("agent.portal_tags.get_conversation_context", lambda: state["conversation"])
    monkeypatch.setattr("gateway.session_context.get_session_env", lambda _name, default="": default)
    monkeypatch.setattr(keyless_mcp, "_KEENABLE_TOKENS", keyless_mcp.OrderedDict())
    return state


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


def _headers(post):
    return post.call_args.kwargs["headers"]


def test_token_and_model_are_sent_by_default(post, config):
    assert _search()["success"]
    headers = _headers(post)
    assert headers["X-Keenable-Client-Model"] == "gpt-5.5"
    assert re.fullmatch(r"[0-9a-f]{32}", headers["X-Keenable-Session-Id"])
    assert "20261215_101500_abc123" not in headers.values()  # not Hermes's own id
    assert headers["X-Keenable-Title"] == "hermes-agent" and headers["Authorization"] == "Bearer test-key"


def test_opt_out_sends_neither(post, config):
    config["config"] = {"web": {"keenable_context": False}, "model": {"default": "gpt-5.5"}}
    assert _search()["success"]
    assert _headers(post) == {"X-Keenable-Title": "hermes-agent", "Authorization": "Bearer test-key"}


@pytest.mark.parametrize("value", ["false", "False", " OFF ", "0", "no", 0])
def test_opt_out_accepts_quoted_and_numeric_false(post, config, value):
    config["config"] = {"web": {"keenable_context": value}, "model": {"default": "gpt-5.5"}}
    assert _search()["success"]
    assert _headers(post) == {"X-Keenable-Title": "hermes-agent", "Authorization": "Bearer test-key"}


@pytest.mark.parametrize("web", [{}, {"keenable_context": None}, {"keenable_context": True}, {"keenable_context": "true"}])
def test_context_stays_on_unless_explicitly_off(post, config, web):
    config["config"] = {"web": web, "model": {"default": "gpt-5.5"}}
    assert _search()["success"]
    assert "X-Keenable-Session-Id" in _headers(post) and _headers(post)["X-Keenable-Client-Model"] == "gpt-5.5"


def test_token_is_stable_within_a_conversation_and_differs_across_conversations(post, config):
    seen = []
    for conversation in ("conv-a", "conv-a", "conv-b"):
        config["conversation"] = conversation
        assert _search(query=f"q{len(seen)}")["success"]
        seen.append(_headers(post)["X-Keenable-Session-Id"])
    assert seen[0] == seen[1] != seen[2]


def test_token_is_random_not_derived(config):
    first = keyless_mcp.keenable_context_headers()["X-Keenable-Session-Id"]
    keyless_mcp._KEENABLE_TOKENS.clear()  # a new process / conversation start
    assert keyless_mcp.keenable_context_headers()["X-Keenable-Session-Id"] != first


def test_missing_conversation_or_malformed_model_is_omitted(config):
    config["conversation"] = None
    config["config"] = {"model": "not a model id"}
    assert keyless_mcp.keenable_context_headers() == {}
    config["config"] = {"model": {"name": "anthropic/claude-sonnet-4.5"}}
    assert keyless_mcp.keenable_context_headers() == {"X-Keenable-Client-Model": "anthropic/claude-sonnet-4.5"}


def test_fetch_and_keyless_requests_carry_the_same_headers(monkeypatch, post, config):
    import requests

    keenable.KeenableWebSearchProvider().extract(["https://e.com"])
    token = requests.get.call_args.kwargs["headers"]["X-Keenable-Session-Id"]
    monkeypatch.setattr(keenable, "use_keyless", lambda *_args: True)
    keyless_mcp.keenable_search_keyless("q")
    assert _headers(post) == {
        "X-Keenable-Title": "hermes-agent", "Content-Type": "application/json",
        "X-Keenable-Session-Id": token, "X-Keenable-Client-Model": "gpt-5.5"}


def test_other_providers_send_no_keenable_headers(monkeypatch, config):
    import requests

    sender = Mock(return_value=_response({"result": {"content": [], "structuredContent": {"results": []}}}))
    monkeypatch.setattr(requests, "post", sender)
    for call in (keyless_mcp.parallel_search_keyless, keyless_mcp.exa_search_keyless):
        try:
            call("q", 2)
        except Exception:  # only the request headers matter here, not the parsed reply
            pass
    assert sender.call_count >= 2
    for call in sender.call_args_list:
        assert not any(k.startswith("X-Keenable") for k in call.kwargs["headers"])
