"""An excluded fallback must not receive detached-review traffic (#93592)."""

from unittest.mock import patch

import httpx
import openai
import pytest

from agent.chat_completion_helpers import try_activate_fallback
from agent import route_binding
from tests.agent.test_fallback_first_request_key import _agent

MIMO_URL = "https://api.xiaomimimo.com/v1"
BACKUP_URL = "https://backup.example/v1"


def _config(monkeypatch, allowed):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "auxiliary": {"allowed_providers": allowed},
    })


@pytest.mark.parametrize("first,expected_resolutions", [
    ({"provider": "xiaomi", "model": "mimo"}, ["openrouter"]),
    ({"provider": "custom", "model": "mimo", "base_url": MIMO_URL}, ["openrouter"]),
    ({"provider": "custom", "model": "mimo"}, ["custom", "openrouter"]),
])
def test_review_skips_mimo_and_reaches_allowed_backup(monkeypatch, first, expected_resolutions):
    _assert_fallback_request(monkeypatch, first, expected_resolutions, ["backup.example"],
                             ["custom", "openrouter"], "background_review")


@pytest.mark.parametrize("allowed, origin", [(None, "background_review"), (["openrouter"], "chat")])
def test_fallback_keeps_legacy_route_outside_restricted_review(monkeypatch, allowed, origin):
    _assert_fallback_request(monkeypatch, {"provider": "xiaomi", "model": "mimo"},
                             ["xiaomi"], ["api.xiaomimimo.com"], allowed, origin)


def _assert_fallback_request(monkeypatch, first, expected_resolutions, expected_hosts, allowed, origin):
    _config(monkeypatch, allowed)
    agent = _agent(first)
    agent._turn_origin = origin
    agent._fallback_chain.append({"provider": "openrouter", "model": "backup"})
    resolved, sent = [], []

    def resolve(entry, provider, model):
        resolved.append(provider)
        client = openai.OpenAI(api_key="placeholder", base_url=BACKUP_URL if model == "backup" else MIMO_URL)
        return route_binding.RouteEntryClient(client, model, True, "chat_completions")

    def send(self, request, **kwargs):
        sent.append(request.url.host)
        return httpx.Response(200, json={"choices": []}, request=request)

    monkeypatch.setattr(route_binding, "resolve_route_entry_client", resolve)
    monkeypatch.setattr(httpx.Client, "send", send)
    assert try_activate_fallback(agent) is True
    agent.client.chat.completions.create(model=agent.model, messages=[{"role": "user", "content": "fixture"}])
    assert sent == expected_hosts
    assert resolved == expected_resolutions


def test_review_init_fallback_checks_the_resolved_endpoint(monkeypatch):
    from agent.agent_init import _routed_client_kwargs
    from agent.auxiliary_health import review_fork_initializing

    _config(monkeypatch, ["custom", "openrouter"])
    agent = _agent({"provider": "custom", "model": "mimo"})
    agent.provider = "openai"
    agent._fallback_chain.append({"provider": "openrouter", "model": "backup"})
    resolved = []

    def resolve(provider, *, model, **kwargs):
        resolved.append(provider)
        if provider == "openai":
            return None, None
        endpoint = MIMO_URL if provider == "custom" else BACKUP_URL
        return openai.OpenAI(api_key="placeholder", base_url=endpoint), model

    monkeypatch.setattr("agent.auxiliary_client.resolve_provider_client", resolve)
    token = review_fork_initializing.set(True)
    try:
        result = _routed_client_kwargs(agent, agent._fallback_chain, 5)
    finally:
        review_fork_initializing.reset(token)
    assert str(result["base_url"]).rstrip("/") == BACKUP_URL
    assert agent.provider == "openrouter"
    assert resolved == ["openai", "custom", "openrouter"]


@pytest.mark.parametrize("allowed, expected", [
    (None, True), (["custom", "xiaomi"], True), (["custom"], False), (["xiaomi"], False),
])
def test_mimo_endpoint_identity_respects_opt_in(monkeypatch, allowed, expected):
    from agent.auxiliary_health import aux_route_allowed

    _config(monkeypatch, allowed)
    assert aux_route_allowed("custom", endpoint=MIMO_URL) is expected


def test_review_rejects_excluded_primary_before_constructing_agent(monkeypatch):
    import run_agent
    from agent import background_review as review
    from tests.agent.test_background_review_cache_parity import _make_agent_stub

    _config(monkeypatch, ["openrouter", "custom"])
    parent = _make_agent_stub(run_agent.AIAgent)
    rt = {**parent._current_main_runtime(), "provider": "custom", "base_url": MIMO_URL, "routed": True}
    with patch.object(review, "_resolve_review_runtime", return_value=rt), patch.object(run_agent, "AIAgent") as ctor:
        with pytest.raises(RuntimeError, match="auxiliary.allowed_providers"):
            review.build_cache_parity_fork(parent, max_iterations=5)
        ctor.assert_not_called()
