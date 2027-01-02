"""``ProviderProfile.service_tier_overrides``: a provider plugin owns its route's service tiers.

A provider registered through the public registry (as a plugin does) answers the same gate every
tier surface reads, so /fast exposure, the Fast label and the turn routes follow it. A provider
without the hook keeps the first-party gates, and a hook that raises reads as "no tier".
"""

from __future__ import annotations

import pytest

import providers
from gateway.session_local import effort_fields
from hermes_cli.models import model_supports_fast_mode, resolve_fast_mode_overrides
from providers.base import ProviderProfile

_URL = "https://api.tierco.example/v1"


def _tiers(model, *, tier, base_url):
    if model == "tier-model" and base_url == _URL and tier in ("priority", "flex"):
        return {"service_tier": tier}
    return None


def _register(monkeypatch, profile):
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(profile)


@pytest.fixture
def tierco(monkeypatch):
    _register(monkeypatch, ProviderProfile(name="tierco", base_url=_URL, service_tier_overrides=_tiers))


def test_the_plugin_hook_answers_for_its_own_route(tierco):
    assert resolve_fast_mode_overrides("tier-model", provider="tierco", base_url=_URL) == {"service_tier": "priority"}
    assert resolve_fast_mode_overrides("tier-model", provider="tierco", base_url=_URL, tier="flex") == {
        "service_tier": "flex"}
    assert model_supports_fast_mode("tier-model", provider="tierco", base_url=_URL)

    # The hook, not a family name, decides: an OpenAI-named model on this route gets nothing it did not declare.
    assert resolve_fast_mode_overrides("gpt-5.5", provider="tierco", base_url=_URL) is None
    assert not model_supports_fast_mode("gpt-5.5", provider="tierco", base_url=_URL)
    assert resolve_fast_mode_overrides("tier-model", provider="tierco", base_url="https://proxy.example/v1") is None


def test_the_hook_reaches_the_fast_label_and_the_turn_route(tierco):
    from gateway.run import GatewayRunner

    assert effort_fields({}, "priority", "tier-model", "tierco", _URL)["fast"] is True
    runner = object.__new__(GatewayRunner)
    runner._service_tier = "priority"
    rk = {"api_key": "k", "base_url": _URL, "provider": "tierco", "api_mode": "chat_completions",
          "command": None, "args": [], "credential_pool": None, "max_tokens": None}
    assert runner._resolve_turn_agent_config("hi", "tier-model", rk)["request_overrides"] == {"service_tier": "priority"}


def test_a_provider_without_the_hook_keeps_the_first_party_gates(monkeypatch):
    _register(monkeypatch, ProviderProfile(name="plainco", base_url=_URL))

    assert resolve_fast_mode_overrides("gpt-5.5", provider="plainco", base_url=_URL) is None
    assert resolve_fast_mode_overrides("gpt-5.5", provider="openai-api", base_url="https://api.openai.com/v1") == {
        "service_tier": "priority"}


def test_a_failing_hook_reads_as_no_tier(monkeypatch):
    def broken(model, *, tier, base_url):
        raise RuntimeError("catalog offline")

    _register(monkeypatch, ProviderProfile(name="brokenco", base_url=_URL, service_tier_overrides=broken))

    assert resolve_fast_mode_overrides("tier-model", provider="brokenco", base_url=_URL) is None
    assert not model_supports_fast_mode("tier-model", provider="brokenco", base_url=_URL)


def test_bedrock_keeps_its_own_matrix():
    from agent.bedrock_service_tiers import BEDROCK_ULTRAFAST_ROUTES

    model, routes = next(iter(BEDROCK_ULTRAFAST_ROUTES.items()))
    assert resolve_fast_mode_overrides(model, provider="bedrock", base_url=min(routes), tier="ultrafast") == {
        "service_tier": "ultrafast"}
    assert resolve_fast_mode_overrides(model, provider="bedrock", base_url=min(routes)) is None

