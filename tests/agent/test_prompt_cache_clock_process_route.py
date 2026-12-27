"""A process route's prompt-cache clock follows the cache spec its provider declares.

Regression for #163323: Claude Code behind the DirectSDK provider places its own ``cache_control``
markers (1h for a main turn), so Hermes' Chat Completions payload carries none, and the route's base URL
is ``process://<name>``, which reads as a local host. The clock took it for an OpenAI-spec cache on a
local server, with no expiry estimate at all. Fixing the locality alone was worse: the OpenAI 30-minute
renewal then offloaded history while the 1h entry was still warm. A declared ``prompt_cache_spec``
gives the route that spec's rules and a finite end together. A route that declares nothing keeps no
end to prune on.
"""

from types import SimpleNamespace

import pytest

import providers as _providers
from agent.prompt_cache_clock import (
    cache_window, prompt_cache_is_cold, prompt_cache_warm_until, record_attempt_sent, record_cache_response,
    requested_cache_tier,
)
from agent.usage_pricing import normalize_usage
from providers import register_provider
from providers.base import ProviderProfile

T0 = 1_000.0
# The DirectSDK client's usage: Chat Completions counts plus the Anthropic split of the writes.
_WRITE_1H = {"prompt_tokens": 4200, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0},
             "cache_creation_input_tokens": 4096,
             "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 4096}}
_READ = {"prompt_tokens": 4200, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 4096}}


@pytest.fixture
def registry(monkeypatch):
    """Snapshot both registries so a test-time registration never leaks."""
    _providers._discover_providers()
    monkeypatch.setattr(_providers, "_REGISTRY", dict(_providers._REGISTRY))
    monkeypatch.setattr(_providers, "_ALIASES", dict(_providers._ALIASES))
    monkeypatch.setattr(_providers, "_PROVIDER_LIST_CACHE", None)


def _process_agent(name, spec):
    profile = ProviderProfile(name=name, auth_type="external_process", base_url=f"process://{name}")
    profile.prompt_cache_spec = spec  # after construction, as a plugin that also loads on older cores declares it
    register_provider(profile)
    return SimpleNamespace(
        provider=name, base_url=f"process://{name}", model="claude-opus-5-5", api_mode="chat_completions",
        session_id="s1", _cache_ttl=None, _use_prompt_caching=False, _session_db=None,
        context_compressor=SimpleNamespace(compression_count=0),
    )


def _turn(agent, raw_usage, *, sent_at, monkeypatch, **payload):
    import agent.prompt_cache_clock as clock

    monkeypatch.setattr(clock.time, "time", lambda: sent_at)
    record_attempt_sent(agent, {"messages": [{"role": "user", "content": "hi"}], **payload})  # no cache_control marker
    usage = normalize_usage(raw_usage, provider=agent.provider, api_mode=agent.api_mode)
    return record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                 base_url=agent.base_url, api_mode=agent.api_mode)


def test_a_declared_anthropic_process_route_restarts_its_tier_and_ends_on_the_clock(registry, monkeypatch):
    """A 1h write the reply's split proves, then a read 50 minutes later: the read restarts the hour, so
    the entry is not cold 31 minutes after it (where the OpenAI renewal offloaded) and is certainly cold
    once that hour is over. The live/cold indicator has that end to show."""
    agent = _process_agent("process-claude", "anthropic_spec")
    _turn(agent, _WRITE_1H, sent_at=T0, monkeypatch=monkeypatch)
    event = _turn(agent, _READ, sent_at=T0 + 3000, monkeypatch=monkeypatch)
    assert (event.route_class, event.tier, event.confidence) == ("anthropic_spec", "1h", "proven")
    assert (event.guaranteed_until, event.estimated_until) == (T0 + 6600, T0 + 6600)
    assert not prompt_cache_is_cold(agent, now=T0 + 3000 + 31 * 60)
    assert prompt_cache_is_cold(agent, now=T0 + 6600)
    assert prompt_cache_warm_until(agent) == T0 + 6600


def test_a_process_route_is_never_cold_on_rules_it_did_not_declare(registry, monkeypatch):
    """Undeclared, the OpenAI renewal is a guess on this route, so it keeps no end to prune on. Declared
    Anthropic, a reply that names no tier (a read with nothing carried) leaves the window unknown: the
    runtime picked 5m or 1h, and reading 5m would offload a warm 1h entry."""
    undeclared = _process_agent("process-undeclared", None)
    _turn(undeclared, _WRITE_1H, sent_at=T0, monkeypatch=monkeypatch)
    _turn(undeclared, _READ, sent_at=T0 + 3000, monkeypatch=monkeypatch)
    assert cache_window(undeclared).estimated_until is None
    assert not prompt_cache_is_cold(undeclared, now=T0 + 10 * 3600)

    declared = _process_agent("process-claude", "anthropic_spec")
    _turn(declared, _READ, sent_at=T0, monkeypatch=monkeypatch)
    assert cache_window(declared).confidence == "unknown"
    assert not prompt_cache_is_cold(declared, now=T0 + 10 * 60)

    # OpenAI cache options on that marker-less request prove no Anthropic tier and stretch no expiry.
    openai_options = {"prompt_cache_options": {"ttl": "30m"}, "prompt_cache_retention": "24h"}
    assert requested_cache_tier({"messages": [], **openai_options}, provider="process-claude",
                                base_url="process://process-claude", api_mode="chat_completions", model="m") is None
    unsplit = {k: v for k, v in _WRITE_1H.items() if k != "cache_creation"}
    assert _turn(declared, unsplit, sent_at=T0, monkeypatch=monkeypatch, **openai_options).confidence == "unknown"
    event = _turn(declared, _WRITE_1H, sent_at=T0, monkeypatch=monkeypatch, **openai_options)
    assert (event.tier, event.confidence, event.estimated_until) == ("1h", "proven", T0 + 3600)
