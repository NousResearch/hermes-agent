"""The clock's expiry estimate follows what the request asked for and where it went.

A request that asks ``prompt_cache_retention: 24h`` keeps 30 minutes as its warming guarantee but is
not treated as gone at 31 minutes; a local or private-network endpoint has no time-based expiry at all.
Both must stay out of the clock-driven cold prune, while a route switch still offloads.
"""

from types import SimpleNamespace

import pytest

from agent.prompt_cache_clock import (cache_certainly_warm, cache_window, event_to_json, record_attempt_sent,
                                      record_cache_response, render_prompt_cache_line, stored_cache_window)
from agent.transports.codex import _default_prompt_cache_retention_for_request
from agent.prompt_cache_clock import prompt_cache_is_cold
from agent.usage_pricing import normalize_usage

T0 = 1_000.0
_USAGE = {"prompt_tokens": 5000, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4096}}


def _agent(base_url, model):
    return SimpleNamespace(
        provider="custom", base_url=base_url, model=model, api_mode="chat_completions", session_id="s1",
        _cache_ttl=None, _use_prompt_caching=False, _session_db=None,
        context_compressor=SimpleNamespace(compression_count=0),
    )


def _turn(agent, monkeypatch, *, retention=None, sent_at=T0):
    import agent.prompt_cache_clock as clock

    monkeypatch.setattr(clock.time, "time", lambda: sent_at)
    record_attempt_sent(agent, {"messages": [], **({"prompt_cache_retention": retention} if retention else {})})
    usage = normalize_usage(_USAGE, provider=agent.provider, api_mode=agent.api_mode)
    record_cache_response(agent, usage, model=agent.model, provider=agent.provider, base_url=agent.base_url,
                          api_mode=agent.api_mode)


def test_response_only_retention_is_preserved_for_display_without_setting_an_expiry(monkeypatch):
    agent = _agent("http://127.0.0.1:8317/v1", "gpt-6.3-astra")
    import agent.prompt_cache_clock as clock

    monkeypatch.setattr(clock.time, "time", lambda: T0)
    record_attempt_sent(agent, {"messages": []})
    usage = normalize_usage(_USAGE, provider=agent.provider, api_mode=agent.api_mode)
    event = record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                  base_url=agent.base_url, api_mode=agent.api_mode,
                                  reported_retention="24h")

    window = cache_window(agent)
    assert event.reported_retention == window.reported_retention == "24h"
    assert window.last_read_tokens == 4096
    assert window.guaranteed_until == T0 + 1800
    assert window.estimated_until is None
    assert clock.prompt_cache_warm_until(agent) is None
    assert not prompt_cache_is_cold(agent, now=T0 + 25 * 3600)
    line = render_prompt_cache_line(clock.cache_window_payload(agent), now=T0 + 10)
    assert "24h" in line and "expiry unknown" in line and "4096" in line
    assert "warm until" not in line


def test_latest_reported_zero_and_missing_read_are_distinct_from_expiry_evidence(monkeypatch):
    from agent.prompt_cache_clock import record_cache_response
    from agent.usage_pricing import CanonicalUsage

    agent = _agent("http://127.0.0.1:8317/v1", "gpt-6.3-astra")
    import agent.prompt_cache_clock as clock

    monkeypatch.setattr(clock.time, "time", lambda: T0)
    record_attempt_sent(agent, {"messages": []})
    hit = normalize_usage(_USAGE, provider=agent.provider, api_mode=agent.api_mode)
    record_cache_response(agent, hit, model=agent.model, provider=agent.provider, base_url=agent.base_url,
                          api_mode=agent.api_mode, reported_retention="24h")
    original_guaranteed_until = cache_window(agent).guaranteed_until

    record_cache_response(agent, CanonicalUsage(input_tokens=904, cache_reported=True), model=agent.model,
                          provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode,
                          reported_retention="24h")
    window = cache_window(agent)
    assert window.last_read_tokens == 0  # explicit zero: the latest response did not reuse the prompt
    assert window.reported_retention == "24h"
    assert window.guaranteed_until == original_guaranteed_until  # a miss did not replace expiry evidence

    record_cache_response(agent, CanonicalUsage(input_tokens=904), model=agent.model, provider=agent.provider,
                          base_url=agent.base_url, api_mode=agent.api_mode, reported_retention="24h")
    assert cache_window(agent).last_read_tokens is None  # omitted read count is not a reported zero or stale hit
    assert cache_window(agent).guaranteed_until == original_guaranteed_until


def test_response_retention_is_route_specific_and_survives_a_resume(monkeypatch):
    agent = _agent("http://127.0.0.1:8317/v1", "gpt-6.3-astra")
    import agent.prompt_cache_clock as clock

    monkeypatch.setattr(clock.time, "time", lambda: T0)
    record_attempt_sent(agent, {"messages": []})
    usage = normalize_usage(_USAGE, provider=agent.provider, api_mode=agent.api_mode)
    event = record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                  base_url=agent.base_url, api_mode=agent.api_mode,
                                  reported_retention="24h")
    saved = stored_cache_window(event_to_json(event), session_id="s1", generation=None,
                                saved_route=("custom", agent.base_url, agent.model))
    assert saved["reported_retention"] == "24h"
    assert saved["last_read_tokens"] == 4096
    assert saved["estimated_until"] is None

    agent.model = "gemini-helium-high"
    record_attempt_sent(agent, {"messages": []})
    record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                          base_url=agent.base_url, api_mode=agent.api_mode,
                          reported_retention=None)
    assert cache_window(agent).reported_retention is None
    assert cache_window(agent).last_read_tokens == 4096


def test_turn_usage_folds_response_retention_into_the_clock(monkeypatch):
    from agent.prompt_cache_lifecycle import warmer
    from agent.prompt_cache_lifecycle import miss
    from agent.turn_usage import _record_cache_event_for_response
    from agent.usage_pricing import CanonicalUsage

    agent = _agent("http://127.0.0.1:8317/v1", "gpt-6.3-astra")
    monkeypatch.setattr(warmer, "fold_reply", lambda _agent, fold: fold())
    monkeypatch.setattr(miss, "observe_response", lambda *_args, **_kwargs: None)
    response = SimpleNamespace(id="resp_1", prompt_cache_retention="24h")
    event = _record_cache_event_for_response(
        agent, response, CanonicalUsage(input_tokens=904, cache_read_tokens=4096, cache_reported=True), None,
        agent.model, agent.provider, agent.base_url, agent.api_mode,
    )

    assert event.reported_retention == "24h"
    assert cache_window(agent).last_read_tokens == 4096


def _retention(base_url, model):
    return _default_prompt_cache_retention_for_request(model, base_url)


@pytest.mark.parametrize(("base_url", "model", "after_s", "cold"), [
    # Asked for 24h: guarantee (warming) stays 30m, but the entry is not gone at 35 min, even after a read.
    ("https://api.meta.ai/v1", "llama-5", 35 * 60, False),
    ("https://bedrock-mantle.us-east-1.api.aws/v1", "openai.gpt-5.5", 35 * 60, False),
    # Local / private endpoints evict on memory pressure, never on a clock.
    ("http://127.0.0.1:8080/v1", "qwen3", 2 * 3600, False),
    ("http://localhost:11434/v1", "qwen3", 2 * 3600, False),
    ("http://192.168.1.20:8000/v1", "qwen3", 2 * 3600, False),
    ("http://10.0.0.5:8000/v1", "qwen3", 2 * 3600, False),
    ("http://[::1]:8000/v1", "qwen3", 2 * 3600, False),
    ("http://gpu-box.local:8000/v1", "qwen3", 2 * 3600, False),
    # Controls: a public OpenAI-spec route without retention is cold at 31 min; chatgpt.com Codex gets no
    # retention from Hermes, so its 30m stands.
    ("https://api.deepseek.com/v1", "deepseek-chat", 31 * 60, True),
    ("https://chatgpt.com/backend-api/codex", "gpt-5.5", 31 * 60, True),
])
def test_expiry_estimate_follows_requested_retention_and_host(base_url, model, after_s, cold, monkeypatch):
    agent = _agent(base_url, model)
    retention = _retention(base_url, model)
    _turn(agent, monkeypatch, retention=retention)
    _turn(agent, monkeypatch, retention=retention, sent_at=T0 + 60)  # a read renews; the estimate survives it
    window = cache_window(agent)
    assert window.guaranteed_until == T0 + 60 + 1800  # the warming deadline is 30m on every route
    assert cache_certainly_warm(window, now=T0 + 60 + 1799)
    assert prompt_cache_is_cold(agent, now=T0 + 60 + after_s) is cold


def test_route_switch_still_offloads_from_a_local_endpoint(monkeypatch):
    agent = _agent("http://127.0.0.1:8080/v1", "qwen3")
    _turn(agent, monkeypatch)
    assert not prompt_cache_is_cold(agent, now=T0 + 10 * 3600)
    agent.model = "llama-4"  # /model or a fallback: the new route never saw this prefix
    assert cache_window(agent).reason == "route_changed"
    assert prompt_cache_is_cold(agent, now=T0 + 60)
