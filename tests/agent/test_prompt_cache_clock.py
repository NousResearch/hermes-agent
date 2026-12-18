"""The prompt-cache clock: one shared answer to "until when is this session's cached prompt warm?".

Behaviour contracts per route: what was sent on the wire, what the response proved, how coverage
deadlines move on a read (Anthropic restarts the tier; OpenAI keeps max(existing, read + 30m) and
never restarts 12h), the guaranteed vs estimated ends, and how the window dies on a route switch
or compaction.
"""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent.prompt_cache_clock import (
    cache_certainly_cold, cache_certainly_warm, cache_window, context_witness, record_attempt_sent, record_cache_response,
    render_prompt_cache_line,
)
from agent.usage_pricing import normalize_usage


def _agent(provider, base_url, model, *, api_mode="chat_completions", cache_ttl="1h", session_id="s1"):
    return SimpleNamespace(
        provider=provider, base_url=base_url, model=model, api_mode=api_mode, session_id=session_id,
        _cache_ttl=cache_ttl, _use_prompt_caching=True, _session_db=None,
        context_compressor=SimpleNamespace(compression_count=0),
    )


def _marked_request(ttl):
    marker = {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}
    return {"messages": [{"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": marker}]},
                         {"role": "user", "content": "hi"}]}


def _openai_request(ttl):
    return {"input": [], "extra_body": {"prompt_cache_options": {"ttl": ttl}}}


def _turn(agent, request, raw_usage, *, sent_at, monkeypatch):
    import agent.prompt_cache_clock as clock

    monkeypatch.setattr(clock.time, "time", lambda: sent_at)
    record_attempt_sent(agent, request)
    usage = normalize_usage(raw_usage, provider=agent.provider, api_mode=agent.api_mode)
    return record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                 base_url=agent.base_url, api_mode=agent.api_mode)


def _ends(agent):
    window = cache_window(agent)
    return window.tier, window.confidence, window.guaranteed_until, window.estimated_until


def test_anthropic_split_proves_the_tier_and_a_read_restarts_it(monkeypatch):
    agent = _agent("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6", api_mode="anthropic_messages")
    write = {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": 4096,
             "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 4096}}
    _turn(agent, _marked_request("1h"), write, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent) == ("1h", "proven", 4_600.0, 4_600.0)  # Anthropic tiers are exact: both ends agree

    read = {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 4096}
    _turn(agent, _marked_request("1h"), read, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(agent) == ("1h", "proven", 5_600.0, 5_600.0)

    # The server granted 5m although 1h was asked for: the clock believes the response.
    downgraded = {**write, "cache_creation": {"ephemeral_5m_input_tokens": 4096, "ephemeral_1h_input_tokens": 0}}
    _turn(agent, _marked_request("1h"), downgraded, sent_at=3_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[0] == "5m" and _ends(agent)[2] == 3_300.0


def test_mixed_tiers_in_one_response_guarantee_only_the_shorter(monkeypatch):
    agent = _agent("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6", api_mode="anthropic_messages")
    mixed = {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": 6000,
             "cache_creation": {"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 4000}}
    _turn(agent, _marked_request("1h"), mixed, sent_at=1_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert window.coverage == {"5m": 1_300.0, "1h": 4_600.0}  # both recorded
    assert (window.tier, window.guaranteed_until, window.estimated_until) == ("5m", 1_300.0, 4_600.0)


def test_openai_12h_deadline_is_fixed_at_write_and_a_read_only_extends_the_30m_floor(monkeypatch):
    """OpenAI: a 30m read "preserves the later of the existing expiry and 30 minutes after the read.
    It does not restart a 12-hour clock"."""
    agent = _agent("openai-api", "https://api.openai.com/v1", "gpt-5.6-luna", api_mode="codex_responses")
    write = {"input_tokens": 4000, "output_tokens": 2, "input_tokens_details": {
        "cached_tokens": 0, "cache_write_tokens": 3640,
        "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 3640}}}
    _turn(agent, _openai_request("12h"), write, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[:3] == ("12h", "proven", 44_200.0)

    read = {"input_tokens": 4000, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 3640}}
    _turn(agent, _openai_request("12h"), read, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[:3] == ("12h", "proven", 44_200.0)
    _turn(agent, _openai_request("12h"), read, sent_at=44_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[2] == 45_800.0  # near the 12h deadline the read's 30 minutes are the later one


def test_openai_spec_routes_hold_30_minutes_renewed_by_a_read(monkeypatch):
    """Two specs only: every route without cache_control markers (OpenAI of any generation, DeepSeek, Qwen,
    GLM, Kimi, ...) is one automatic cache declared at 30 minutes, renewed by a read."""
    for provider, base_url, model, api_mode in (
            ("openai-api", "https://api.openai.com/v1", "gpt-5.6-luna", "codex_responses"),
            ("openai-api", "https://api.openai.com/v1", "gpt-4.1-mini", "chat_completions"),
            ("deepseek", "https://api.deepseek.com/v1", "deepseek-v4", "chat_completions"),
            ("nous", "https://inference-api.nousresearch.com/v1", "z-ai/glm-5.1", "chat_completions")):
        agent = _agent(provider, base_url, model, api_mode=api_mode)
        agent._use_prompt_caching = False
        usage = ({"input_tokens": 4000, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 3000}}
                 if api_mode == "codex_responses" else
                 {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}})
        request = {"input": []} if api_mode == "codex_responses" else {"messages": [{"role": "user", "content": "hi"}]}
        _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
        window = cache_window(agent)
        assert (window.tier, window.confidence, window.guaranteed_until, window.estimated_until) == (
            "30m", "declared", 2_800.0, 2_800.0), model
        assert cache_certainly_cold(window, now=2_800.0)
        _turn(agent, request, usage, sent_at=2_000.0, monkeypatch=monkeypatch)  # a read renews it
        assert cache_window(agent).guaranteed_until == 3_800.0


def test_configured_implicit_ttl_holds_a_route_at_its_real_cache_lifetime(tmp_path, monkeypatch):
    """DeepSeek's automatic prefix cache lives 72 hours: ``prompt_caching.implicit_ttl: {deepseek: 72h}``
    replaces the 30-minute floor for that route only — a read renews the 72 hours — while other
    OpenAI-spec routes keep the unconfigured 30-minute assumption."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 72h\n",
                                          encoding="utf-8")
    usage = {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}}
    request = {"messages": [{"role": "user", "content": "hi"}]}
    agent = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-chat")
    agent._use_prompt_caching = False
    _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert (window.tier, window.confidence, window.guaranteed_until, window.estimated_until) == (
        "72h", "declared", 1_000.0 + 259_200, 1_000.0 + 259_200)
    assert window.reason == "openai_spec_72h"
    assert not cache_certainly_cold(window, now=1_000.0 + 71 * 3600)
    _turn(agent, request, usage, sent_at=2_000.0, monkeypatch=monkeypatch)  # a read renews the 72h too
    assert cache_window(agent).guaranteed_until == 2_000.0 + 259_200

    other = _agent("openai-api", "https://api.openai.com/v1", "gpt-4.1-mini")
    other._use_prompt_caching = False
    _turn(other, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(other) == ("30m", "declared", 2_800.0, 2_800.0)  # control: unconfigured route unchanged


def test_a_carried_30m_entry_is_relabelled_to_the_configured_implicit_ttl(tmp_path, monkeypatch):
    """A session whose stored clock was written before the config existed (tier 30m) carries its
    entry at the configured tier on the next read, with the 72-hour deadline."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    usage = {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}}
    request = {"messages": [{"role": "user", "content": "hi"}]}
    agent = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-chat")
    agent._use_prompt_caching = False
    _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[0] == "30m"  # recorded before the config was set
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 72h\n",
                                          encoding="utf-8")
    _turn(agent, request, usage, sent_at=1_060.0, monkeypatch=monkeypatch)  # a read inside the old window
    window = cache_window(agent)
    assert window is not None
    assert (window.tier, window.guaranteed_until) == ("72h", 1_060.0 + 259_200)
    assert (window.confidence, window.reason) == ("declared", "openai_spec_72h")


def test_configured_implicit_ttl_accepts_any_parsed_duration(tmp_path, monkeypatch):
    """``implicit_ttl`` is a duration, not a fixed tier enum: ``24h`` reaches the clock as 86,400s,
    and ``1.5h``/``2d`` work the same way without adding names to ``TTL_SECONDS``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 24h\n",
                                          encoding="utf-8")
    usage = {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}}
    request = {"messages": [{"role": "user", "content": "hi"}]}
    agent = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-chat")
    agent._use_prompt_caching = False
    _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert (window.tier, window.confidence, window.guaranteed_until, window.estimated_until) == (
        "24h", "declared", 1_000.0 + 86_400, 1_000.0 + 86_400)
    assert window.reason == "openai_spec_24h"
    assert not cache_certainly_cold(window, now=1_000.0 + 23 * 3600)
    assert cache_certainly_cold(window, now=1_000.0 + 24 * 3600)
    _turn(agent, request, usage, sent_at=2_000.0, monkeypatch=monkeypatch)  # a read renews the 24h too
    assert cache_window(agent).guaranteed_until == 2_000.0 + 86_400

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 2d\n",
                                          encoding="utf-8")
    _turn(agent, request, usage, sent_at=3_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert (window.tier, window.guaranteed_until) == ("2d", 3_000.0 + 172_800)


def test_implicit_ttl_supports_per_model_maps_and_independent_sessions(tmp_path, monkeypatch):
    """One profile can serve several models at once: ``implicit_ttl`` records a provider default or a
    model -> duration map, and each session's clock follows the lifetime of its own model/route."""
    from agent.prompt_caching import route_implicit_ttl

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "prompt_caching:\n"
        "  implicit_ttl:\n"
        "    DeepSeek: 72h\n"
        "    openrouter:\n"
        "      \"anthropic/claude-sonnet-4.6\": 1h\n"
        "      \"deepseek/deepseek-chat\": 24h\n"
        "      \"  MiXeD/Case-Model \": 7h\n"
        "      \"bad/model\": nonsense\n"
        "      \"*\": 30m\n", encoding="utf-8")
    assert route_implicit_ttl("deepseek", "https://api.deepseek.com/v1", "deepseek-chat") == "72h"
    assert route_implicit_ttl("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.6") == "1h"
    assert route_implicit_ttl("openrouter", "https://openrouter.ai/api/v1", "deepseek/deepseek-chat") == "24h"
    assert route_implicit_ttl("openrouter", "https://openrouter.ai/api/v1", "mixed/case-model") == "7h"
    assert route_implicit_ttl("openrouter", "https://openrouter.ai/api/v1", "bad/model") == "30m"
    assert route_implicit_ttl("openrouter", "https://openrouter.ai/api/v1", "other/model") == "30m"
    assert route_implicit_ttl("deepseek", "https://deepseek.com/v1") == "72h"

    usage = {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}}
    request = {"messages": [{"role": "user", "content": "hi"}]}
    claude = _agent("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.6")
    deepseek = _agent("openrouter", "https://openrouter.ai/api/v1", "deepseek/deepseek-chat")
    for agent in (claude, deepseek):
        agent._use_prompt_caching = False
        _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    w_claude, w_deepseek = cache_window(claude), cache_window(deepseek)
    assert (w_claude.tier, w_claude.guaranteed_until) == ("1h", 1_000.0 + 3_600)
    assert (w_deepseek.tier, w_deepseek.guaranteed_until) == ("24h", 1_000.0 + 86_400)
    assert cache_certainly_cold(w_claude, now=5_000.0) and not cache_certainly_cold(w_deepseek, now=5_000.0)
    from agent.prompt_cache_lifecycle import cache_warming_delay_s, guaranteed_window
    assert guaranteed_window(deepseek) == (1_000.0 + 86_400, 86_400.0)
    assert cache_warming_delay_s(86_400) == 72_000  # warm edge stays 5/6 of this session's TTL

    claude.model = "deepseek/deepseek-chat"  # same provider, model switch: old 1h window must not carry over
    _turn(claude, request, usage, sent_at=2_000.0, monkeypatch=monkeypatch)
    w_switched = cache_window(claude)
    assert (w_switched.tier, w_switched.guaranteed_until) == ("24h", 2_000.0 + 86_400)


def test_an_openai_spec_implicit_1h_is_not_priced_as_an_anthropic_1h_write(tmp_path, monkeypatch):
    from agent.prompt_cache_clock import declared_write_tier, request_write_tier
    from agent.turn_usage import _with_declared_write_tier
    from agent.usage_pricing import CanonicalUsage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 1h\n", encoding="utf-8")
    agent = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-chat")
    agent._use_prompt_caching = False
    agent._prompt_cache_clock_restored = True
    usage = CanonicalUsage(cache_write_tokens=3_000)
    agent._prompt_cache_attempt = {"sent_at": 1_000.0, "marker_ttl": None}
    event = record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                  base_url=agent.base_url, api_mode=agent.api_mode)
    assert (event.route_class, event.tier) == ("openai_spec", "1h")
    assert declared_write_tier(event) is None
    assert request_write_tier({"messages": [{"role": "user", "content": "hi"}]}, usage,
                              provider="deepseek", base_url=agent.base_url, api_mode="chat_completions",
                              model=agent.model) is None
    assert _with_declared_write_tier(usage, event).cache_write_by_ttl == ()


def test_a_mixed_declared_tier_and_proven_12h_write_keeps_the_proven_tier(monkeypatch):
    """A response can carry an earlier declared automatic tier and prove a 12h write at once (aggregate
    confidence then reads declared). The next read must relabel only the automatic tier and keep the
    proven 12h coverage/deadline instead of collapsing it to the 30m floor."""
    agent = _agent("openai-api", "https://api.openai.com/v1", "gpt-5.6-luna", api_mode="codex_responses")
    read = {"input_tokens": 4000, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 3000}}
    _turn(agent, _openai_request("12h"), read, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[:3] == ("30m", "declared", 2_800.0)
    mixed = {"input_tokens": 4000, "output_tokens": 2, "input_tokens_details": {
        "cached_tokens": 3000, "cache_write_tokens": 3640,
        "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 3640}}}
    _turn(agent, _openai_request("12h"), mixed, sent_at=2_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert window is not None
    assert (window.coverage, window.confidence) == ({"30m": 3_800.0, "12h": 45_200.0}, "declared")
    _turn(agent, _openai_request("12h"), read, sent_at=2_300.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert window is not None
    assert window.coverage == {"30m": 4_100.0, "12h": 45_200.0}
    assert window.estimated_until == 45_200.0


def test_a_carried_configured_ttl_entry_is_relabelled_and_shortened_on_config_change(tmp_path, monkeypatch):
    """Changing ``implicit_ttl`` from 72h to 24h: a stored 72h coverage entry is relabelled to 24h on
    the next read and its deadline restarted at read + 24h (not kept at the old 72h deadline)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 72h\n",
                                          encoding="utf-8")
    usage = {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}}
    request = {"messages": [{"role": "user", "content": "hi"}]}
    agent = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-chat")
    agent._use_prompt_caching = False
    _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent) == ("72h", "declared", 1_000.0 + 259_200, 1_000.0 + 259_200)

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  implicit_ttl:\n    deepseek: 24h\n",
                                          encoding="utf-8")
    _turn(agent, request, usage, sent_at=2_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert (window.tier, window.confidence, window.guaranteed_until, window.estimated_until) == (
        "24h", "declared", 2_000.0 + 86_400, 2_000.0 + 86_400)
    assert window.reason == "openai_spec_24h"


def test_the_cache_moves_with_the_full_route_and_dies_at_compaction(monkeypatch):
    agent = _agent("custom", "http://10.0.0.5:8000/v1", "anthropic/claude-sonnet-4.6")
    usage = {"prompt_tokens": 5000, "completion_tokens": 3,
             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4800}}
    _turn(agent, _marked_request("5m"), usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent)[:2] == ("5m", "declared")

    agent.context_compressor.compression_count = 1
    assert (cache_window(agent).confidence, cache_window(agent).reason) == ("unknown", "compacted")
    agent.context_compressor.compression_count = 0
    for moved in ("http://10.0.0.5:8001/v1", "http://10.0.0.5:8000/other/v1", "https://10.0.0.5:8000/v1"):
        agent.base_url = moved  # same host, different server: a different cache
        assert cache_window(agent).reason == "route_changed", moved
    agent.base_url = "http://10.0.0.5:8000/v1/"  # a trailing slash is the same endpoint
    assert cache_window(agent).confidence == "declared"

    # A response with no cache activity leaves the previous window standing.
    _turn(agent, _marked_request("5m"), {"prompt_tokens": 10, "completion_tokens": 1}, sent_at=1_200.0,
          monkeypatch=monkeypatch)
    assert _ends(agent)[2] == 1_300.0


def test_nous_ceiling_is_data_on_the_wire_and_in_the_clock(tmp_path, monkeypatch):
    """Nous Portal keeps 1h for Claude, so 1h goes on the wire there (``custom`` at the Portal host
    too) and the clock declares it. A route ceiling is still a config entry: ``{nous: 5m}`` clamps
    the wire and the clock."""
    from agent.prompt_caching import effective_cache_ttl

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    portal = "https://inference-api.nousresearch.com/v1"
    for provider in ("nous", "custom"):
        assert effective_cache_ttl("1h", provider=provider, model="anthropic/claude-sonnet-4.6", base_url=portal) == "1h"
    usage = {"prompt_tokens": 5000, "completion_tokens": 3,
             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4800}}
    agent = _agent("nous", portal, "anthropic/claude-sonnet-4.6")
    _turn(agent, _marked_request("1h"), usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent) == ("1h", "declared", 4_600.0, 4_600.0)
    assert cache_window(agent).reason == "route_ceiling_1h"

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    nous: 5m\n", encoding="utf-8")
    for provider in ("nous", "custom"):
        assert effective_cache_ttl("1h", provider=provider, model="anthropic/claude-sonnet-4.6", base_url=portal) == "5m"
    agent = _agent("nous", portal, "anthropic/claude-sonnet-4.6")
    usage = {"prompt_tokens": 5000, "completion_tokens": 3,
             "prompt_tokens_details": {"cached_tokens": 4800, "cache_write_tokens": 0}}
    _turn(agent, _marked_request("5m"), usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(agent) == ("5m", "declared", 1_300.0, 1_300.0)
    assert cache_window(agent).reason == "route_ceiling_5m"


def test_a_configured_ceiling_applies_on_the_measured_provider_path_too(tmp_path, monkeypatch):
    """opencode-go returns early as a measured 1h route; a configured 5m ceiling must still win there."""
    from agent.prompt_caching import effective_cache_ttl

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert effective_cache_ttl("1h", provider="opencode-go", model="qwen3.6-plus") == "1h"
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    opencode-go: 5m\n",
                                          encoding="utf-8")
    assert effective_cache_ttl("1h", provider="opencode-go", model="qwen3.6-plus") == "5m"


def test_moa_records_the_resolved_aggregator_route_and_payload(monkeypatch):
    """The MoA agent shows the virtual preset; the clock must use the aggregator's resolved route
    (OpenRouter Claude: Anthropic spec, 1h declared) and the payload the MoA client really sent."""
    agent = _agent("moa", "moa://local", "closed")
    agent.client = SimpleNamespace(
        last_aggregator_route={"provider": "openrouter", "model": "anthropic/claude-opus-4.8",
                               "base_url": "https://openrouter.ai/api/v1", "api_mode": "chat_completions"},
        last_aggregator_attempt={"sent_at": 1_000.0, "marker_ttl": "1h", "openai_ttl": None, "retention": None})
    usage = normalize_usage({"prompt_tokens": 5000, "completion_tokens": 3,
                             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4800}},
                            provider="openrouter", api_mode="chat_completions")
    event = record_cache_response(agent, usage, model="closed", provider="moa", base_url="moa://local",
                                  api_mode="chat_completions")
    assert (event.route_class, event.tier, event.confidence) == ("anthropic_spec", "1h", "declared")
    assert _ends(agent)[2] == 4_600.0


@pytest.mark.parametrize(("now", "expected"), [
    (1_048.0, "Prompt cache: warm until 01:16 (59m 12s left; 1h, proven)."),
    (5_500.0, "Prompt cache: expired 15m ago (1h, proven); the next message re-processes the full prompt."),
])
def test_context_line_shows_the_wall_clock_expiry_then_how_long_ago(now, expected, monkeypatch):
    import agent.prompt_cache_clock as clock
    from agent.context_breakdown import render_context_breakdown_lines

    monkeypatch.setattr(clock.time, "localtime", lambda ts: clock.time.gmtime(ts))
    window = {"guaranteed_until": 4_600.0, "estimated_until": 4_600.0, "tier": "1h", "confidence": "proven",
              "reason": "anthropic_usage_split", "refreshed_at": 1_000.0, "coverage": {"1h": 4_600.0}}
    payload = {"categories": [], "context_max": 200_000, "context_used": 1_000, "context_percent": 1,
               "context_source": "provider_usage", "estimated_total": 0, "prompt_cache": window}
    monkeypatch.setattr(clock.time, "time", lambda: now)
    assert expected in render_context_breakdown_lines(payload, grid=False)
    assert not any("Prompt cache" in line for line in render_context_breakdown_lines({**payload, "prompt_cache": None},
                                                                                     grid=False))


def test_a_1h_write_over_an_older_5m_prefix_is_priced_at_the_1h_rate(monkeypatch):
    """The clock's tier is the earliest deadline over the whole prefix (5m here); the new writes of a
    1h OpenRouter Claude request still went to 1h and bill at 2x input, not 1.25x."""
    from agent.turn_usage import _with_declared_write_tier
    from agent.usage_pricing import CanonicalUsage, estimate_usage_cost

    agent = _agent("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.6")
    agent._prompt_cache_clock_restored = True
    for at, ttl, usage in ((1_000.0, "5m", CanonicalUsage(cache_write_tokens=100_000)),
                           (1_060.0, "1h", CanonicalUsage(cache_read_tokens=100_000, cache_write_tokens=1_000_000))):
        agent._prompt_cache_attempt = {"sent_at": at, "marker_ttl": ttl}
        event = record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                      base_url=agent.base_url, api_mode=agent.api_mode)
    assert event.tier == "5m"  # the shorter, older prefix still bounds the window
    priced = _with_declared_write_tier(usage, event)
    assert priced.cache_write_by_ttl == (("1h", 1_000_000),)
    # Priced on the native Anthropic table ($3/M input) to keep the test offline: 2x vs 1.25x input.
    as_1h = estimate_usage_cost("claude-sonnet-4-6", priced, provider="anthropic").amount_usd
    as_5m = estimate_usage_cost("claude-sonnet-4-6", usage, provider="anthropic").amount_usd
    assert as_1h - as_5m == Decimal("2.25")


@pytest.mark.parametrize("durable", [False, True], ids=["process-rewrite", "durable-generation"])
def test_delayed_cache_reply_keeps_its_arm_time_context_witness(monkeypatch, durable):
    agent = _agent("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6",
                   api_mode="anthropic_messages")
    generation = [0]
    if durable:
        agent._session_db = SimpleNamespace(prompt_cache_generation=lambda sid: generation[0])
    agent._prompt_cache_clock_restored = True
    witness = context_witness(agent)
    usage = SimpleNamespace(cache_read_tokens=4096, cache_write_tokens=0)
    request = {"sent_at": 1000.0, "marker_ttl": "1h"}

    def reply():
        return record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                     base_url=agent.base_url, api_mode=agent.api_mode,
                                     attempt=request, witness=witness)

    reply()
    assert cache_window(agent).confidence == "declared"  # unchanged context still renews normally
    if durable:
        generation[0] += 1
    else:
        agent.context_compressor.compression_count += 1
    reply()  # a rewrite can commit after the caller's last witness comparison
    assert cache_window(agent).reason == "compacted"
    assert cache_window(agent).confidence == "unknown"


def test_the_live_cold_indicator_ends_with_the_window_and_reads_cold_once_the_prefix_must_be_rewritten(monkeypatch):
    """The status bars' two states come from one end: live before the window's estimated end, cold after
    it, cold at once when the next request rewrites the prefix, and nothing while no cache is known."""
    from agent.prompt_cache_clock import prompt_cache_warm_until, render_prompt_cache_state

    agent = _agent("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6", api_mode="anthropic_messages")
    assert prompt_cache_warm_until(agent) is None  # never cached: no indicator, not a guess
    write = {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": 4096,
             "cache_creation": {"ephemeral_5m_input_tokens": 4096, "ephemeral_1h_input_tokens": 0}}
    _turn(agent, _marked_request("5m"), write, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert prompt_cache_warm_until(agent) == 1_300.0
    assert "live" in render_prompt_cache_state(1_300.0, now=1_100.0)
    assert "cold" in render_prompt_cache_state(1_300.0, now=1_300.0)

    agent.context_compressor.compression_count = 1  # compacted: the next request writes a new prefix
    assert prompt_cache_warm_until(agent) == 0.0
    agent.context_compressor.compression_count = 0
    agent.base_url = "https://proxy.example/v1"  # another endpoint has never seen this prefix
    assert prompt_cache_warm_until(agent) == 0.0
