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
    """Unmarked non-Google-implicit routes (OpenAI of any generation, DeepSeek, Qwen,
    GLM, Kimi, ...) are one automatic cache declared at 30 minutes, renewed by a read."""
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
    from agent.compaction.ui.display import render_context_breakdown_lines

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


@pytest.mark.parametrize(("provider", "base_url", "model"), [
    ("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-carbon"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-4-neon"),
    ("google-ai-ultra", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon"),
    ("vertex", "https://aiplatform.googleapis.com/v1beta1/publishers/google", "gemini-4-hydrogen"),
    ("custom", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-4-carbon"),
])
def test_native_google_gemini_implicit_cache_is_assumed_with_no_30m_cold_prune_or_warming(
    provider, base_url, model, monkeypatch
):
    """Regression for #164198: native Google Gemini implicit caching is opportunistic with no
    guaranteed TTL (Gemini 4 keeps evicted prefixes on SSD up to 12h / RAM up to 24h best-effort).
    Hits must record confidence=assumed with guaranteed_until=None so keep-alives never fire,
    prompt_cache_is_cold stays False past 30 minutes, and status bars show no fake 30m countdown,
    while a real route switch or compaction still invalidates the window."""
    from agent.prompt_cache_clock import prompt_cache_is_cold, prompt_cache_warm_until
    from agent.prompt_cache_lifecycle.in_flight import in_flight_window
    from agent.prompt_cache_lifecycle.warmer import guaranteed_window

    agent = _agent(provider, base_url, model, api_mode="chat_completions", cache_ttl=None)
    agent._use_prompt_caching = False
    request = {"messages": [{"role": "user", "content": "hi"}]}
    usage = {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 195_000}}

    _turn(agent, request, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    window = cache_window(agent)
    assert window is not None
    assert (window.tier, window.confidence, window.guaranteed_until, window.estimated_until) == (
        None, "assumed", None, None
    )
    assert not cache_certainly_warm(window, now=1_100.0)
    assert not cache_certainly_cold(window, now=1_000.0 + 31 * 60)
    assert not prompt_cache_is_cold(agent, now=1_000.0 + 31 * 60)
    assert not prompt_cache_is_cold(agent, now=1_000.0 + 10 * 3600)
    assert prompt_cache_warm_until(agent) is None
    assert guaranteed_window(agent) is None
    assert in_flight_window(agent, request) is None
    line = render_prompt_cache_line(
        {"guaranteed_until": window.guaranteed_until, "estimated_until": window.estimated_until,
         "tier": window.tier, "confidence": window.confidence, "reason": window.reason},
        now=1_100.0,
    )
    assert line is not None and "unknown" in line.lower()

    # Real invalidations (compaction, route switch) still flip the indicator and cold-prune gate.
    agent.context_compressor.compression_count = 1
    assert prompt_cache_warm_until(agent) == 0.0
    agent.context_compressor.compression_count = 0
    agent.model = "gemini-4-hydrogen" if model != "gemini-4-hydrogen" else "gemini-4-neon"
    switched = cache_window(agent)
    assert switched is not None and switched.reason == "route_changed"
    assert prompt_cache_is_cold(agent, now=1_100.0) is True
    assert prompt_cache_warm_until(agent) == 0.0


def test_vertex_marked_claude_and_unmarked_partner_models_keep_their_own_specs(monkeypatch):
    """Only unmarked Gemini routes use google_implicit; marked Claude on Vertex stays anthropic_spec
    and unmarked non-Gemini partner models on Vertex stay openai_spec."""
    vertex_url = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi"
    claude = _agent("vertex", vertex_url, "claude-sonnet-4-6", api_mode="anthropic_messages")
    _turn(claude, _marked_request("1h"),
          {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": 4096},
          sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(claude) == ("1h", "declared", 4_600.0, 4_600.0)

    partner = _agent("vertex", vertex_url, "meta/llama-4-maverick", api_mode="chat_completions", cache_ttl=None)
    partner._use_prompt_caching = False
    _turn(partner, {"messages": [{"role": "user", "content": "hi"}]},
          {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}},
          sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(partner) == ("30m", "declared", 2_800.0, 2_800.0)


def test_openai_spec_and_google_implicit_honour_route_ttl_ceilings(tmp_path, monkeypatch):
    """Regression for #164198: route_ttl_ceilings clamps openai_spec rules and read refreshes
    (never letting a 5m-capped route jump back to 30m on a read), supports 12h ceilings, and gives
    google_implicit an assumed estimate without adding a guarantee or authorizing cold prunes."""
    from agent.prompt_cache_clock import prompt_cache_is_cold

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "prompt_caching:\n  route_ttl_ceilings:\n    deepseek: 5m\n    openai-api: 1h\n    gemini: 12h\n",
        encoding="utf-8",
    )

    ds = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-v4", api_mode="chat_completions", cache_ttl=None)
    ds._use_prompt_caching = False
    ds_req = {"messages": [{"role": "user", "content": "hi"}]}
    ds_usage = {"prompt_tokens": 4000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3000}}
    _turn(ds, ds_req, ds_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(ds) == ("5m", "declared", 1_300.0, 1_300.0)
    ds_window = cache_window(ds)
    assert ds_window is not None and ds_window.reason == "route_ceiling_5m"
    # A subsequent read must stay bounded by the 5m ceiling, not extend to +30m.
    _turn(ds, ds_req, ds_usage, sent_at=1_100.0, monkeypatch=monkeypatch)
    assert _ends(ds) == ("5m", "declared", 1_400.0, 1_400.0)

    oai = _agent("openai-api", "https://api.openai.com/v1", "gpt-5.6-luna", api_mode="codex_responses")
    oai_write = {"input_tokens": 4000, "output_tokens": 2, "input_tokens_details": {
        "cached_tokens": 0, "cache_write_tokens": 3640,
        "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 3640}}}
    _turn(oai, _openai_request("12h"), oai_write, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(oai) == ("1h", "declared", 4_600.0, 4_600.0)
    oai_window = cache_window(oai)
    assert oai_window is not None and oai_window.reason == "route_ceiling_1h"

    gem = _agent("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-carbon", cache_ttl=None)
    gem._use_prompt_caching = False
    _turn(gem, {"messages": [{"role": "user", "content": "hi"}]},
          {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 195_000}},
          sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(gem) == ("12h", "assumed", None, 44_200.0)
    assert not prompt_cache_is_cold(gem, now=50_000.0)


def test_regional_vertex_gemini_custom_route_and_spoofed_hosts(tmp_path, monkeypatch):
    """Regional Vertex AI hosts (``<region>-aiplatform.googleapis.com``) with ``provider="custom"``
    classify Gemini models as ``google_implicit`` (agreeing with ``route_ttl_ceiling``'s inferred
    ``vertex`` provider), while spoofed hosts and non-Gemini Vertex partner models stay ``openai_spec``."""
    from agent.prompt_cache_clock import prompt_cache_is_cold

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    regional_url = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi"
    req = {"messages": [{"role": "user", "content": "hi"}]}
    usage = {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 195_000}}

    gem = _agent("custom", regional_url, "publishers/google/models/gemini-4-neon", cache_ttl=None)
    gem._use_prompt_caching = False
    ev = _turn(gem, req, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert ev.route_class == "google_implicit"
    assert _ends(gem) == (None, "assumed", None, None)
    assert not prompt_cache_is_cold(gem, now=1_000.0 + 31 * 60)

    # With a ``vertex`` ceiling configured, regional custom URL and route_ttl_ceiling stay aligned.
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    vertex: 12h\n",
                                          encoding="utf-8")
    gem_capped = _agent("custom", regional_url, "publishers/google/models/gemini-4-neon", cache_ttl=None)
    gem_capped._use_prompt_caching = False
    ev_capped = _turn(gem_capped, req, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert ev_capped.route_class == "google_implicit"
    assert _ends(gem_capped) == ("12h", "assumed", None, 44_200.0)
    assert not prompt_cache_is_cold(gem_capped, now=50_000.0)

    # Spoofed hosts and non-Gemini partner models on regional Vertex stay openai_spec.
    for url, model in (
        ("https://us-central1-aiplatform.googleapis.com.evil/v1", "publishers/google/models/gemini-4-neon"),
        ("https://evil.example/us-central1-aiplatform.googleapis.com/v1", "publishers/google/models/gemini-4-neon"),
        (regional_url, "meta/llama-4-maverick"),
    ):
        other = _agent("custom", url, model, cache_ttl=None)
        other._use_prompt_caching = False
        other_ev = _turn(other, req, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
        assert other_ev.route_class == "openai_spec", (url, model)
        assert _ends(other) == ("30m", "declared", 2_800.0, 2_800.0), (url, model)


def test_google_implicit_multi_turn_reads_with_and_without_ceiling(tmp_path, monkeypatch):
    """Multi-turn reads on ``google_implicit`` stay assumed with no guarantee: without a ceiling both
    ends stay None across turns; with a 12h ceiling the assumed estimate refreshes on reads while
    guaranteed_until stays None and cold pruning never activates."""
    from agent.prompt_cache_clock import prompt_cache_is_cold

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    req = {"messages": [{"role": "user", "content": "hi"}]}
    read_usage = {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 195_000}}

    uncapped = _agent("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon", cache_ttl=None)
    uncapped._use_prompt_caching = False
    _turn(uncapped, req, read_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(uncapped) == (None, "assumed", None, None)
    _turn(uncapped, req, read_usage, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(uncapped) == (None, "assumed", None, None)
    assert cache_window(uncapped).refreshed_at == 2_000.0
    assert not prompt_cache_is_cold(uncapped, now=2_000.0 + 31 * 60)

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    gemini: 12h\n",
                                          encoding="utf-8")
    capped = _agent("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon", cache_ttl=None)
    capped._use_prompt_caching = False
    _turn(capped, req, read_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(capped) == ("12h", "assumed", None, 44_200.0)
    _turn(capped, req, read_usage, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(capped) == ("12h", "assumed", None, 45_200.0)
    assert cache_window(capped).refreshed_at == 2_000.0
    assert not prompt_cache_is_cold(capped, now=50_000.0)


def test_restore_cache_clock_transcript_fallback_on_native_gemini(tmp_path, monkeypatch):
    """Transcript fallback (pre-clock session) on native Gemini restores ``google_implicit`` as
    ``assumed`` with ``guaranteed_until=None`` and no 30m cold prune."""
    from agent.prompt_cache_clock import prompt_cache_is_cold, restore_cache_clock

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SimpleNamespace(
        get_prompt_cache_clock=lambda sid: {"clock": None, "last_assistant_at": 2_000.0, "generation": 0},
        prompt_cache_generation=lambda sid: 0,
    )
    agent = _agent("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon", cache_ttl=None)
    agent._use_prompt_caching = False
    agent._session_db = store

    restored = restore_cache_clock(agent)
    assert restored is not None
    assert restored.route_class == "google_implicit"
    assert restored.reason == "restored_from_transcript:google_implicit"
    assert _ends(agent) == (None, "assumed", None, None)
    assert not prompt_cache_is_cold(agent, now=2_000.0 + 31 * 60)

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    gemini: 12h\n",
                                          encoding="utf-8")
    capped_agent = _agent("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon", cache_ttl=None)
    capped_agent._use_prompt_caching = False
    capped_agent._session_db = store
    restored_capped = restore_cache_clock(capped_agent)
    assert restored_capped is not None
    assert restored_capped.route_class == "google_implicit"
    assert _ends(capped_agent) == ("12h", "assumed", None, 45_200.0)
    assert not prompt_cache_is_cold(capped_agent, now=50_000.0)


def test_google_implicit_24h_ceiling_route_learning_and_lifecycle_edges(tmp_path, monkeypatch):
    """End-to-end downstream consequences for ``google_implicit`` (with 24h ceiling as well as
    without): opportunistic misses never pollute ``prompt_cache_routes`` with ``short-lived`` or
    ``no-cache``, ``cache_window_payload`` emits no bogus learned badge, and ``edge_decision`` /
    ``claim_edge`` never trigger cache-edge compaction or clock-based offload."""
    import agent.prompt_cache_routes as routes
    from agent.prompt_cache_clock import cache_window_payload, prompt_cache_is_cold
    from agent.prompt_cache_lifecycle.warmer import get_prompt_cache_warmer

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    gemini: 24h\n",
                                          encoding="utf-8")
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    model = "gemini-4-neon"
    req = {"messages": [{"role": "user", "content": "hi"}]}
    hit = {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 195_000}}
    miss = {"prompt_tokens": 200_000, "completion_tokens": 500, "prompt_tokens_details": {"cached_tokens": 0}}

    # Two distinct sessions each get a hit then an opportunistic silent miss 2h later (< 24h ceiling).
    for sid in ("s1", "s2"):
        agent = _agent("gemini", base_url, model, cache_ttl=None, session_id=sid)
        agent._use_prompt_caching = False
        agent.compression_enabled = True
        agent.platform = "cli"
        agent.context_compressor.last_prompt_tokens = 200_000
        agent.context_compressor.threshold_tokens = 250_000
        _turn(agent, req, hit, sent_at=1_000.0, monkeypatch=monkeypatch)
        assert _ends(agent) == ("24h", "assumed", None, 87_400.0)
        _turn(agent, req, miss, sent_at=8_200.0, monkeypatch=monkeypatch)

    assert routes.rule_for("gemini", base_url, model, False, tier_s=86_400, now=9_000.0) is None
    payload = cache_window_payload(agent)
    assert payload is not None and payload["learned"] is None
    assert payload["tier"] == "24h" and payload["confidence"] == "assumed"
    assert payload["guaranteed_until"] is None and payload["estimated_until"] == 87_400.0
    assert not prompt_cache_is_cold(agent, now=100_000.0)
    warmer = get_prompt_cache_warmer(agent)
    assert warmer.edge_decision(now=100_000.0).action is None
    assert warmer.claim_edge(releasing=True, now=100_000.0) is None


def test_vertex_aliases_spoof_host_higher_ceiling_and_retention_clamp(monkeypatch, tmp_path):
    """Covers Vertex profile aliases (gcp-vertex/vertexai), leading-hyphen host spoofs,
    >30m ceiling non-inflation on openai_spec, retention clamping by route_ttl_ceilings,
    and google-ai-ultra ceiling resolution."""
    from agent.prompt_cache_clock import _is_vertex_base_url, classify_route

    # 1. Registered Vertex aliases classify Gemini models as google_implicit even without Vertex URL.
    for alias in ("gcp-vertex", "vertexai"):
        assert classify_route(
            provider=alias, base_url="https://proxy.example/v1", api_mode="chat_completions",
            model="google/gemini-4-neon", has_markers=False, retention=None,
        ) == "google_implicit"
        assert classify_route(
            provider=alias, base_url="https://proxy.example/v1", api_mode="chat_completions",
            model="meta/llama-4", has_markers=False, retention=None,
        ) == "openai_spec"

    # 2. Leading-hyphen spoof host is rejected.
    assert not _is_vertex_base_url("https://-aiplatform.googleapis.com/v1")

    # 3. openai_spec ceiling > 30m does NOT inflate default 30m reads, while a 5m ceiling clamps
    #    prompt_cache_retention: "24h" estimated_until down to +5m.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "prompt_caching:\n  route_ttl_ceilings:\n    deepseek: 12h\n    openai: 5m\n    google-ai-ultra: 12h\n",
        encoding="utf-8",
    )
    req_plain = {"messages": [{"role": "user", "content": "hi"}]}
    req_ret = {"messages": [{"role": "user", "content": "hi"}], "prompt_cache_retention": "24h"}
    usage = {"prompt_tokens": 20_000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 15_000}}

    ds_agent = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-chat", cache_ttl=None)
    _turn(ds_agent, req_plain, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(ds_agent) == ("30m", "declared", 2_800.0, 2_800.0)

    oai_agent = _agent("openai", "https://api.openai.com/v1", "gpt-5.4", cache_ttl=None)
    _turn(oai_agent, req_ret, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(oai_agent) == ("5m", "declared", 1_300.0, 1_300.0)

    ultra_agent = _agent(
        "google-ai-ultra", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon", cache_ttl=None
    )
    _turn(ultra_agent, req_plain, usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(ultra_agent) == ("12h", "assumed", None, 44_200.0)


def test_pre_upgrade_serialized_gemini_clock_normalizes_on_resume_and_stored_views():
    """Pre-#168473 Gemini sessions saved with ``route_class="openai_spec"`` (or ``"implicit"``) and a
    30m declared deadline must normalize through ``event_from_json`` so resume and stored-only views
    never cold-prune or display a fake 30m expiry before the next reply, while Vertex Claude, Vertex
    partner models, and post-upgrade ``google_implicit`` ceilings restore intact."""
    import json
    from agent.prompt_cache_clock import (
        CacheEvent, event_from_json, event_to_json, prompt_cache_is_cold, prompt_cache_warm_until,
        restore_cache_clock, stored_cache_window, stored_prompt_cache_warm_until,
    )

    gem_url = "https://generativelanguage.googleapis.com/v1beta"
    vertex_url = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi"
    for route_cls, route, dest in (
        ("openai_spec", ("gemini", gem_url, "gemini-4-neon"), ("gemini", gem_url, "gemini-4-neon")),
        ("implicit", ("google-ai-ultra", gem_url, "gemini-4-carbon"), ("google-ai-ultra", gem_url, "gemini-4-carbon")),
        ("openai_spec", ("vertex", vertex_url, "google/gemini-4-neon"), ("vertex", vertex_url, "google/gemini-4-neon")),
        ("openai_spec", ("openrouter", "https://openrouter.ai/api/v1", "moa"), ("gemini", gem_url, "gemini-4-neon")),
    ):
        legacy_raw = json.dumps({
            "route": list(route), "destination": list(dest), "route_class": route_cls, "requested_ttl": None,
            "sent_at": 1_000.0, "read_tokens": 195_000, "write_tokens": 0, "tier": "30m",
            "confidence": "declared", "reason": "openai_spec_30m", "coverage": {"30m": 2_800.0},
            "guaranteed_until": 2_800.0, "estimated_until": 2_800.0, "session_id": "s1", "generation": 0,
            "upstream": None,
        })

        # Stored-only display (before any agent runs) shows no fake 30m expiry or cold state.
        stored = stored_cache_window(legacy_raw, session_id="s1", generation=0, saved_route=route)
        assert stored is not None
        assert (stored["tier"], stored["confidence"], stored["guaranteed_until"], stored["estimated_until"]) == (
            None, "assumed", None, None
        )
        assert stored["coverage"] == {}
        line = render_prompt_cache_line(stored, now=1_000.0 + 35 * 60)
        assert line is not None and "unknown" in line.lower()
        assert stored_prompt_cache_warm_until(legacy_raw, session_id="s1", generation=0, saved_route=route) is None

        # Resumed agent before sending another turn must NOT cold-prune past 30m, while route_changed still fires.
        store = SimpleNamespace(
            get_prompt_cache_clock=lambda sid, raw=legacy_raw: {"clock": raw, "last_assistant_at": 1_000.0, "generation": 0},
            prompt_cache_generation=lambda sid: 0,
        )
        agent = _agent(route[0], route[1], route[2], cache_ttl=None, session_id="s1")
        agent._use_prompt_caching = False
        agent._session_db = store
        restored = restore_cache_clock(agent)
        assert restored is not None and restored.route_class == "google_implicit"
        assert _ends(agent) == (None, "assumed", None, None)
        assert not prompt_cache_is_cold(agent, now=1_000.0 + 35 * 60)
        assert prompt_cache_warm_until(agent) is None

        agent.model = "other-model"
        assert prompt_cache_is_cold(agent, now=1_000.0 + 35 * 60) is True
        assert prompt_cache_warm_until(agent) == 0.0

    # Post-upgrade google_implicit events with a configured ceiling and non-Gemini Vertex events stay intact.
    post_upgrade = CacheEvent(
        route=("gemini", gem_url, "gemini-4-neon"), destination=("gemini", gem_url, "gemini-4-neon"),
        route_class="google_implicit", requested_ttl=None, sent_at=1_000.0, read_tokens=195_000, write_tokens=0,
        tier="12h", confidence="assumed", reason="route_ceiling_12h", coverage={"12h": 44_200.0},
        guaranteed_until=None, estimated_until=44_200.0, session_id="s1", generation=0,
    )
    assert event_from_json(event_to_json(post_upgrade)) == post_upgrade

    vertex_llama = CacheEvent(
        route=("vertex", vertex_url, "meta/llama-4-maverick"),
        destination=("vertex", vertex_url, "meta/llama-4-maverick"),
        route_class="openai_spec", requested_ttl=None, sent_at=1_000.0, read_tokens=3_000, write_tokens=0,
        tier="30m", confidence="declared", reason="openai_spec_30m", coverage={"30m": 2_800.0},
        guaranteed_until=2_800.0, estimated_until=2_800.0, session_id="s1", generation=0,
    )
    assert event_from_json(event_to_json(vertex_llama)) == vertex_llama

    vertex_claude = CacheEvent(
        route=("vertex", vertex_url, "claude-sonnet-4-6"),
        destination=("vertex", vertex_url, "claude-sonnet-4-6"),
        route_class="anthropic_spec", requested_ttl="1h", sent_at=1_000.0, read_tokens=0, write_tokens=4_096,
        tier="1h", confidence="declared", reason="anthropic_requested", coverage={"1h": 4_600.0},
        guaranteed_until=4_600.0, estimated_until=4_600.0, session_id="s1", generation=0,
    )
    assert event_from_json(event_to_json(vertex_claude)) == vertex_claude


def test_lowering_or_removing_route_ttl_ceiling_clamps_carried_coverage_and_estimate(tmp_path, monkeypatch):
    """Lowering ``route_ttl_ceilings`` mid-session or across resume clamps carried coverage, carried
    ``estimated_until`` (including 24h retention), and confidence/reason on pure read hits."""
    from agent.prompt_cache_clock import event_to_json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    req_ret = {"messages": [{"role": "user", "content": "hi"}], "prompt_cache_retention": "24h"}
    req_plain = {"messages": [{"role": "user", "content": "hi"}]}
    read_usage = {"prompt_tokens": 4_000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3_000}}

    # 1. Saved 30m window (with 24h estimated_until) followed by a 5m ceiling and a pure read hit.
    initial = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-v4", cache_ttl=None)
    initial._use_prompt_caching = False
    saved_ev = _turn(initial, req_ret, read_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(initial) == ("30m", "declared", 2_800.0, 87_400.0)
    raw_saved = event_to_json(saved_ev)

    (tmp_path / "config.yaml").write_text(
        "prompt_caching:\n  route_ttl_ceilings:\n    deepseek: 5m\n    openai-api: 1h\n    gemini: 12h\n",
        encoding="utf-8",
    )

    # Read at t=1100 (still within 1000+300=1300): carried coverage & 24h estimate clamp to 5m (1400.0).
    resumed_early = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-v4", cache_ttl=None)
    resumed_early._use_prompt_caching = False
    resumed_early._session_db = SimpleNamespace(
        get_prompt_cache_clock=lambda sid: {"clock": raw_saved, "last_assistant_at": 1_000.0, "generation": None},
        prompt_cache_generation=lambda sid: None,
    )
    _turn(resumed_early, req_plain, read_usage, sent_at=1_100.0, monkeypatch=monkeypatch)
    assert _ends(resumed_early) == ("5m", "declared", 1_400.0, 1_400.0)
    assert cache_window(resumed_early).reason == "route_ceiling_5m"

    # Read at t=2000 (past 1000+300=1300): expired under 5m ceiling, falls through to fresh 5m verdict (2300.0).
    resumed_late = _agent("deepseek", "https://api.deepseek.com/v1", "deepseek-v4", cache_ttl=None)
    resumed_late._use_prompt_caching = False
    resumed_late._session_db = SimpleNamespace(
        get_prompt_cache_clock=lambda sid: {"clock": raw_saved, "last_assistant_at": 1_000.0, "generation": None},
        prompt_cache_generation=lambda sid: None,
    )
    _turn(resumed_late, req_plain, read_usage, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(resumed_late) == ("5m", "declared", 2_300.0, 2_300.0)
    assert cache_window(resumed_late).reason == "route_ceiling_5m"

    # 2. Proven 12h OpenAI write lowered to 1h ceiling stays write-anchored at write+1h and downgrades to declared.
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings: {}\n", encoding="utf-8")
    oai = _agent("openai-api", "https://api.openai.com/v1", "gpt-5.6-luna", api_mode="codex_responses")
    oai_write = {"input_tokens": 4_000, "output_tokens": 2, "input_tokens_details": {
        "cached_tokens": 0, "cache_write_tokens": 3_640,
        "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 3_640}}}
    oai_read = {"input_tokens": 4_000, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 3_640}}
    _turn(oai, _openai_request("12h"), oai_write, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(oai) == ("12h", "proven", 44_200.0, 44_200.0)

    (tmp_path / "config.yaml").write_text(
        "prompt_caching:\n  route_ttl_ceilings:\n    openai-api: 1h\n    gemini: 1h\n",
        encoding="utf-8",
    )
    _turn(oai, _openai_request("12h"), oai_read, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(oai) == ("1h", "declared", 4_600.0, 4_600.0)
    assert cache_window(oai).reason == "route_ceiling_1h"

    # 3. google_implicit ceiling lowered (12h -> 1h) then removed (1h -> None) drops carried coverage cleanly.
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    gemini: 12h\n",
                                          encoding="utf-8")
    gem = _agent("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-4-neon", cache_ttl=None)
    gem._use_prompt_caching = False
    _turn(gem, req_plain, read_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert _ends(gem) == ("12h", "assumed", None, 44_200.0)

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings:\n    gemini: 1h\n",
                                          encoding="utf-8")
    _turn(gem, req_plain, read_usage, sent_at=2_000.0, monkeypatch=monkeypatch)
    assert _ends(gem) == ("1h", "assumed", None, 5_600.0)
    assert cache_window(gem).reason == "route_ceiling_1h"

    (tmp_path / "config.yaml").write_text("prompt_caching:\n  route_ttl_ceilings: {}\n", encoding="utf-8")
    _turn(gem, req_plain, read_usage, sent_at=2_500.0, monkeypatch=monkeypatch)
    assert _ends(gem) == (None, "assumed", None, None)
    assert cache_window(gem).reason == "google_implicit"


def test_declared_cache_spec_integrates_with_google_implicit_and_ignores_openai_options(monkeypatch):
    """Provider profiles may explicitly declare ``prompt_cache_spec="google_implicit"`` (e.g. a process
    transport), explicit ``anthropic_spec`` / ``openai_spec`` declarations override URL/model heuristics,
    and ``google_implicit`` ignores stray OpenAI ``ttl`` / ``prompt_cache_retention`` fields."""
    import providers as _providers
    from agent.prompt_cache_clock import prompt_cache_is_cold
    from providers import register_provider
    from providers.base import ProviderProfile

    _providers._discover_providers()
    monkeypatch.setattr(_providers, "_REGISTRY", dict(_providers._REGISTRY))
    monkeypatch.setattr(_providers, "_ALIASES", dict(_providers._ALIASES))
    monkeypatch.setattr(_providers, "_PROVIDER_LIST_CACHE", None)

    proc_gem = ProviderProfile(name="process-gemini", auth_type="external_process", base_url="process://gemini")
    proc_gem.prompt_cache_spec = "google_implicit"
    register_provider(proc_gem)

    agent = _agent("process-gemini", "process://gemini", "cli-default", cache_ttl=None)
    agent._use_prompt_caching = False
    req_with_oai_opts = {
        "messages": [{"role": "user", "content": "hi"}],
        "prompt_cache_options": {"ttl": "30m"},
        "prompt_cache_retention": "24h",
    }
    read_usage = {"prompt_tokens": 20_000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 18_000}}
    ev = _turn(agent, req_with_oai_opts, read_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert ev.route_class == "google_implicit"
    assert ev.requested_ttl is None
    assert _ends(agent) == (None, "assumed", None, None)
    assert not prompt_cache_is_cold(agent, now=1_000.0 + 35 * 60)

    # An explicit anthropic_spec declaration on a marker-less route wins over model name and stays unknown without split.
    proc_claude = ProviderProfile(name="process-claude-gem", auth_type="external_process", base_url="process://c")
    proc_claude.prompt_cache_spec = "anthropic_spec"
    register_provider(proc_claude)
    claude_agent = _agent("process-claude-gem", "process://c", "gemini-named-alias", cache_ttl=None)
    claude_agent._use_prompt_caching = False
    ev_claude = _turn(claude_agent, req_with_oai_opts, read_usage, sent_at=1_000.0, monkeypatch=monkeypatch)
    assert ev_claude.route_class == "anthropic_spec"
    assert (cache_window(claude_agent).confidence, cache_window(claude_agent).reason) == (
        "unknown", "runtime_tier_unreported"
    )
