"""The billing-model dictionary: published rules as data, replaceable by an engine.

Mocked usage/provider objects stand in for a live API: the cost of a request is a
pure function of the token counts and the twin, so no network call is needed.
"""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import billing_models
from agent.billing_models import (
    ANTHROPIC, BILLING_MODELS, BillingModel, CachePlan, Tier, TokenRates,
    price_request, replace_billing_model, resolve_ttl, tier_for,
)
from agent.prompt_caching import apply_anthropic_cache_control

D = Decimal


@pytest.fixture(autouse=True)
def _isolated_dict():
    saved = dict(BILLING_MODELS)
    saved_active = billing_models.ACTIVE_MODEL
    saved_exceptions = dict(billing_models.COST_MODEL_EXCEPTIONS)
    yield
    BILLING_MODELS.clear()
    BILLING_MODELS.update(saved)
    billing_models.COST_MODEL_EXCEPTIONS.clear()
    billing_models.COST_MODEL_EXCEPTIONS.update(saved_exceptions)
    billing_models.replace_billing_model("anthropic", saved_active)


def _usage(**kw):
    """A minimal stand-in for the SDK usage object used by the pricing path."""
    return SimpleNamespace(**kw)


# ── Dictionary shape and provenance ─────────────────────────────────────────


def test_anthropic_is_the_first_dictionary_entry():
    assert next(iter(BILLING_MODELS)) == "anthropic"
    assert BILLING_MODELS["anthropic"] is ANTHROPIC
    assert ANTHROPIC.source_url.startswith("https://docs.anthropic.com/")
    assert ANTHROPIC.observed_at == "2026-11-29"
    for key in ("codex", "nous", "openrouter"):
        assert key in BILLING_MODELS


def test_unknown_model_has_no_silent_price_fallback():
    with pytest.raises(KeyError):
        tier_for(ANTHROPIC, "not-a-claude-model", 1)


def test_providers_do_not_share_one_rate_shape():
    assert BILLING_MODELS["anthropic"].kind == "token_rates"
    assert BILLING_MODELS["codex"].kind == "credits"
    assert BILLING_MODELS["nous"].kind == "prompt_completion"
    assert BILLING_MODELS["openrouter"].kind == "pass_through"
    with pytest.raises(TypeError):
        tier_for(BILLING_MODELS["codex"], "gpt-6-2-sol", 1)


def test_codex_bills_credits_without_a_cache_write_line():
    codex = BILLING_MODELS["codex"]
    cost = price_request(codex, "gpt-6-2-astra", input_tokens=1_000_000, cache_read_tokens=1_000_000)
    assert cost == D("210")  # 200 input + 10 cached credits; no write charge


def test_nous_bills_prompt_and_completion_without_cache_lines():
    nous = BILLING_MODELS["nous"]
    cost = price_request(nous, "hermes-4-70b", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == D("0.25")


def test_openrouter_has_no_local_rate_card():
    with pytest.raises(TypeError):
        price_request(BILLING_MODELS["openrouter"], "anything", input_tokens=1)


def test_the_haiku_exception_is_a_named_replaceable_dictionary_entry():
    from agent.billing_models import COST_MODEL_EXCEPTIONS

    assert ANTHROPIC.models["claude-haiku-5-5"] is COST_MODEL_EXCEPTIONS["haiku-100k-5x"]
    replacement = (Tier(100_000, TokenRates(D("1"), D("2"), D("0.1"), D("0.125"))),
                   Tier(None, TokenRates(D("2"), D("4"), D("0.2"), D("0.25"))))
    COST_MODEL_EXCEPTIONS["haiku-100k-5x"] = replacement
    # The bound object is stable: replacing the key does not mutate a caller's capture.
    assert tier_for(ANTHROPIC, "claude-haiku-5-5", 100_001).input == D("0.50")
    rebound = BillingModel(
        source_url=ANTHROPIC.source_url, observed_at=ANTHROPIC.observed_at, rule=ANTHROPIC.rule,
        models={**ANTHROPIC.models, "claude-haiku-5-5": COST_MODEL_EXCEPTIONS["haiku-100k-5x"]},
        features=ANTHROPIC.features,
    )
    assert tier_for(rebound, "claude-haiku-5-5", 100_001).input == D("2")


# ── Breakpoints and layout ──────────────────────────────────────────────────


def test_breakpoint_count_matches_the_host_planner():
    assert ANTHROPIC.cache.max_breakpoints == 4
    assert "static system prefix" in ANTHROPIC.cache.layout_with_static_prefix
    assert "last 2" in ANTHROPIC.cache.layout_with_static_prefix
    assert "last 3" in ANTHROPIC.cache.layout_without_static_prefix


def test_apply_anthropic_cache_control_never_exceeds_the_budget(monkeypatch):
    # Mock a route that cannot carry role:tool markers: the budget must reallocate,
    # never accumulate markers past the twin's declared count.
    mocked = MagicMock(return_value=False)
    monkeypatch.setattr("agent.prompt_caching._can_carry_marker", mocked)
    messages = [
        {"role": "system", "content": "sys " * 500},
        *[{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " * 100}
          for i in range(10)],
    ]
    planned = apply_anthropic_cache_control(messages, static_system_prefix="sys " * 20)
    count = 0
    for m in planned:
        count += 1 if "cache_control" in m else 0
        content = m.get("content")
        if isinstance(content, list):
            count += sum(1 for p in content if isinstance(p, dict) and "cache_control" in p)
    assert count <= ANTHROPIC.cache.max_breakpoints
    # Idempotence: a second pass must not accumulate more.
    again = apply_anthropic_cache_control(planned, static_system_prefix="sys " * 20)
    count2 = sum(1 for m in again for p in ([m] if not isinstance(m.get("content"), list) else m["content"])
                 if isinstance(p, dict) and "cache_control" in p)
    assert count2 <= ANTHROPIC.cache.max_breakpoints


# ── Lease time options ──────────────────────────────────────────────────────


def test_ttl_options_are_the_host_ones():
    assert ANTHROPIC.cache.ttl_options == ("5m", "1h", "auto")
    assert ANTHROPIC.cache.default_ttl == "5m"


@pytest.mark.parametrize("source,expected", [
    ("cron", "5m"), ("subagent", "5m"), ("webhook", "5m"),
    ("cli", "1h"), ("tui", "1h"), ("telegram", "1h"), ("", "1h"),
])
def test_auto_ttl_follows_the_session_pace(source, expected):
    assert resolve_ttl(ANTHROPIC.cache, "auto", source=source) == expected


def test_auto_ttl_machine_paced_override_and_route_clamp():
    assert resolve_ttl(ANTHROPIC.cache, "auto", source="cli", machine_paced=True) == "5m"
    assert resolve_ttl(ANTHROPIC.cache, "1h", supports_1h=False) == "5m"
    assert resolve_ttl(ANTHROPIC.cache, "auto", source="cli", supports_1h=False) == "5m"


def test_falsy_ttl_disables_caching():
    assert resolve_ttl(ANTHROPIC.cache, None) == ""
    assert resolve_ttl(ANTHROPIC.cache, "off") == "off"


# ── Costs and the 100k boundary ─────────────────────────────────────────────


def test_haiku_100k_boundary_is_inclusive_and_fivefold():
    rates = ANTHROPIC.models["claude-haiku-5-5"]
    assert tier_for(ANTHROPIC, "claude-haiku-5-5", 100_000) is rates[0].rates
    above = tier_for(ANTHROPIC, "claude-haiku-5-5", 100_001)
    below = rates[0].rates
    for field in ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h"):
        assert getattr(above, field) == 5 * getattr(below, field)


def test_cache_reads_count_toward_the_haiku_tier():
    # Prompt tokens = input + cache read + cache write, not just uncached input.
    assert tier_for(ANTHROPIC, "claude-haiku-5-5", 99_000).input == D("0.10")
    assert tier_for(ANTHROPIC, "claude-haiku-5-5", 101_000).input == D("0.50")


def test_price_request_reprices_the_whole_request_above_the_boundary():
    # Output tokens do not count toward the tier; input + cache reads + writes do.
    below = price_request(
        ANTHROPIC, "claude-haiku-5-5",
        input_tokens=96_000, cache_read_tokens=3_000, output_tokens=2_000,
    )
    above = price_request(
        ANTHROPIC, "claude-haiku-5-5",
        input_tokens=99_000, cache_read_tokens=3_000, output_tokens=2_000,
    )
    # Crossing 100k re-prices every component, so the jump is far more than 5x of
    # the small input delta.
    assert above > 4 * below


def test_flat_model_ignores_the_tier_machinery():
    assert tier_for(ANTHROPIC, "claude-opus-5-5", 500_000).input == D("4.00")
    cost = price_request(ANTHROPIC, "claude-opus-5-5", input_tokens=1_000_000)
    assert cost == D("4.00")


def test_cache_hit_beats_cache_write_after_enough_reads():
    write = ANTHROPIC.models["claude-haiku-5-5"][0].rates.cache_write_5m
    read = ANTHROPIC.models["claude-haiku-5-5"][0].rates.cache_read
    assert write == D("1.25") * D("0.10")
    assert read == D("0.10") * D("0.10")


# ── Engine replacement ──────────────────────────────────────────────────────


def test_an_engine_replaces_a_key_with_its_own_billing_model():
    engine = MagicMock()
    engine.billing_model = BillingModel(
        source_url="https://example.invalid/rates", observed_at="2026-11-29", rule="flat",
        models={"own-model": TokenRates(D("1"), D("2"), D("0.1"), D("0"))},
        features={},
    )
    BILLING_MODELS["codex"] = engine.billing_model
    assert tier_for(BILLING_MODELS["codex"], "own-model", 1) is engine.billing_model.models["own-model"]
    assert price_request(BILLING_MODELS["codex"], "own-model", input_tokens=1_000_000) == D("1")


def test_cache_plan_is_replaceable_too():
    custom = CachePlan(max_breakpoints=2, ttl_options=("5m",))
    model = BillingModel(source_url="x", observed_at="x", rule="x", models={}, features={}, cache=custom)
    assert model.cache.max_breakpoints == 2
    assert resolve_ttl(model.cache, "auto", source="cli") == "5m"


def test_host_ttl_resolution_reads_the_dictionary_at_call_time():
    """The provider tables are gone from prompt_caching: replacing the key changes the host."""
    from agent.prompt_caching import auto_cache_ttl_for_source, effective_cache_ttl

    assert auto_cache_ttl_for_source("cron") == "5m"
    assert effective_cache_ttl("1h", provider="alibaba", model="claude-x") == "5m"

    custom = CachePlan(
        machine_paced_sources=frozenset(),
        qwen_alibaba_providers=frozenset(),
        measured_1h_providers=frozenset(),
        no_1h_tier_models=frozenset(),
    )
    replace_billing_model("anthropic", BillingModel(
        source_url="x", observed_at="x", rule="x", models={}, features={}, cache=custom,
    ))
    assert auto_cache_ttl_for_source("cron") == "1h"
    assert effective_cache_ttl("1h", provider="alibaba", model="claude-x") == "1h"
