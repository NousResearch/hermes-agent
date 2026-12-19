"""Cache charges follow the billing route, not the model author's prices.

Official sources and rate units are documented in
website/docs/developer-guide/prompt-cache-costs.md. Catalogs below are
controlled test inputs, not recordings of provider invoices.
"""

from decimal import Decimal

import pytest

from agent import usage_pricing
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, normalize_usage


@pytest.mark.parametrize("provider", ["openrouter", "nous"])
def test_catalog_numeric_zero_wins_over_legacy_alias(monkeypatch, provider):
    catalog = {"vendor/model": {"pricing": {
        "prompt": 0, "completion": 0,
        "cache_read": 0, "input_cache_read": "0.000001",
        "cache_write": 0, "input_cache_write": "0.000002",
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    result = estimate_usage_cost("vendor/model", CanonicalUsage(
        input_tokens=1000, output_tokens=1000, cache_read_tokens=1000, cache_write_tokens=1000,
    ), provider=provider)
    assert (result.status, result.amount_usd) == ("estimated", Decimal(0))


@pytest.mark.parametrize("provider", ["openrouter", "nous"])
def test_catalog_zero_hour_rate_is_not_replaced_by_short_write_rate(monkeypatch, provider):
    catalog = {"vendor/model": {"pricing": {
        "prompt": "0.000001", "completion": "0.000002",
        "input_cache_write": "0.00000125", "input_cache_write_1h": 0,
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    result = estimate_usage_cost("vendor/model", CanonicalUsage(
        cache_write_tokens=1000, cache_write_by_ttl=(("1h", 1000),),
    ), provider=provider)
    assert result.amount_usd == Decimal(0)


@pytest.mark.parametrize("provider", ["openrouter", "nous"])
@pytest.mark.parametrize("ttl", ["1h", "12h"])
def test_unpublished_long_lifetime_charge_stays_unknown(monkeypatch, provider, ttl):
    catalog = {"anthropic/claude-sonnet-5.5": {"pricing": {
        "prompt": "0.0000016", "completion": "0.000008",
        "input_cache_write": "0.000002",
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    result = estimate_usage_cost("anthropic/claude-sonnet-5.5", CanonicalUsage(
        cache_write_tokens=1000, cache_write_by_ttl=((ttl, 1000),),
    ), provider=provider)
    assert (result.status, result.amount_usd) == ("unknown", None)


@pytest.mark.parametrize("mode,provider,total,details", [
    ("codex_responses", "openai", "input_tokens", "input_tokens_details"),
    ("chat_completions", "openai", "prompt_tokens", "prompt_tokens_details"),
    ("chat_completions", "openrouter", "prompt_tokens", "prompt_tokens_details"),
    ("chat_completions", "nous", "prompt_tokens", "prompt_tokens_details"),
])
def test_reported_openai_write_lifetimes_survive_normalization(mode, provider, total, details):
    usage = normalize_usage({total: 12000, details: {
        "cached_tokens": 4000, "cache_write_tokens": 7000,
        "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 4000},
    }}, provider=provider, api_mode=mode)
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (1000, 4000, 7000)
    assert dict(usage.cache_write_by_ttl) == {"30m": 3000, "12h": 4000}


def test_direct_openai_mixed_write_lifetimes_use_published_rates():
    # https://developers.openai.com/api/docs/pricing : gpt-6.1-sol standard tier.
    result = estimate_usage_cost("gpt-6.1-sol", CanonicalUsage(
        input_tokens=1000, cache_read_tokens=4000, cache_write_tokens=7000,
        cache_write_by_ttl=(("30m", 3000), ("12h", 4000)),
    ), provider="openai")
    expected = (Decimal(1000) * 2 + Decimal(4000) * Decimal("0.10")
                + Decimal(3000) * Decimal("2.50") + Decimal(4000) * 5) / Decimal(1000000)
    assert result.amount_usd == expected


@pytest.mark.parametrize("prompt_tokens", [272000, 272001])
def test_direct_openai_long_write_uses_whole_request_context_tier(prompt_tokens):
    ordinary = prompt_tokens - 7000
    multiplier = Decimal(1) if prompt_tokens == 272000 else Decimal(2)
    result = estimate_usage_cost("gpt-6.1-sol", CanonicalUsage(
        input_tokens=ordinary, cache_write_tokens=7000,
        cache_write_by_ttl=(("30m", 3000), ("12h", 4000)),
    ), provider="openai")
    expected = multiplier * (Decimal(ordinary) * 2 + Decimal(3000) * Decimal("2.50")
                             + Decimal(4000) * 5) / Decimal(1000000)
    assert result.amount_usd == expected


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-4.1"])
def test_older_openai_snapshot_does_not_inherit_extended_write_pricing(model):
    result = estimate_usage_cost(model, CanonicalUsage(
        cache_write_tokens=1000, cache_write_by_ttl=(("12h", 1000),),
    ), provider="openai")
    assert (result.status, result.amount_usd) == ("unknown", None)


@pytest.mark.parametrize("provider", ["openrouter", "nous"])
def test_catalog_hour_write_rate_beats_model_author_multiplier(monkeypatch, provider):
    catalog = {"openai/gpt-6.1-sol": {"pricing": {
        "prompt": "0.0000016", "completion": "0.000008",
        "input_cache_write": "0.000002", "input_cache_write_1h": "0.000003",
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    result = estimate_usage_cost("openai/gpt-6.1-sol", CanonicalUsage(
        cache_write_tokens=1000, cache_write_by_ttl=(("1h", 1000),),
    ), provider=provider)
    assert result.amount_usd == Decimal("0.003")
