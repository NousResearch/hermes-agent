"""Whole-prompt tiers from official pages and billing-route catalogs."""

from decimal import Decimal

import pytest

from agent import usage_pricing
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, get_pricing_entry


@pytest.mark.parametrize("prompt_tokens", [100000, 100001])
def test_direct_haiku_prompt_tier_counts_reads_and_hour_writes(prompt_tokens):
    # https://platform.claude.com/docs/en/about-claude/pricing#long-context-pricing
    ordinary = prompt_tokens - 50000
    scale = Decimal(1) if prompt_tokens == 100000 else Decimal(5)
    result = estimate_usage_cost("claude-haiku-5-5", CanonicalUsage(
        input_tokens=ordinary, output_tokens=1000, cache_read_tokens=30000,
        cache_write_tokens=20000, cache_write_by_ttl=(("1h", 20000),),
    ), provider="anthropic")
    expected = scale * (Decimal(ordinary) * Decimal("0.10") + Decimal(1000) * Decimal("0.50")
                        + Decimal(30000) * Decimal("0.01") + Decimal(20000) * Decimal("0.20")) / Decimal(1000000)
    assert result.amount_usd == expected
    entry = get_pricing_entry("claude-haiku-5-5", provider="anthropic")
    assert entry.source_url.endswith("#long-context-pricing")


@pytest.mark.parametrize("model,read_rate", [("claude-sonnet-5-5", "0.10"),
                                               ("claude-fable-5-1", "0.25"),
                                               ("claude-fable-5", "1.00")])
def test_direct_anthropic_reads_use_model_specific_discount(model, read_rate):
    result = estimate_usage_cost(model, CanonicalUsage(cache_read_tokens=10000), provider="anthropic")
    assert result.amount_usd == Decimal(10000) * Decimal(read_rate) / Decimal(1000000)
    assert result.source == "official_docs_snapshot"


@pytest.mark.parametrize("provider", ["openrouter", "nous"])
@pytest.mark.parametrize("prompt_tokens,scale", [(100000, 1), (100001, 2), (200000, 2), (200001, 3)])
def test_catalog_context_overrides_price_whole_prompt_and_hour_write(monkeypatch, provider, prompt_tokens, scale):
    # Shape: https://openrouter.ai/docs/client-sdks/python/components/pricingoverride
    # The same overrides shape is published by https://inference-api.nousresearch.com/v1/models.
    catalog = {"vendor/tiered": {"pricing": {
        "prompt": "0.000001", "completion": "0.000002", "input_cache_read": "0.0000001",
        "input_cache_write": "0.00000125", "input_cache_write_1h": "0.000002",
        "overrides": [{"min_prompt_tokens": 100000, "prompt": "0.000002", "completion": "0.000004",
                       "input_cache_read": "0.0000002", "input_cache_write_1h": "0.000004"},
                      {"min_prompt_tokens": 200000, "prompt": "0.000003", "completion": "0.000006",
                       "input_cache_read": "0.0000003", "input_cache_write_1h": "0.000006"}],
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    result = estimate_usage_cost("vendor/tiered", CanonicalUsage(
        input_tokens=prompt_tokens - 50000, output_tokens=1000, cache_read_tokens=30000,
        cache_write_tokens=20000, cache_write_by_ttl=(("1h", 20000),),
    ), provider=provider)
    expected = Decimal(scale) * (Decimal(prompt_tokens - 50000) + Decimal(1000) * 2
                                + Decimal(30000) * Decimal("0.1") + Decimal(20000) * 2) / Decimal(1000000)
    assert result.amount_usd == expected


@pytest.mark.parametrize("provider", ["openrouter", "nous"])
def test_time_conditioned_catalog_price_is_not_treated_as_unconditional(monkeypatch, provider):
    catalog = {"vendor/timed": {"pricing": {"prompt": "0.000001", "completion": "0.000002",
        "overrides": [{"utc_start": 100, "utc_end": 400, "prompt": "0.000003"}],
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    result = estimate_usage_cost("vendor/timed", CanonicalUsage(input_tokens=1000), provider=provider)
    assert (result.status, result.amount_usd) == ("unknown", None)


def test_catalog_override_order_is_per_key_not_threshold_order(monkeypatch):
    catalog = {"vendor/tiered": {"pricing": {"prompt": "0.000001", "completion": "0.000002",
        "overrides": [{"min_prompt_tokens": 1000, "prompt": "0.000003"},
                      {"min_prompt_tokens": 500, "prompt": "0.000002"},
                      {"completion": "0.000004"}],
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda: catalog)
    result = estimate_usage_cost("vendor/tiered", CanonicalUsage(input_tokens=2000, output_tokens=1000),
                                 provider="openrouter")
    assert result.amount_usd == Decimal("0.008")


def test_refused_endpoint_price_does_not_fall_through_to_another_catalog(monkeypatch):
    catalog = {"gpt-5-nano": {"pricing": {"prompt": "0.000001", "completion": "0.000002",
        "overrides": [{"utc_start": 100, "utc_end": 400, "prompt": "0.000003"}],
    }}}
    monkeypatch.setattr(usage_pricing, "fetch_endpoint_model_metadata", lambda *a, **k: catalog)
    monkeypatch.setattr(usage_pricing, "_models_dev_pricing_entry", lambda *_: usage_pricing.PricingEntry(
        input_cost_per_million=Decimal(1), output_cost_per_million=Decimal(2),
    ))
    result = estimate_usage_cost("gpt-5-nano", CanonicalUsage(input_tokens=1000), provider="openai",
                                base_url="https://api.openai.com/v1")
    assert (result.status, result.amount_usd) == ("unknown", None)
