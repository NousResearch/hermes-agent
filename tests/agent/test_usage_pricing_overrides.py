"""Behaviour contracts: ``pricing_overrides`` declared rates, including negotiated contract rate
cards scoped to one endpoint, with effective dates and historical rate versions."""

from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import json

import pytest

from agent.insights import _estimate_cost
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, normalize_usage
from hermes_constants import get_hermes_home


def _write_config(data: dict) -> None:
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps(data), encoding="utf-8")  # JSON is valid YAML


@pytest.mark.parametrize("entry, model, provider, base_url", [
    # A custom gateway model: no snapshot, no /models pricing.
    ({"provider": "custom", "model": "relay-model-1"}, "relay-model-1", "custom", "http://127.0.0.1:9/v1"),
    # ``custom:<name>`` spelling against the canonical route; full id vs basename.
    ({"provider": "custom:fireworks", "model": "kimi-k2p6"},
     "accounts/fireworks/models/kimi-k2p6", "custom:fireworks", "https://api.fireworks.ai/inference/v1"),
    # No provider: matches every route, and wins over the bundled snapshot.
    ({"model": "claude-opus-5"}, "claude-opus-5", "anthropic", None),
])
def test_pricing_overrides_in_config_price_the_route(entry, model, provider, base_url):
    _write_config({"pricing_overrides": [
        {**entry, "output_per_million": 9},  # missing a required rate: skipped, never masks the next
        {**entry, "input_per_million": 1, "output_per_million": 3, "cache_write_1h_per_million": 4},
    ]})
    usage = normalize_usage({
        "input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000,
        "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000},
    }, provider="anthropic", api_mode="anthropic_messages")

    result = estimate_usage_cost(model, usage, provider=provider, base_url=base_url)

    assert (result.source, result.status, result.amount_usd) == ("user_override", "estimated", Decimal(8))


@pytest.mark.parametrize("model, provider, served", [
    ("claude-opus-5", "anthropic", {"speed": "fast"}),
    ("gpt-6.1-sol", "openai", {"service_tier": "ultrafast"}),
    ("gpt-6-luna", "openai", {"service_tier": "ultrafast"}),  # no bundled Ultrafast row
])
def test_pricing_override_stays_final_at_a_served_speed(model, provider, served):
    _write_config({"pricing_overrides": [{"model": model, "input_per_million": 1, "output_per_million": 3}]})
    usage = replace(normalize_usage({"input_tokens": 1_000_000, "output_tokens": 1_000_000}, provider="anthropic"),
                    raw_usage=served)

    result = estimate_usage_cost(model, usage, provider=provider)

    assert (result.source, result.amount_usd) == ("user_override", Decimal(4))


@pytest.mark.parametrize("bad", [
    {"input_per_million": "NaN"},
    {"output_per_million": "Infinity"},
    {"input_per_million": -1},
    {"cache_read_per_million": "sNaN"},
    {"request_cost": -0.5},
    {"effective_from": "next tuesday"},
])
def test_malformed_override_rate_is_skipped_for_the_next_valid_entry(bad):
    entry = {"provider": "custom", "model": "relay-model-1", "input_per_million": 1, "output_per_million": 3}
    _write_config({"pricing_overrides": [{**entry, **bad}, entry]})
    usage = normalize_usage({"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000})

    result = estimate_usage_cost("relay-model-1", usage, provider="custom", base_url="http://127.0.0.1:9/v1")

    assert (result.source, result.amount_usd, result.label) == ("user_override", Decimal(4), "~$4.00")


_PROXY = "https://llm-gateway.corp.example/anthropic"
_MILLION_EACH = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000,
                               cache_write_tokens=1_000_000)
# Bundled claude-opus-5 list price: $5 in, $25 out, $0.50 hits, $6.25 5-minute writes.
_LIST = Decimal("36.75")


def test_negotiated_contract_reprices_only_its_endpoint_and_its_dates():
    _write_config({"pricing_overrides": [
        # A provider-wide public rate card ranks below the endpoint-scoped contract.
        {"provider": "anthropic", "model": "claude-opus-5", "input_per_million": 5, "output_per_million": 25,
         "cache_read_per_million": "0.5", "cache_write_per_million": "6.25"},
        # 2026 contract: 20% off list, with its own cache-hit rate.
        {"model": "claude-opus-5", "base_url": _PROXY + "/", "contract": "Corp EDP",
         "effective_from": "2026-01-01", "effective_until": "2027-01-01",
         "multiplier": "0.8", "cache_read_per_million": "0.1"},
        # 2027 renewal: 30% off list.
        {"model": "claude-opus-5", "base_url": _PROXY, "contract": "Corp EDP", "effective_from": "2027-01-01",
         "multiplier": "0.7"},
        # A declaration never prices a subscription route.
        {"model": "gpt-6.1-sol", "input_per_million": 99, "output_per_million": 99},
    ]})
    mid_2026, mid_2027 = datetime(2026, 6, 1, tzinfo=UTC), datetime(2027, 6, 1, tzinfo=UTC)

    def cost(base_url, at, model="claude-opus-5", provider="anthropic"):
        return estimate_usage_cost(model, _MILLION_EACH, provider=provider, base_url=base_url, at=at)

    contract_2026 = cost(_PROXY + "/v1", mid_2026)
    assert (contract_2026.source, contract_2026.pricing_version) == ("custom_contract", "Corp EDP@2026-01-01")
    assert contract_2026.amount_usd == Decimal("0.8") * (5 + 25 + Decimal("6.25")) + Decimal("0.1")
    renewal = cost(_PROXY, mid_2027)
    assert (renewal.amount_usd, renewal.pricing_version) == (Decimal("0.7") * _LIST, "Corp EDP@2027-01-01")
    # The same model id on another endpoint (or a sibling path on that host) keeps its price.
    for other in ("https://api.anthropic.com", "https://llm-gateway.corp.example/anthropic-eu", None):
        public = cost(other, mid_2026)
        assert (public.source, public.amount_usd) == ("user_override", _LIST)
    # Before the contract started, the endpoint paid list price.
    assert cost(_PROXY, datetime(2025, 12, 31, tzinfo=UTC)).amount_usd == _LIST
    included = cost(None, mid_2026, model="gpt-6.1-sol", provider="openai-codex")
    assert (included.status, included.amount_usd) == ("included", Decimal(0))
    # Re-pricing a past session uses the rate version in force when it ran, not today's.
    session = {"model": "claude-opus-5", "billing_provider": "anthropic", "billing_base_url": _PROXY,
               "started_at": mid_2026.timestamp(), "input_tokens": 1_000_000, "output_tokens": 1_000_000,
               "cache_read_tokens": 1_000_000, "cache_write_tokens": 1_000_000}
    assert _estimate_cost(session) == (float(contract_2026.amount_usd), "estimated")
