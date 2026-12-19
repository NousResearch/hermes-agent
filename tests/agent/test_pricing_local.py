"""User-local pricing overrides and display currency."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from agent.pricing_local import reset_pricing_local_cache
from agent.usage_pricing import (
    CanonicalUsage,
    _OFFICIAL_DOCS_PRICING,
    estimate_usage_cost,
    format_cost_label,
    get_pricing_entry,
)


@pytest.fixture(autouse=True)
def _clear_pricing_local_cache():
    reset_pricing_local_cache()
    yield
    reset_pricing_local_cache()


def _write_config(tmp_path, payload: dict) -> str:
    path = tmp_path / "pricing_local.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_no_config_matches_golden_format_cost_label():
    assert format_cost_label(Decimal(0)) == "$0.00"
    assert format_cost_label(Decimal("0.004640")) == "~$0.0046"
    assert format_cost_label(Decimal("1.23")) == "~$1.23"


def test_no_config_official_snapshot_unchanged():
    entry = get_pricing_entry("claude-sonnet-4-6", provider="anthropic")
    assert entry is not None
    assert entry.source == "official_docs_snapshot"


@pytest.fixture
def pricing_env(tmp_path, monkeypatch):
    def install(payload: dict) -> None:
        reset_pricing_local_cache()
        monkeypatch.setenv("HERMES_PRICING_LOCAL_FILE", _write_config(tmp_path, payload))

    return install


def test_discount_applies_all_rate_fields(pricing_env):
    pricing_env({
        "display_currency": "USD",
        "usd_to_local": "1",
        "overrides": [{
            "provider": "openai",
            "model": "gpt-6-astra",
            "discount": "0.50",
            "pricing_version": "demo-half-off",
        }],
    })
    base = _OFFICIAL_DOCS_PRICING[("openai", "gpt-6-astra")]
    entry = get_pricing_entry("gpt-6-astra", provider="openai")
    assert entry is not None
    assert entry.source == "custom_contract"
    assert entry.input_cost_per_million == base.input_cost_per_million * Decimal("0.5")
    assert entry.output_cost_per_million == base.output_cost_per_million * Decimal("0.5")
    assert entry.cache_read_cost_per_million == base.cache_read_cost_per_million * Decimal("0.5")
    assert entry.cache_write_cost_per_million == base.cache_write_cost_per_million * Decimal("0.5")
    assert entry.input_cost_per_million_above == base.input_cost_per_million_above * Decimal("0.5")
    assert entry.cache_write_cost_per_million_above == base.cache_write_cost_per_million_above * Decimal("0.5")


def test_absolute_cny_override_canonical_usd_and_yen_label(pricing_env):
    fx = Decimal("7.2")
    pricing_env({
        "display_currency": "CNY",
        "usd_to_local": str(fx),
        "overrides": [{
            "provider": "acme-cloud",
            "model": "widget-pro-v2",
            "currency": "CNY",
            "input_per_million": "72.00",
            "output_per_million": "144.00",
            "cache_read_per_million": "7.20",
            "pricing_version": "example-placeholder",
        }],
    })
    entry = get_pricing_entry("widget-pro-v2", provider="acme-cloud")
    assert entry is not None
    assert entry.source == "user_override"
    assert entry.input_cost_per_million == Decimal("72") / fx
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=0)
    cost = estimate_usage_cost("widget-pro-v2", usage, provider="acme-cloud")
    assert cost.amount_usd == Decimal("72") / fx
    assert cost.label == "~¥72.00"
    assert cost.label.replace("¥", "")  # round-trip display uses same fx


def test_override_precedence_over_snapshot(pricing_env):
    pricing_env({
        "display_currency": "USD",
        "usd_to_local": "1",
        "overrides": [{
            "provider": "openai",
            "model": "gpt-6-luna",
            "input_per_million": "99.00",
            "output_per_million": "99.00",
            "currency": "USD",
        }],
    })
    entry = get_pricing_entry("gpt-6-luna", provider="openai")
    assert entry is not None
    assert entry.source == "user_override"
    assert entry.input_cost_per_million == Decimal("99")


def test_subscription_route_unaffected(pricing_env):
    pricing_env({
        "display_currency": "USD",
        "usd_to_local": "1",
        "overrides": [{
            "provider": "openai-codex",
            "model": "gpt-5.4-mini",
            "input_per_million": "99.00",
            "output_per_million": "99.00",
            "currency": "USD",
        }],
    })
    entry = get_pricing_entry("gpt-5.4-mini", provider="openai-codex")
    assert entry is not None
    assert entry.pricing_version == "included-route"


def test_malformed_config_ignored(caplog, pricing_env, tmp_path, monkeypatch):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("HERMES_PRICING_LOCAL_FILE", str(path))
    reset_pricing_local_cache()
    entry = get_pricing_entry("claude-sonnet-4-6", provider="anthropic")
    assert entry.source == "official_docs_snapshot"
    assert any("malformed" in r.message.lower() for r in caplog.records)


def test_missing_config_file_graceful(tmp_path, monkeypatch):
    missing = tmp_path / "nope.json"
    monkeypatch.setenv("HERMES_PRICING_LOCAL_FILE", str(missing))
    reset_pricing_local_cache()
    entry = get_pricing_entry("claude-sonnet-4-6", provider="anthropic")
    assert entry.source == "official_docs_snapshot"


def test_sub_cent_honesty_in_local_currency(pricing_env):
    pricing_env({
        "display_currency": "CNY",
        "usd_to_local": "7.2",
        "overrides": [],
    })
    # 0.0005 USD * 7.2 = 0.0036 CNY — sub-cent in display currency
    label = format_cost_label(Decimal("0.0005"))
    assert label.startswith("~¥")
    assert "0.0000" not in label
    assert label != "¥0.00"


def test_env_path_override(tmp_path, monkeypatch):
    install_path = _write_config(tmp_path, {
        "display_currency": "EUR",
        "usd_to_local": "0.92",
        "overrides": [],
    })
    monkeypatch.setenv("HERMES_PRICING_LOCAL_FILE", install_path)
    reset_pricing_local_cache()
    assert format_cost_label(Decimal("1")) == "~€0.92"