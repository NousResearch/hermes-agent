"""Negative catalog rates are "pricing varies" sentinels, never prices."""

from decimal import Decimal
from types import MappingProxyType, SimpleNamespace

import pytest

from agent import usage_pricing
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost

_USAGE = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)


def _cost(monkeypatch, pricing):
    monkeypatch.setattr(usage_pricing, "fetch_model_metadata", lambda *a, **k: {"openrouter/auto": {"pricing": pricing}})
    return estimate_usage_cost("openrouter/auto", _USAGE, provider="openrouter", base_url="https://openrouter.ai/api/v1")


def test_variable_price_sentinel_is_unknown_not_negative(monkeypatch):
    # OpenRouter's live catalog entry for its auto router.
    result = _cost(monkeypatch, {"prompt": "-1", "completion": "-1"})
    assert result.amount_usd is None or result.amount_usd >= 0
    assert result.status == "unknown"


@pytest.mark.parametrize("pricing,expected", [
    ({"prompt": "-1", "completion": "0.000002"}, None),  # one side unknown -> the total is unknown, never under-counted
    ({"prompt": "0", "completion": "0"}, Decimal(0)),  # free models keep their zero price
    (MappingProxyType({"prompt": "0.000001", "completion": "0.000002"}), Decimal(3)),  # any read-only mapping is a price
])
def test_mixed_and_zero_rates(monkeypatch, pricing, expected):
    result = _cost(monkeypatch, pricing)
    assert result.amount_usd == expected


@pytest.mark.parametrize("pricing", [
    {"prompt": "0.000001", "completion": "0.000002", "request": "-1"},  # unknown fee, not "no fee"
    {"prompt": "NaN", "completion": "0.000002"},
    {"prompt": "0.000001", "completion": "Infinity"},
])
def test_sentinel_request_fee_and_non_finite_rates_are_unknown(monkeypatch, pricing):
    result = _cost(monkeypatch, pricing)
    assert (result.status, result.amount_usd) == ("unknown", None)


@pytest.mark.parametrize("pricing", ["unavailable", ["0.000001"], 1])
def test_non_mapping_pricing_is_unknown_not_a_crash(monkeypatch, pricing):
    # A catalog entry whose ``pricing`` is not an object is cached verbatim; it means no usable price.
    result = _cost(monkeypatch, pricing)
    assert (result.status, result.amount_usd) == ("unknown", None)


def test_overflowing_price_books_the_codex_app_server_call_at_unknown_cost(monkeypatch):
    # "1e999999" parses as a finite Decimal but overflows once scaled per million; the app-server
    # recorder shares the chat recorder's guard, so the call is still counted and queued.
    from unittest.mock import MagicMock

    from agent.codex_runtime import _record_codex_app_server_usage

    monkeypatch.setattr(usage_pricing, "fetch_model_metadata",
                        lambda *a, **k: {"vendor/new": {"pricing": {"prompt": "1e999999", "completion": "0"}}})
    counters = dict.fromkeys(("api_calls", "prompt_tokens", "completion_tokens", "total_tokens", "input_tokens",
                              "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"), 0)
    agent = SimpleNamespace(**{f"session_{k}": v for k, v in counters.items()}, session_estimated_cost_usd=0,
                            model="vendor/new", provider="openrouter", base_url="https://openrouter.ai/api/v1",
                            context_compressor=None, _session_db=MagicMock(), _session_db_created=True,
                            session_id="s1", persistence=None)
    result = _record_codex_app_server_usage(agent, SimpleNamespace(
        token_usage_last={"inputTokens": 100, "outputTokens": 30, "totalTokens": 130}, model_context_window=None))
    (_sid,), queued = agent._session_db.queue_token_counts.call_args
    assert (result["cost_status"], result["estimated_cost_usd"], agent.session_total_tokens) == ("unknown", None, 130)
    assert (queued["cost_status"], queued["estimated_cost_usd"], queued["api_call_count"]) == ("unknown", None, 1)
