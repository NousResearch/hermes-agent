"""``pricing_overrides:`` in config.yaml prices reports, and only reports."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent.empty_response_guard import DEFAULT_EMPTY_RETRY_BUDGET, empty_retry_budget, record_empty_attempt
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, get_pricing_entry
from hermes_constants import get_hermes_home

_CONFIG = """
providers:
  corp: {base_url: https://relay.example/v1, api_key: x}
  other: {base_url: https://other.example/v1, api_key: x}
pricing_overrides:
  - {provider: "custom:corp", model: relay-model}
  - {provider: "custom:corp", model: relay-model, input_per_million: .nan, output_per_million: 8}
  - {provider: "custom:corp", model: relay-model, input_per_million: 2, output_per_million: 8, cache_read_per_million: 0.5}
  - {provider: z-ai, model: glm-5.3-flash, input_per_million: 0.15, output_per_million: 0.5}
  - {provider: anthropic, model: claude-opus-5-5, input_per_million: 1, output_per_million: 1}
"""
_USAGE = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)


@pytest.fixture(autouse=True)
def _declared_rates(monkeypatch):
    (get_hermes_home() / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_a, **_k: {})


@pytest.mark.parametrize(("provider", "base_url", "model", "expected"), [
    # A named custom provider reaches pricing as plain "custom"; its endpoint tells which one it is.
    ("custom", "https://relay.example/v1/", "vendor/relay-model", Decimal("10.5")),
    ("custom", "https://other.example/v1", "relay-model", None),
    ("zai", "https://api.z.ai/api/paas/v4", "glm-5.3-flash", Decimal("0.80")),  # cached tokens at the input rate
    ("anthropic", "", "claude-opus-5-5", Decimal(3)),  # wins over the bundled price
])
def test_declared_rate_prices_the_route_it_names(provider, base_url, model, expected):
    cost = estimate_usage_cost(model, _USAGE, provider=provider, base_url=base_url)

    assert cost.amount_usd == expected
    assert (cost.source == "user_override") is (expected is not None)


def test_declared_rate_never_changes_what_a_request_does():
    route = {"provider": "custom", "base_url": "https://relay.example/v1"}
    agent = SimpleNamespace(model="relay-model", _empty_content_retries=0, **route)
    response = SimpleNamespace(usage={"prompt_tokens": 1_000_000, "completion_tokens": 0})
    assert estimate_usage_cost("relay-model", CanonicalUsage(input_tokens=1_000_000), **route).amount_usd == 2

    record_empty_attempt(agent, finish_reason="stop", response=response)

    assert empty_retry_budget(agent, response) == DEFAULT_EMPTY_RETRY_BUDGET
    assert get_pricing_entry("relay-model", **route) is None  # cache warming and the model picker read this
