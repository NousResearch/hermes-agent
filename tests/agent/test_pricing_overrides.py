"""``pricing_overrides:`` in config.yaml prices reports, and only reports."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcl
from agent.empty_response_guard import REDUCED_EMPTY_RETRY_BUDGET, empty_retry_budget
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost
from hermes_constants import get_hermes_home
from tests.agent.prompt_cache_lifecycle.test_budget_and_caps import _chat, _fire, _InertTimer, _respond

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


@pytest.mark.parametrize(("declared", "model_block", "own_url"), [
    ("corp", "{}", "https://relay.example/v1"),
    ("local", "{}", "http://local.lan:1234/v1"),
    # The endpoint of a local alias may be written only under ``model:``.
    ("ollama", "{provider: ollama, default: m1, base_url: 'http://ollama.lan:11434/v1'}", "http://ollama.lan:11434/v1"),
    ("vllm", "{provider: vllm, default: m1, base_url: 'http://gpu.lan:8000/v1/'}", "http://gpu.lan:8000/v1"),
    ("llamacpp", "{provider: llamacpp, default: m1, base_url: 'http://gpu.lan:8080/v1'}", "http://gpu.lan:8080/v1"),
    ("custom", "{}", None),
])
def test_only_the_word_custom_prices_every_custom_endpoint(declared, model_block, own_url):
    (get_hermes_home() / "config.yaml").write_text(f"""
model: {model_block}
providers:
  corp: {{base_url: https://relay.example/v1, api_key: x}}
  local: {{base_url: http://local.lan:1234/v1, api_key: x}}
  other: {{base_url: https://other.example/v1, api_key: x}}
pricing_overrides:
  - {{provider: {declared}, model: m1, input_per_million: 2, output_per_million: 8}}
""", encoding="utf-8")

    def cost(url):
        return estimate_usage_cost("m1", _USAGE, provider="custom", base_url=url).amount_usd

    assert cost(own_url or "https://relay.example/v1") == 12
    assert cost("https://other.example/v1") == (None if own_url else 12)


def _decisions(monkeypatch):
    """What the retry guard and one real keep-alive decide, and the dollars the session reports for it."""
    empty = SimpleNamespace(usage={"input_tokens": 1_000_000, "output_tokens": 0})
    retries = empty_retry_budget(_chat(model="claude-opus-4-7"), empty)

    agent = _chat(model="claude-opus-4-7")
    warmer = pcl.get_prompt_cache_warmer(agent)
    assert _respond(agent) is None
    run = warmer._run
    _fire(warmer)
    decided = (run.budget.spent_usd, run.budget.last_warm_usd, run.last_billed_usd, warmer._evaluate(run).action)

    # A route whose published price has no cache rate is never warmed.
    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_a, **_k: {
        "relay-model": {"pricing": {"prompt": "0.000005", "completion": "0.000025"}}})
    relay = _chat(model="relay-model", provider="custom", base_url="https://relay.example/v1")
    known = pcl.get_prompt_cache_warmer(relay)._cache_costs_known(100_000, 100)
    return (retries, decided, known), agent.session_estimated_cost_usd


@pytest.mark.parametrize("rate", [0, 0.01, 500])
def test_declared_rate_never_changes_what_a_request_does(monkeypatch, rate):
    monkeypatch.setattr(pcl.warmer.threading, "Timer", _InertTimer)
    monkeypatch.setattr(pcl.warmer.time, "time", lambda: 1000.0)
    config = get_hermes_home() / "config.yaml"
    config.write_text("{}", encoding="utf-8")
    published, published_cost = _decisions(monkeypatch)
    assert published[0] == REDUCED_EMPTY_RETRY_BUDGET and published[1][-1] == "warm" and published[2] is False

    config.write_text(f"""
providers:
  corp: {{base_url: https://relay.example/v1, api_key: x}}
pricing_overrides:
  - {{provider: anthropic, model: claude-opus-4-7, input_per_million: {rate}, output_per_million: {rate}}}
  - {{provider: "custom:corp", model: relay-model, input_per_million: {rate}, output_per_million: {rate}}}
""", encoding="utf-8")
    declared, declared_cost = _decisions(monkeypatch)

    assert declared == published
    assert declared_cost == pytest.approx(120_001 * rate / 1_000_000)  # reports still use the declared rate
    assert declared_cost != published_cost
