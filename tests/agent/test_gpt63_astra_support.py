"""First-party Astra 6.3 contracts when the external model registry has not caught up."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from run_agent import AIAgent


def test_cold_registry_preserves_astra_input_and_output_budgets(monkeypatch):
    from agent import models_dev

    monkeypatch.setattr(models_dev, "fetch_models_dev", lambda *a, **k: {})
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **k: SimpleNamespace())
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda *a, **k: [])

    info = models_dev.get_model_info("openai", "gpt-6.3-astra")
    assert info is not None
    assert (info.context_window, info.max_input, info.max_output) == (1_050_000, 922_000, 128_000)
    assert info.supports_vision() and info.tool_call and info.reasoning
    assert "audio" in info.input_modalities

    agent = AIAgent(model="gpt-6.3-astra", provider="openai", api_key="test-key",
                    base_url="https://api.openai.com/v1", quiet_mode=True, skip_memory=True,
                    max_iterations=2)
    assert agent.api_mode == "codex_responses"
    assert agent.context_compressor.context_length == info.context_window


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "openai/gpt-6.3-astra-900k"])
def test_responses_preserves_astra_max_and_never_sends_disabled_reasoning(model):
    from agent.transports.codex import ResponsesApiTransport
    from hermes_cli.model_normalize import normalize_model_for_provider
    from hermes_cli.models import resolve_fast_mode_overrides

    normalized = normalize_model_for_provider(model, "openai-codex")
    tool = {"type": "function", "function": {"name": "lookup", "description": "Look up a value",
            "parameters": {"type": "object", "properties": {}}}}
    transport = ResponsesApiTransport()
    for provider, base in (("openai", "https://api.openai.com/v1"),
                           ("openai", "https://us.api.openai.com/v1"),
                           ("openai", "https://eu.api.openai.com/v1"),
                           ("openai-codex", "https://chatgpt.com/backend-api/codex")):
        for effort, expected in (("none", "low"), ("minimal", "low"), ("max", "max"), ("ultra", "max")):
            kwargs = transport.build_kwargs(
                model=normalized, messages=[{"role": "user", "content": "Hi"}], tools=[tool],
                provider=provider, base_url=base, is_codex_backend=provider == "openai-codex",
                reasoning_config={"effort": effort},
            )
            wire = transport.preflight_kwargs(kwargs)
            assert wire["model"] == "gpt-6.3-astra"
            assert wire["reasoning"]["effort"] == expected
            assert wire["tools"][0]["name"] == "lookup"
        if "eu." not in base:
            assert resolve_fast_mode_overrides(model, provider=provider, base_url=base) == {"service_tier": "priority"}
        assert resolve_fast_mode_overrides(model, provider=provider, base_url=base, tier="ultrafast") is None


@pytest.mark.parametrize("prompt", [272_000, 272_001])
def test_astra_bills_the_whole_context_tier_and_the_served_speed(monkeypatch, prompt):
    from agent import models_dev, usage_pricing as pricing

    monkeypatch.setattr(models_dev, "fetch_models_dev", lambda *a, **k: {})
    usage = pricing.CanonicalUsage(input_tokens=prompt - 1500, cache_read_tokens=1000,
                                   cache_write_tokens=500, output_tokens=2000)
    input_rate, read_rate, write_rate, output_rate = (
        (Decimal(8), Decimal("0.40"), Decimal(10), Decimal(40)) if prompt == 272_000 else
        (Decimal(16), Decimal("0.80"), Decimal(20), Decimal(60)))
    expected = (Decimal(prompt - 1500) * input_rate + 1000 * read_rate
                + 500 * write_rate + 2000 * output_rate) / 1_000_000

    for model in ("gpt-6.3-astra", "openai/gpt-6.3-astra-900k"):
        standard = pricing.estimate_usage_cost(model, usage, provider="openai-api")
        assert standard.status == "estimated" and standard.amount_usd == expected
        for tier in ("fast", "priority"):
            served = pricing.with_served_service_tier(usage, SimpleNamespace(service_tier=tier))
            assert pricing.estimate_usage_cost(model, served, provider="openai-api").amount_usd == expected * 2
        ultra = pricing.with_served_service_tier(usage, SimpleNamespace(service_tier="ultrafast"))
        assert pricing.estimate_usage_cost(model, ultra, provider="openai-api").status == "unknown"
        assert pricing.estimate_usage_cost(model, usage, provider="openai-codex").status == "included"
