from decimal import Decimal

import pytest

from agent.models_dev import ModelInfo
from agent.usage_pricing import PricingEntry
from hermes_cli.model_cost_guard import expensive_model_warning


def test_no_warning_when_known_prices_are_at_threshold():
    info = ModelInfo(
        id="edge/model",
        name="edge/model",
        family="",
        provider_id="anthropic",
        cost_input=20.0,
        cost_output=100.0,
    )

    assert expensive_model_warning("edge/model", provider="anthropic", model_info=info) is None


def test_warns_when_models_dev_input_price_exceeds_threshold():
    info = ModelInfo(
        id="expensive/input",
        name="expensive/input",
        family="",
        provider_id="anthropic",
        cost_input=20.01,
        cost_output=1.0,
    )

    warning = expensive_model_warning(
        "expensive/input",
        provider="anthropic",
        model_info=info,
    )

    assert warning is not None
    assert warning.input_cost_per_million == Decimal("20.01")


@pytest.mark.parametrize("provider", ["custom", "custom:routerai", "routerai"])
def test_skips_foreign_models_dev_pricing_for_custom_or_unknown_providers(provider):
    # NOTE: deliberately NOT openai/gpt-5.5-pro — that id carries an
    # unconditional known-confusion warning (GPT55_PRO_OPENROUTER_ID) that is
    # id-keyed and independent of pricing trust, so it would mask what this
    # test asserts (foreign models.dev pricing being distrusted).
    info = ModelInfo(
        id="vendor/priced-model",
        name="vendor/priced-model",
        family="",
        provider_id="openrouter",
        cost_input=25.0,
        cost_output=125.0,
    )

    assert (
        expensive_model_warning(
            "vendor/priced-model",
            provider=provider,
            model_info=info,
        )
        is None
    )


def test_skips_untrusted_provider_pricing_lookup_for_custom_provider(monkeypatch):
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_args, **_kwargs: None)
    pricing_calls = []

    def fake_get_pricing_entry(*_args, **_kwargs):
        pricing_calls.append(_args)
        return PricingEntry(
            input_cost_per_million=Decimal(25),
            output_cost_per_million=Decimal(125),
            source="provider_models_api",
        )

    monkeypatch.setattr("agent.usage_pricing.get_pricing_entry", fake_get_pricing_entry)

    warning = expensive_model_warning(
        "vendor/priced-model",
        provider="custom:routerai",
        base_url="https://routerai.example/v1",
    )

    assert warning is None
    assert pricing_calls == []


def test_known_confusing_model_still_warns_on_custom_provider():
    """The gpt-5.5-pro confusion nudge is id-keyed, not pricing-keyed: it must
    survive the custom-provider pricing distrust (54cc39aa15 x 83d373aae6)."""
    warning = expensive_model_warning(
        "openai/gpt-5.5-pro",
        provider="custom:routerai",
        base_url="https://routerai.example/v1",
    )

    assert warning is not None
    assert "did you mean to select openai/gpt-5.5?" in warning.message


def test_warns_when_pricing_entry_output_price_exceeds_threshold(monkeypatch):
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "agent.usage_pricing.get_pricing_entry",
        lambda *_args, **_kwargs: PricingEntry(
            input_cost_per_million=Decimal("1.00"),
            output_cost_per_million=Decimal("100.01"),
            source="provider_models_api",
        ),
    )

    warning = expensive_model_warning("provider/expensive-output", provider="openrouter")

    assert warning is not None
    assert warning.output_cost_per_million == Decimal("100.01")
    assert "$100.01/M" in warning.message




def test_openai_gpt55_pro_warns_even_without_pricing(monkeypatch):
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("agent.usage_pricing.get_pricing_entry", lambda *_args, **_kwargs: None)

    warning = expensive_model_warning("openai/gpt-5.5-pro", provider="openai-codex")

    assert warning is not None
    assert warning.input_cost_per_million is None
    assert warning.output_cost_per_million is None
    assert "did you mean to select openai/gpt-5.5?" in warning.message


def test_openai_gpt55_pro_warns_for_nous_portal_pricing(monkeypatch):
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "agent.usage_pricing.fetch_endpoint_model_metadata",
        lambda base_url, api_key="": {
            "openai/gpt-5.5-pro": {
                "pricing": {
                    "prompt": "0.000025",
                    "completion": "0.000125",
                }
            }
        },
    )

    warning = expensive_model_warning("openai/gpt-5.5-pro", provider="nous")

    assert warning is not None
    assert warning.input_cost_per_million == Decimal("25.000000")
    assert warning.output_cost_per_million == Decimal("125.000000")
    assert "did you mean to select openai/gpt-5.5?" in warning.message


@pytest.mark.parametrize("provider,models_dev_provider,base_url", [
    ("google-ai-ultra", "google", "https://generativelanguage.googleapis.com/v1beta"),
    ("google-account", "google", "https://generativelanguage.googleapis.com/v1beta"),
    ("solstice", "google", "https://generativelanguage.googleapis.com/v1beta"),
    ("solstice-oauth", "google", "https://generativelanguage.googleapis.com/v1beta"),
    ("openai-codex", "openai", "https://chatgpt.com/backend-api/codex"),
])
def test_subscription_included_routes_skip_pay_per_token_expensive_model_warning(
    monkeypatch, provider, models_dev_provider, base_url
):
    info = ModelInfo(
        id="expensive/subscription-model",
        name="expensive/subscription-model",
        family="",
        provider_id=models_dev_provider,
        cost_input=50.0,
        cost_output=200.0,
    )
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_args, **_kwargs: info)

    assert (
        expensive_model_warning(
            "expensive/subscription-model",
            provider=provider,
            base_url=base_url,
            model_info=info,
        )
        is None
    )


def test_pay_per_token_gemini_still_warns_and_codex_keeps_gpt55_pro_confusion_warning(monkeypatch):
    info = ModelInfo(
        id="expensive/gemini-model",
        name="expensive/gemini-model",
        family="",
        provider_id="google",
        cost_input=50.0,
        cost_output=200.0,
    )
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_args, **_kwargs: info)

    # Positive control: pay-per-token Gemini on the same host still triggers the cost warning.
    gemini_warning = expensive_model_warning(
        "expensive/gemini-model",
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model_info=info,
    )
    assert gemini_warning is not None
    assert gemini_warning.input_cost_per_million == Decimal(50)

    # Subscription-included routes still emit id-keyed confusion warnings (openai/gpt-5.5-pro).
    codex_confusion = expensive_model_warning(
        "openai/gpt-5.5-pro",
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
    )
    assert codex_confusion is not None
    assert "did you mean to select openai/gpt-5.5?" in codex_confusion.message
