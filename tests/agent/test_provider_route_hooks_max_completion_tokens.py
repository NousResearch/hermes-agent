"""Targeted tests for ``agent.provider_route_hooks.model_forces_max_completion_tokens``.

This helper decides whether a given model name requires the newer
``max_completion_tokens`` kwarg (rather than the legacy ``max_tokens``) on
``/v1/chat/completions``. It protects against the 400 ``unsupported_parameter``
error seen when third-party OpenAI-compatible endpoints serve gpt-4o / 4.1 /
5.x / o-series models by name and the caller only checks the URL host.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.auxiliary_client import OMIT_TEMPERATURE, _fixed_temperature_for_model
from agent.chat_completion_helpers import _fallback_api_mode_resolved
from agent.provider_route_hooks import model_forces_max_completion_tokens
from hermes_cli.models import azure_foundry_model_api_mode


# ─── Positive cases: families that require max_completion_tokens ────────────


class TestPositiveCases:




    def test_o1(self):
        assert model_forces_max_completion_tokens("o1") is True




# ─── Negative cases: older or non-OpenAI families still use max_tokens ──────


class TestNegativeCases:
    def test_gpt_3_5_turbo(self):
        assert model_forces_max_completion_tokens("gpt-3.5-turbo") is False

    def test_gpt_4(self):
        # Classic gpt-4 (non-omni) still uses max_tokens on chat completions.
        assert model_forces_max_completion_tokens("gpt-4") is False






# ─── Edge cases ─────────────────────────────────────────────────────────────


class TestEdgeCases:

    def test_none(self):
        assert model_forces_max_completion_tokens(None) is False  # type: ignore[arg-type]




    def test_vendor_prefix_stripped(self):
        # OpenRouter-style "vendor/model" names should match the tail.
        assert model_forces_max_completion_tokens("openai/gpt-5.4") is True
        assert model_forces_max_completion_tokens("openai/gpt-4o-mini") is True
        assert model_forces_max_completion_tokens("openai/o3-mini") is True



    def test_gpt_5_substring_in_middle_not_matched(self):
        # Only a prefix should match — "local-gpt-5-clone" is a different model.
        assert model_forces_max_completion_tokens("local-gpt-5-clone") is False


@pytest.mark.parametrize("model, gpt6", [
    ("gpt-6", True), ("gpt-6-luna", True), ("openai/gpt-6.1-sol-1", True), ("gpt-6_prod", True), ("gpt-6:prod", True),
    ("gpt-6o", False), ("gpt-6clone", False), ("gpt-60", False), ("my-gpt-6", False),
])
def test_token_field_temperature_and_azure_route_agree_on_what_gpt6_is(model, gpt6):
    """GPT-6 refuses ``max_tokens`` and a chosen ``temperature``, and Azure serves it on Responses only. A custom
    model whose name merely begins the same way keeps its own request shape."""
    assert model_forces_max_completion_tokens(model) is gpt6
    assert (_fixed_temperature_for_model(model) is OMIT_TEMPERATURE) is gpt6
    assert (azure_foundry_model_api_mode(model) == "codex_responses") is gpt6
    agent = SimpleNamespace(_is_azure_openai_url=lambda url: True)
    fallback = _fallback_api_mode_resolved(agent, "azure-foundry", model, "https://acme.openai.azure.com/openai/v1")
    assert (fallback == "codex_responses") is gpt6


@pytest.mark.parametrize("model", ["o3_prod", "gpt-5_prod", "gpt-4o:free", "gpt-55"])
def test_older_families_keep_every_name_they_matched(model):
    assert model_forces_max_completion_tokens(model) is True
