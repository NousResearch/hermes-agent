"""Focused tests for GMI Cloud first-class provider wiring."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli.models import (
    provider_model_ids,
)
from agent.auxiliary_client import resolve_provider_client
from agent.model_metadata import get_model_context_length


@pytest.fixture(autouse=True)
def _clear_provider_env(monkeypatch):
    for key in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GLM_API_KEY",
        "KIMI_API_KEY",
        "MINIMAX_API_KEY",
        "GMI_API_KEY",
        "GMI_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)


class TestGmiModelCatalog:

    def test_provider_model_ids_prefers_live_api(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.auth.resolve_api_key_provider_credentials",
            lambda provider_id: {
                "provider": provider_id,
                "api_key": "gmi-live-key",
                "base_url": "https://api.gmi-serving.com/v1",
                "source": "GMI_API_KEY",
            },
        )
        monkeypatch.setattr(
            "hermes_cli.models.fetch_api_models",
            lambda api_key, base_url: [
                "openai/gpt-5.4-mini",
                "zai-org/GLM-5.1-FP8",
            ],
        )

        assert provider_model_ids("gmi") == [
            "openai/gpt-5.4-mini",
            "zai-org/GLM-5.1-FP8",
        ]


class TestGmiModelMetadata:


    def test_known_gmi_endpoint_still_uses_endpoint_metadata(self):
        with patch(
            "agent.model_metadata.get_cached_context_length",
            return_value=None,
        ), patch(
            "agent.model_metadata.fetch_endpoint_model_metadata",
            return_value={"anthropic/claude-opus-4.6": {"context_length": 409600}},
        ), patch(
            "agent.models_dev.lookup_models_dev_context",
            return_value=None,
        ), patch(
            "agent.model_metadata.fetch_model_metadata",
            return_value={},
        ):
            result = get_model_context_length(
                "anthropic/claude-opus-4.6",
                base_url="https://api.gmi-serving.com/v1",
                api_key="gmi-test-key",
                provider="custom",
            )

        assert result == 409600


# GMI Cloud's models.dev entry (provider id "gmicloud"), trimmed to the fields Hermes reads.
_GMICLOUD_MODELS_DEV = {
    "gmicloud": {
        "id": "gmicloud",
        "name": "GMI Cloud",
        "api": "https://api.gmi-serving.com/v1",
        "models": {
            "anthropic/claude-sonnet-4.6": {
                "id": "anthropic/claude-sonnet-4.6",
                "name": "Claude Sonnet 4.6",
                "family": "claude-sonnet",
                "attachment": True,
                "reasoning": True,
                "tool_call": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 409600, "output": 128000},
            },
        },
    },
}


class TestGmiModelsDevCatalog:
    """GMI is keyed "gmicloud" on models.dev, so the profile must declare that id."""

    def test_capabilities_come_from_the_gmicloud_entry(self):
        from agent.models_dev import get_model_capabilities, lookup_models_dev_context

        with patch("agent.models_dev.fetch_models_dev", return_value=_GMICLOUD_MODELS_DEV):
            caps = get_model_capabilities("gmi", "anthropic/claude-sonnet-4.6")
            context = lookup_models_dev_context("gmi", "anthropic/claude-sonnet-4.6")

        assert caps is not None
        assert caps.supports_vision is True
        assert caps.supports_reasoning is True
        assert caps.max_output_tokens == 128000
        assert context == 409600

    def test_endpoint_miss_falls_back_to_models_dev_context(self):
        with patch(
            "agent.model_metadata.get_cached_context_length",
            return_value=None,
        ), patch(
            "agent.model_metadata.fetch_endpoint_model_metadata",
            return_value={},
        ), patch(
            "agent.model_metadata.fetch_model_metadata",
            return_value={},
        ), patch(
            "agent.models_dev.fetch_models_dev",
            return_value=_GMICLOUD_MODELS_DEV,
        ):
            result = get_model_context_length(
                "anthropic/claude-sonnet-4.6",
                base_url="https://api.gmi-serving.com/v1",
                api_key="gmi-test-key",
                provider="gmi",
            )

        assert result == 409600

    def test_vision_model_receives_images_natively(self):
        from agent.image_routing import decide_image_input_mode

        with patch("agent.models_dev.fetch_models_dev", return_value=_GMICLOUD_MODELS_DEV):
            mode = decide_image_input_mode("gmi", "anthropic/claude-sonnet-4.6", {})

        assert mode == "native"


class TestGmiAuxiliary:
    def test_resolve_provider_client_uses_gmi_aux_default(self, monkeypatch):
        monkeypatch.setenv("GMI_API_KEY", "gmi-test-key")

        with patch("agent.auxiliary_client.OpenAI") as mock_openai:
            mock_openai.return_value = object()
            client, model = resolve_provider_client("gmi")

        assert client is not None
        assert model
        assert mock_openai.call_args.kwargs["api_key"] == "gmi-test-key"
        assert mock_openai.call_args.kwargs["base_url"] == "https://api.gmi-serving.com/v1"
        # GMI profile declares default_headers with a HermesAgent User-Agent
        # for traffic attribution. The generic profile-fallback branch in
        # resolve_provider_client should carry it through to the OpenAI client.
        headers = mock_openai.call_args.kwargs.get("default_headers", {})
        assert headers.get("User-Agent", "").startswith("HermesAgent/")
