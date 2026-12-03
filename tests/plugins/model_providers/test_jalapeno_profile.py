"""Unit tests for the Jalapeno Cloud provider profile.

Jalapeno is OpenAI-compatible but toggles thinking via
``extra_body.chat_template_kwargs.thinking`` (bool), not ``reasoning_effort``.
These tests pin that wire shape so Hermes reasoning on/off stays correct
without a live call.

Contract sources: Jalapeno Dify plugin ``_prepare_model_parameters``,
models.dev ``providers/jalapeno/provider.toml``, OpenClaw
``applyJalapenoThinking``.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def jalapeno_profile():
    import model_tools  # triggers provider plugin discovery
    import providers

    profile = providers.get_provider_profile("jalapeno")
    assert profile is not None, "jalapeno provider profile must be registered"
    return profile


class TestJalapenoRegistration:
    def test_canonical_name_and_base_url(self, jalapeno_profile):
        assert jalapeno_profile.name == "jalapeno"
        assert jalapeno_profile.base_url == "https://api.jalapeno-cloud.ai/v1"
        assert jalapeno_profile.auth_type == "api_key"

    def test_env_vars_prefer_models_dev_key(self, jalapeno_profile):
        assert jalapeno_profile.env_vars[0] == "JALAPENO_API_KEY"
        assert "JALAPENO_BASE_URL" in jalapeno_profile.env_vars

    def test_aliases_resolve(self):
        import model_tools
        import providers

        canonical = providers.get_provider_profile("jalapeno")
        assert canonical is not None
        for alias in ("jalapenocloud", "jalapeno-cloud"):
            assert providers.get_provider_profile(alias) is canonical


class TestJalapenoThinkingWireShape:
    """``build_api_kwargs_extras`` maps Hermes reasoning onto Jalapeno's toggle."""

    def test_unset_reasoning_enables_thinking(self, jalapeno_profile):
        extra_body, top_level = jalapeno_profile.build_api_kwargs_extras(
            reasoning_config=None, model="GLM-5.2"
        )
        assert extra_body == {"chat_template_kwargs": {"thinking": True}}
        assert top_level == {}

    def test_enabled_true_sends_thinking_true(self, jalapeno_profile):
        extra_body, top_level = jalapeno_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            model="DeepSeek-V4-Pro",
        )
        assert extra_body == {"chat_template_kwargs": {"thinking": True}}
        assert "reasoning_effort" not in top_level
        assert top_level == {}

    def test_enabled_false_sends_thinking_false(self, jalapeno_profile):
        extra_body, top_level = jalapeno_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model="Kimi-K3"
        )
        assert extra_body == {"chat_template_kwargs": {"thinking": False}}
        assert top_level == {}

    @pytest.mark.parametrize(
        "reasoning_config",
        [
            {"effort": "none"},
            {"effort": "false"},
            {"effort": "disabled"},
            {"effort": "NONE"},
            {"enabled": True, "effort": "none"},
        ],
    )
    def test_effort_none_forms_disable_thinking(self, jalapeno_profile, reasoning_config):
        extra_body, top_level = jalapeno_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config, model="MiniMax-M3"
        )
        assert extra_body == {"chat_template_kwargs": {"thinking": False}}
        assert top_level == {}

    def test_never_emits_reasoning_effort(self, jalapeno_profile):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            _, top_level = jalapeno_profile.build_api_kwargs_extras(
                reasoning_config={"enabled": True, "effort": effort},
                model="Qwen3.5-27B",
            )
            assert top_level == {}
