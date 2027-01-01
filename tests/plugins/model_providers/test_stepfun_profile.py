"""Unit tests for the StepFun provider profile's reasoning_effort wiring.

Step-3.7-flash (the documented reasoning-capable StepFun family) takes top-level
``reasoning_effort`` (low/medium/high) on the Chat Completions path. The profile
forwards an explicit Hermes reasoning setting there, leaves an unset effort unset
(no invented default), and leaves every other StepFun model family untouched.

These tests pin the profile's wire-shape contract so StepFun requests stay
correctly shaped without going live.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


@pytest.fixture
def stepfun_profile():
    """Resolve the registered StepFun profile.

    Going through ``providers.get_provider_profile`` keeps the test honest —
    if someone later replaces the registered class with a plain
    ``ProviderProfile``, every assertion below collapses.
    """
    # ``model_tools`` triggers plugin discovery on import, which is what
    # registers the StepFun profile in the global provider registry.
    import model_tools
    import providers

    profile = providers.get_provider_profile("stepfun")
    assert profile is not None, "stepfun provider profile must be registered"
    return profile


class TestStepFunReasoningWireShape:
    """``build_api_kwargs_extras`` produces StepFun's exact wire format."""

    def test_unset_effort_sends_nothing(self, stepfun_profile):
        """``reasoning_config=None`` sends nothing: no effort is invented."""
        extra_body, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config=None, model="step-3.7-flash"
        )
        assert extra_body == {}
        assert top_level == {}

    def test_37_flash_explicit_high_effort(self, stepfun_profile):
        extra_body, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            model="step-3.7-flash",
        )
        assert extra_body == {}
        assert top_level == {"reasoning_effort": "high"}

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_standard_efforts_pass_through(self, stepfun_profile, effort):
        _, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            model="step-3.7-flash",
        )
        assert top_level == {"reasoning_effort": effort}

    @pytest.mark.parametrize("effort", ["xhigh", "max", "MAX", "  Max  "])
    def test_xhigh_and_max_normalize_to_high(self, stepfun_profile, effort):
        _, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            model="step-3.7-flash",
        )
        assert top_level == {"reasoning_effort": "high"}

    def test_explicitly_disabled_omits_effort(self, stepfun_profile):
        """``reasoning_config.enabled=False`` → omit reasoning_effort entirely.

        StepFun will then use its server default (low for flash-tier models).
        We deliberately do not send a "disabled" marker.
        """
        extra_body, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model="step-3.7-flash"
        )
        assert extra_body == {}
        assert top_level == {}

    def test_effort_none_omits_effort(self, stepfun_profile):
        _, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "none"},
            model="step-3.7-flash",
        )
        assert top_level == {}

    def test_disabled_ignores_effort_field(self, stepfun_profile):
        """Effort silently dropped when reasoning is turned off."""
        _, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False, "effort": "high"},
            model="step-3.7-flash",
        )
        assert top_level == {}

    def test_unknown_effort_is_not_forwarded(self, stepfun_profile):
        """An unrecognized effort never reaches the wire as an invalid level."""
        _, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "garbage"},
            model="step-3.7-flash",
        )
        assert top_level == {}

    def test_empty_effort_is_treated_as_unset(self, stepfun_profile):
        _, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": ""},
            model="step-3.7-flash",
        )
        assert top_level == {}


class TestStepFunModelGating:
    """Only the documented step-3.7 family gets the parameter; every other model stays clean."""

    @pytest.mark.parametrize(
        "model",
        [
            "step-3.7-flash",
            "step-3.7-flash-something",
            "stepfun/step-3.7-flash",
            "STEP-3.7-FLASH",  # case-insensitive
            "step-3.7",
        ],
    )
    def test_documented_family_models_emit_effort(self, stepfun_profile, model):
        extra_body, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        )
        assert extra_body == {}
        assert top_level == {"reasoning_effort": "high"}

    @pytest.mark.parametrize(
        "model",
        [
            "step-3.5-flash",
            "step-3.5-flash-2603",
            "step-3.5-flash-something",
            "",
            None,
            "step-3-unknown",
            "some-other-model",
            "some-reasoning-model",  # a name carrying "reasoning" is not a wire contract
            "step-13.7-flash",       # bare-substring over-match guard
            "step-3.70-flash",       # family token must end at a boundary
        ],
    )
    def test_non_reasoning_models_emit_nothing(self, stepfun_profile, model):
        extra_body, top_level = stepfun_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        )
        assert extra_body == {}
        assert top_level == {}


class TestStepFunUnsetMainLoopEffort:
    """An unset main-loop effort keeps the server default; the profile invents none."""

    def test_unset_main_loop_effort_stays_unset(self, tmp_path, monkeypatch):
        import model_tools  # provider discovery
        from agent.reasoning_params import unset_reasoning_default

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        agent = SimpleNamespace(
            api_mode="chat_completions",
            provider="stepfun",
            model="step-3.7-flash",
            _ollama_num_ctx=None,
        )
        assert unset_reasoning_default(agent) is None

    def test_non_reasoning_model_gets_no_default(self, tmp_path, monkeypatch):
        import model_tools  # provider discovery
        from agent.reasoning_params import unset_reasoning_default

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        agent = SimpleNamespace(
            api_mode="chat_completions",
            provider="stepfun",
            model="step-3.5-flash",
            _ollama_num_ctx=None,
        )
        assert unset_reasoning_default(agent) is None


class TestStepFunAuxDefault:
    """Auxiliary routing keeps the existing curated model."""

    def test_default_aux_model_is_unchanged(self, stepfun_profile):
        assert stepfun_profile.default_aux_model == "step-3.5-flash"


class TestStepFunFullKwargsIntegration:
    """End-to-end: the transport produces correct top-level reasoning_effort."""

    def test_full_kwargs_include_reasoning_effort(self, stepfun_profile):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="step-3.7-flash",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=stepfun_profile,
            reasoning_config={"enabled": True, "effort": "high"},
            base_url="https://api.stepfun.ai/step_plan/v1",
            provider_name="stepfun",
        )
        assert kwargs["model"] == "step-3.7-flash"
        assert kwargs["reasoning_effort"] == "high"
        # No extra_body.reasoning pollution for StepFun
        assert "reasoning" not in kwargs.get("extra_body", {})

    def test_full_kwargs_omit_effort_when_unset(self, stepfun_profile):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="step-3.7-flash",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=stepfun_profile,
            reasoning_config=None,
            base_url="https://api.stepfun.ai/step_plan/v1",
            provider_name="stepfun",
        )
        assert "reasoning_effort" not in kwargs

    def test_full_kwargs_omit_effort_for_legacy_model(self, stepfun_profile):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="step-3.5-flash",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=stepfun_profile,
            reasoning_config={"enabled": True, "effort": "high"},
            base_url="https://api.stepfun.ai/step_plan/v1",
            provider_name="stepfun",
        )
        assert "reasoning_effort" not in kwargs
