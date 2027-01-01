"""Unit tests for the Xiaomi MiMo provider profile's thinking-mode wiring.

MiMo V2.6 thinking is a single switch: Chat Completions documents only
``extra_body.thinking.type`` ``enabled`` | ``disabled`` (default on). Graded
``reasoning_effort`` is not part of that contract, and MiMo-Code treats the
family as toggle-only (no ``/variants``). Without this profile, every Hermes
effort level and ``/reasoning none`` was a silent no-op on the direct Xiaomi
route (#27325).

These tests pin the profile's wire-shape contract so Xiaomi requests stay
correctly shaped without going live.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def xiaomi_profile():
    """Resolve the registered Xiaomi profile through the real discovery path."""
    # ``model_tools`` triggers plugin discovery on import, which is what
    # registers the Xiaomi profile in the global provider registry.
    import model_tools
    import providers

    profile = providers.get_provider_profile("xiaomi")
    assert profile is not None, "xiaomi provider profile must be registered"
    return profile


def _assert_toggle(xiaomi_profile, reasoning_config, *, model="mimo-v2.6-pro", kind):
    extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
        reasoning_config=reasoning_config, supports_reasoning=False, model=model,
    )
    assert extra_body == {"thinking": {"type": kind}}
    assert top_level == {}
    assert "reasoning_effort" not in extra_body
    assert "reasoning_effort" not in top_level


class TestXiaomiThinkingWireShape:
    """``build_api_kwargs_extras`` produces MiMo's documented on/off wire format."""

    @pytest.mark.parametrize(
        "reasoning_config",
        [
            {"enabled": False},
            {"enabled": True, "effort": "none"},
            {"enabled": True, "effort": "disabled"},
            {"effort": "none"},
            {"effort": "false"},
            {"effort": "disabled"},
            {"effort": "NONE"},
            {"enabled": False, "effort": "high"},
        ],
    )
    def test_off_spellings_send_disabled(self, xiaomi_profile, reasoning_config):
        """UI/CLI ``none`` can arrive as ``{effort: "none"}`` without ``enabled: False``.

        Off wins when both ``enabled: False`` and an effort ride along.
        """
        _assert_toggle(xiaomi_profile, reasoning_config, kind="disabled")

    @pytest.mark.parametrize(
        "effort",
        ["low", "medium", "high", "minimal", "xhigh", "max", "ultra"],
    )
    def test_any_level_sends_enabled_without_reasoning_effort(self, xiaomi_profile, effort):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            supports_reasoning=False,
            model="mimo-v2.6-pro",
        )
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    def test_enabled_without_effort_sends_enabled(self, xiaomi_profile):
        _assert_toggle(xiaomi_profile, {"enabled": True}, kind="enabled")

    def test_unknown_effort_still_enables_thinking(self, xiaomi_profile):
        _assert_toggle(
            xiaomi_profile, {"enabled": True, "effort": "future-tier"}, kind="enabled",
        )

    def test_unset_omits_thinking(self, xiaomi_profile):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config=None, supports_reasoning=False, model="mimo-v2.6-pro",
        )
        assert extra_body == {}
        assert top_level == {}


class TestXiaomiModelGating:
    """V2.6 family gets the toggle; retired / unknown ids stay field-free."""

    @pytest.mark.parametrize(
        "model",
        [
            "mimo-v2.6-pro",
            "mimo-v2.6-flash",
            "mimo-v2.6-pro-ultraspeed",
            "MIMO-V2.6-PRO",
            "xiaomi/mimo-v2.6-flash",
            "mimo-v2.6-pro-2026-12-01",
        ],
    )
    def test_v26_models_emit_the_toggle(self, xiaomi_profile, model):
        _assert_toggle(
            xiaomi_profile,
            {"enabled": True, "effort": "high"},
            model=model,
            kind="enabled",
        )

    @pytest.mark.parametrize(
        "model",
        ["mimo-v2.5-pro", "mimo-v2.5", "mimo-v2-pro", "mimo-v2-omni", "", None],
    )
    def test_retired_models_get_no_reasoning_fields(self, xiaomi_profile, model):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            supports_reasoning=False,
            model=model,
        )
        assert extra_body == {}
        assert top_level == {}


class TestXiaomiFullKwargsIntegration:
    """End-to-end: the transport's full kwargs match MiMo's documented wire format.

    The core host allowlist excludes this endpoint, so the main turn builds with
    ``supports_reasoning=False``. The profile must still put the toggle on the
    request; ``reasoning_effort`` must never appear.
    """

    def _build(self, xiaomi_profile, reasoning_config):
        from agent.transports.chat_completions import ChatCompletionsTransport

        return ChatCompletionsTransport().build_kwargs(
            model="mimo-v2.6-pro",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=xiaomi_profile,
            provider_name="xiaomi",
            base_url="https://api.xiaomimimo.com/v1",
            reasoning_config=reasoning_config,
            supports_reasoning=False,
        )

    def test_high_sends_thinking_enabled(self, xiaomi_profile):
        kwargs = self._build(xiaomi_profile, {"enabled": True, "effort": "high"})
        assert kwargs["model"] == "mimo-v2.6-pro"
        assert kwargs.get("extra_body") == {"thinking": {"type": "enabled"}}
        assert "reasoning_effort" not in kwargs

    def test_off_sends_thinking_disabled(self, xiaomi_profile):
        kwargs = self._build(xiaomi_profile, {"enabled": False})
        assert kwargs.get("extra_body") == {"thinking": {"type": "disabled"}}
        assert "reasoning_effort" not in kwargs

    def test_unset_omits_thinking(self, xiaomi_profile):
        kwargs = self._build(xiaomi_profile, None)
        assert "thinking" not in (kwargs.get("extra_body") or {})
        assert "reasoning_effort" not in kwargs

    def test_cli_parse_none_full_kwargs_disable_thinking(self, xiaomi_profile):
        """``--reasoning none`` / ``parse_reasoning_effort('none')`` → disabled on the wire."""
        from hermes_constants import parse_reasoning_effort

        assert parse_reasoning_effort("none") == {"enabled": False}
        for rc in (parse_reasoning_effort("none"), {"effort": "none"}):
            kwargs = self._build(xiaomi_profile, rc)
            assert kwargs.get("extra_body") == {"thinking": {"type": "disabled"}}
            assert "reasoning_effort" not in kwargs


class TestXiaomiSetupPicker:
    """``hermes model`` must not offer fake graded levels for V2.6."""

    @pytest.mark.parametrize(
        "model",
        ["mimo-v2.6-pro", "mimo-v2.6-flash", "mimo-v2.6-pro-ultraspeed"],
    )
    def test_v26_declares_no_reasoning_control(self, xiaomi_profile, model):
        assert xiaomi_profile.setup_reasoning_efforts is not None
        assert xiaomi_profile.setup_reasoning_efforts(model) == ()

    def test_retired_ids_leave_the_generic_ladder(self, xiaomi_profile):
        assert xiaomi_profile.setup_reasoning_efforts("mimo-v2.5-pro") is None
        assert xiaomi_profile.setup_reasoning_efforts("mimo-v2-pro") is None

    def test_hermes_model_skips_the_effort_step_for_v26(self, xiaomi_profile):
        from hermes_cli.main_provider_setup import _main_model_reasoning_efforts

        assert _main_model_reasoning_efforts("mimo-v2.6-pro", "xiaomi") is None
