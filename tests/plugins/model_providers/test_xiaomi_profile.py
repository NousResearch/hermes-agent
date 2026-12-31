"""Unit tests for the Xiaomi MiMo provider profile's reasoning wiring.

Xiaomi's Chat Completions API (``api.xiaomimimo.com/v1``) documents a binary
``extra_body.thinking`` switch (``{"type": "enabled" | "disabled"}``, default on)
for the MiMo V2.6 family (``mimo-v2.6-pro``, ``mimo-v2.6-flash``,
``mimo-v2.6-pro-ultraspeed``). Because reasoning intensity is not differentiated
across effort levels in Xiaomi's documented control, graded ``reasoning_effort``
is kept off the wire even though some V2.6 Pro probes (#150947) saw undocumented
effort values accepted (while ``mimo-v2.5`` rejected ``reasoning_effort`` with
HTTP 400).

Unset (``reasoning_config is None``) leaves ``thinking`` omitted so the server
default applies; retired and non-V2.6 models stay untouched.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def xiaomi_profile():
    """Resolve the registered Xiaomi profile via the provider registry.

    Importing ``model_tools`` triggers plugin discovery, which registers the
    Xiaomi profile. Going through ``get_provider_profile`` keeps the test honest:
    if the registered class is ever swapped for a plain ``ProviderProfile`` the
    disable assertion below collapses.
    """
    import model_tools
    import providers

    profile = providers.get_provider_profile("xiaomi")
    assert profile is not None, "xiaomi provider profile must be registered"
    return profile


class TestXiaomiReasoningWireShape:
    def test_no_config_leaves_server_default(self, xiaomi_profile):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config=None, model="mimo-v2.6-pro"
        )
        assert extra_body == {}
        assert top_level == {}

    def test_disabled_sends_thinking_disabled(self, xiaomi_profile):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model="mimo-v2.6-pro"
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    @pytest.mark.parametrize(
        "reasoning_config",
        [
            {"effort": "none"},
            {"enabled": True, "effort": "none"},
            {"effort": "false"},
            {"effort": "disabled"},
        ],
    )
    def test_disable_effort_spellings_send_thinking_disabled(
        self, xiaomi_profile, reasoning_config
    ):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config, model="mimo-v2.6-pro"
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    def test_off_wins_over_effort(self, xiaomi_profile):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False, "effort": "high"},
            model="mimo-v2.6-pro",
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    @pytest.mark.parametrize(
        "effort", ["minimal", "low", "medium", "high", "xhigh", "max"]
    )
    def test_enabled_sends_thinking_enabled(self, xiaomi_profile, effort):
        extra_body, top_level = xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            model="mimo-v2.6-pro",
        )
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}


class TestXiaomiModelScope:
    """V2.6 models emit the binary toggle; retired/non-V2.6 ids stay untouched."""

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
    def test_v26_models_emit_toggle(self, xiaomi_profile, model):
        assert xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model=model
        ) == ({"thinking": {"type": "disabled"}}, {})
        assert xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        ) == ({"thinking": {"type": "enabled"}}, {})

    @pytest.mark.parametrize(
        "model",
        [
            "mimo-v2-pro",
            "mimo-v2.5-pro",
            "mimo-v2.5",
            "mimo-v2-omni",
            "mimo-v2-flash",
            "",
            None,
        ],
    )
    def test_retired_and_non_v26_models_stay_untouched(self, xiaomi_profile, model):
        assert xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model=model
        ) == ({}, {})
        assert xiaomi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        ) == ({}, {})


class TestXiaomiFullKwargsIntegration:
    """End-to-end: the transport's full kwargs carry the reasoning wiring.

    The wire shape tests above call ``build_api_kwargs_extras`` in isolation;
    these drive the real profile-to-transport merge in
    ``ChatCompletionsTransport.build_kwargs`` so a regression in the merge (not
    just the profile) is caught.
    """

    def _build(self, xiaomi_profile, *, model="mimo-v2.6-pro", reasoning_config=None):
        from agent.transports.chat_completions import ChatCompletionsTransport

        return ChatCompletionsTransport().build_kwargs(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=xiaomi_profile,
            reasoning_config=reasoning_config,
            base_url="https://api.xiaomimimo.com/v1",
            provider_name="xiaomi",
            supports_reasoning=False,
        )

    @pytest.mark.parametrize(
        "reasoning_config",
        [{"enabled": False}, {"effort": "none"}],
    )
    def test_disabled_reaches_the_wire(self, xiaomi_profile, reasoning_config):
        kwargs = self._build(xiaomi_profile, reasoning_config=reasoning_config)
        assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in kwargs

    def test_no_preference_keeps_wire_clean(self, xiaomi_profile):
        kwargs = self._build(xiaomi_profile, reasoning_config=None)
        assert "thinking" not in kwargs.get("extra_body", {})
        assert "reasoning_effort" not in kwargs

    @pytest.mark.parametrize("effort", ["low", "high", "xhigh"])
    def test_enabled_sends_thinking_enabled_without_reasoning_effort(
        self, xiaomi_profile, effort
    ):
        # Xiaomi documents only a binary thinking switch for V2.6 (intensity is
        # not differentiated across effort levels), so keep reasoning_effort off
        # the wire.
        kwargs = self._build(
            xiaomi_profile,
            reasoning_config={"enabled": True, "effort": effort},
        )
        assert kwargs["extra_body"]["thinking"] == {"type": "enabled"}
        assert "reasoning_effort" not in kwargs

    def test_retired_model_keeps_wire_clean(self, xiaomi_profile):
        kwargs = self._build(
            xiaomi_profile,
            model="mimo-v2-pro",
            reasoning_config={"enabled": False},
        )
        assert "thinking" not in kwargs.get("extra_body", {})
        assert "reasoning_effort" not in kwargs
