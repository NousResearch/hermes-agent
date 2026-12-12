"""Unit tests for the Kimi/Moonshot provider profile's reasoning wiring.

The profile sends an explicit effort when requested and otherwise uses the
thinking toggle. Kimi Code accepts medium directly; the profile must not
silently upgrade it to high.

This mirrors the kimi-k2 handling already shipped for the opencode-go relay
(see ``tests/plugins/model_providers/test_opencode_go_profile.py``).
"""

from __future__ import annotations

import pytest

@pytest.fixture
def kimi_profile():
    """Resolve the registered Kimi profile via the provider registry.

    Importing ``model_tools`` triggers plugin discovery, which registers the
    Kimi profile. Going through ``get_provider_profile`` keeps the test honest:
    if the registered class is ever swapped for a plain ``ProviderProfile`` the
    assertions below collapse.
    """
    import tools.schemas
    import providers

    profile = providers.get_provider_profile("kimi-coding")
    assert profile is not None, "kimi-coding provider profile must be registered"
    return profile

class TestKimiReasoningWireShape:
    """``build_api_kwargs_extras`` never emits thinking + reasoning_effort together."""

    def test_no_config_enables_thinking_without_effort(self, kimi_profile):
        """No reasoning_config → thinking on, server picks the depth.

        Regression guard: this path previously also sent
        ``reasoning_effort="medium"``, pairing thinking + effort on every
        default call.
        """
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(reasoning_config=None)
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    @pytest.mark.parametrize(
        "effort,expected",
        [
            ("low", "low"),
            ("minimal", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "max"),
            ("max", "max"),
            ("ultra", "max"),
        ],
    )
    def test_effort_mapped_to_k3_vocabulary(self, kimi_profile, effort, expected):
        """Hermes' wider effort vocabulary is mapped onto K3's low/medium/high/max."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}
        )
        assert top_level == {"reasoning_effort": expected}
        assert "thinking" not in extra_body

    def test_enabled_without_effort_falls_back_to_thinking(self, kimi_profile):
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True}
        )
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    @pytest.mark.parametrize("effort", ["", "garbage"])
    def test_unrecognized_effort_falls_back_to_thinking(self, kimi_profile, effort):
        """Unknown efforts drop to the thinking toggle rather than sending
        an invalid effort."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}
        )
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    def test_disabled_sends_thinking_disabled_only(self, kimi_profile):
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    @pytest.mark.parametrize("reasoning_config", [{"enabled": True, "effort": "none"}, {"enabled": False}])
    def test_k3_off_request_off_the_platform_is_the_bare_effort(self, kimi_profile, reasoning_config):
        """An off request for a K3 id off the Moonshot platform is ``reasoning_effort="none"``,
        whichever way it is asked for: K3.1 Pro answers 400 to the
        ``thinking: {"type": "disabled"}`` the shared helper emits."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config, model="k3.1-pro", base_url="https://api.kimi.ai/coding/v1"
        )
        assert extra_body == {}
        assert top_level == {"reasoning_effort": "none"}

    @pytest.mark.parametrize(
        "model,base_url",
        [
            ("k3.1-pro", "https://api.moonshot.ai/v1"),
            ("k3.1-pro", None),
            ("kimi-k3", "https://api.moonshot.cn/v1"),
            ("kimi-k2.6", "https://api.kimi.ai/coding/v1"),
            (None, "https://api.kimi.ai/coding/v1"),
        ],
    )
    def test_platform_and_other_ids_keep_the_disabled_toggle(self, kimi_profile, model, base_url):
        """The bare ``none`` is evidenced for a K3 id off the Moonshot platform only: a platform host
        (also the profile's default when no URL is given), a K2-era id, or no id in context keeps the
        explicit disabled toggle."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "none"}, model=model, base_url=base_url
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    @pytest.mark.parametrize(
        "reasoning_config",
        [
            None,
            {"enabled": True},
            {"enabled": True, "effort": "high"},
            {"enabled": True, "effort": "garbage"},
            {"enabled": False},
            {"enabled": False, "effort": "low"},
        ],
    )
    def test_never_emits_both(self, kimi_profile, reasoning_config):
        """The core invariant: thinking and reasoning_effort are never both set."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config
        )
        assert not ("thinking" in extra_body and "reasoning_effort" in top_level)

class TestKimiModelDiscovery:
    def test_malformed_base_url_is_unconfirmed_and_filters_k3(self, kimi_profile):
        """Malformed user URLs must fall through safely, never authorize K3."""
        from unittest.mock import patch

        from providers.base import ProviderProfile

        with patch.object(
            ProviderProfile,
            "fetch_models",
            return_value=["k3", "kimi-k2.6"],
        ):
            models = kimi_profile.fetch_models(
                api_key="test-key",
                base_url="https://[api.kimi.com/coding",
            )

        assert models == ["kimi-k2.6"]






@pytest.mark.parametrize("name", ["kimi-coding", "kimi-coding-cn"])
def test_moonshot_profiles_exclude_brotli(name):
    """#28043: httpx/brotlicffi mis-decodes Moonshot's br-encoded SSE stream,
    so both Moonshot profiles must negotiate gzip instead of brotli."""
    import tools.schemas
    import providers

    profile = providers.get_provider_profile(name)
    assert profile is not None
    enc = {k.lower(): v for k, v in profile.default_headers.items()}.get("accept-encoding", "")
    assert "br" not in enc.lower() and "gzip" in enc.lower()
