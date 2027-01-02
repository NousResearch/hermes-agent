"""Tests for custom_providers[].models[].supports_vision override (#41036).

When a named custom provider declares per-model supports_vision via the
legacy list-style custom_providers config, image_routing should honor it
and route images natively instead of falling through to models.dev or
the auxiliary vision_analyze path.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# _supports_vision_override — custom_providers lookup
# ---------------------------------------------------------------------------


class TestCustomProvidersVisionOverride:
    """_supports_vision_override should check custom_providers list entries."""

    def test_custom_providers_supports_vision_true(self):
        """custom_providers entry with supports_vision=true → native routing."""
        from agent.image_routing import _supports_vision_override
        cfg = {
            "custom_providers": [
                {
                    "name": "9router-anthropic",
                    "models": {
                        "mimoanth/mimo-v2.5": {
                            "supports_vision": True,
                        }
                    }
                }
            ]
        }
        result = _supports_vision_override(
            cfg, "9router-anthropic", "mimoanth/mimo-v2.5"
        )
        assert result is True


# ---------------------------------------------------------------------------
# decide_image_input_mode integration
# ---------------------------------------------------------------------------


class TestDecideImageInputMode:
    """End-to-end: custom_providers overrides should produce 'native' mode."""


    def test_providers_dict_takes_precedence(self):
        """providers.<name>.models takes precedence over custom_providers."""
        from agent.image_routing import decide_image_input_mode
        cfg = {
            "providers": {
                "my-provider": {
                    "models": {
                        "my-model": {"supports_vision": False}
                    }
                }
            },
            "custom_providers": [
                {
                    "name": "my-provider",
                    "models": {
                        "my-model": {"supports_vision": True}
                    }
                }
            ]
        }
        result = decide_image_input_mode("my-provider", "my-model", cfg)
        assert result == "text"


    def test_cli_named_provider_explicit_false_is_not_shadowed_by_default(self):
        """A selected false override wins even when the configured default is true."""
        from agent.image_routing import decide_image_input_mode

        cfg = {
            "model": {"provider": "default-proxy"},
            "custom_providers": [
                {
                    "name": "default-proxy",
                    "models": {"shared-model": {"supports_vision": True}},
                },
                {
                    "name": "text-only-provider",
                    "models": {"shared-model": {"supports_vision": False}},
                },
            ],
        }
        assert decide_image_input_mode(
            "custom",
            "shared-model",
            cfg,
            requested_provider="text-only-provider",
        ) == "text"

    def test_runtime_provider_identity_does_not_leak_to_another_model(self):
        """Context identity is only evidence for its exact runtime provider/model."""
        from agent.auxiliary_client import clear_runtime_main, set_runtime_main
        from agent.image_routing import decide_image_input_mode

        cfg = {
            "custom_providers": [
                {
                    "name": "my-vision-provider",
                    "models": {
                        "selected-model": {"supports_vision": True},
                        "other-model": {"supports_vision": True},
                    },
                }
            ]
        }
        clear_runtime_main()
        try:
            set_runtime_main(
                "custom",
                "selected-model",
                requested_provider="my-vision-provider",
            )
            assert decide_image_input_mode("custom", "other-model", cfg) == "text"
        finally:
            clear_runtime_main()


# ---------------------------------------------------------------------------
# model.base_url route fallback (#180735)
# ---------------------------------------------------------------------------

VISION_URL = "http://vision.example.test:8000/v1"
OTHER_URL = "http://text-only.example.test:8000/v1"


def _bare_route_cfg(base_url: str, *, vision: bool | None = True) -> dict:
    """Config of a bare custom route: the endpoint, not a name, identifies the provider."""
    return {
        "model": {"provider": "custom", "default": "vision-model", "base_url": base_url},
        "custom_providers": [
            {
                "name": "vision-gateway",
                "base_url": VISION_URL,
                "models": {"vision-model": {"supports_vision": vision}},
            }
        ],
    }


class TestBaseUrlRouteFallback:
    """A bare ``custom`` route resolves its declared capability through ``model.base_url``.

    Named custom providers are rewritten to ``provider="custom"`` at runtime and a
    bare custom route has no name at all, so name-based candidate lookup alone never
    finds the entry the endpoint belongs to.
    """

    def test_custom_route_matches_entry_by_base_url(self):
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        cfg = _bare_route_cfg(VISION_URL)
        assert _supports_vision_override(cfg, "custom", "vision-model") is True
        assert decide_image_input_mode("custom", "vision-model", cfg) == "native"

    def test_custom_route_matches_entry_by_base_url_false(self):
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        cfg = _bare_route_cfg(VISION_URL, vision=False)
        assert _supports_vision_override(cfg, "custom", "vision-model") is False
        assert decide_image_input_mode("custom", "vision-model", cfg) == "text"

    def test_base_url_trailing_slash_is_normalized(self):
        from agent.image_routing import _supports_vision_override

        cfg = _bare_route_cfg(f"{VISION_URL}/")
        assert _supports_vision_override(cfg, "custom", "vision-model") is True
        entry_slash_cfg = _bare_route_cfg(VISION_URL)
        entry_slash_cfg["custom_providers"][0]["base_url"] = f"{VISION_URL}/"
        assert _supports_vision_override(entry_slash_cfg, "custom", "vision-model") is True

    def test_non_matching_base_url_does_not_inherit(self):
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        cfg = _bare_route_cfg(OTHER_URL)
        assert _supports_vision_override(cfg, "custom", "vision-model") is None
        assert decide_image_input_mode("custom", "vision-model", cfg) == "text"

    def test_providers_entry_is_matched_by_base_url_too(self):
        from agent.image_routing import _supports_vision_override

        cfg = {
            "model": {"provider": "custom", "base_url": VISION_URL},
            "providers": {
                "vision-gateway": {
                    "base_url": VISION_URL,
                    "models": {"vision-model": {"supports_vision": True}},
                }
            },
        }
        assert _supports_vision_override(cfg, "custom", "vision-model") is True

    def test_named_builtin_provider_ignores_stale_base_url_entry(self):
        """A stale ``model.base_url`` left by an older provider must not speak for openai."""
        from agent.image_routing import _supports_vision_override

        cfg = _bare_route_cfg(VISION_URL)
        cfg["model"]["provider"] = "openai"
        assert _supports_vision_override(cfg, "openai", "vision-model") is None

    def test_saved_custom_provider_does_not_claim_builtin_runtime_provider(self):
        """``model.provider: custom`` in saved config must not turn a live openai turn into a
        URL match on the saving provider's endpoint."""
        from agent.image_routing import _supports_vision_override

        cfg = _bare_route_cfg(VISION_URL)
        assert cfg["model"]["provider"] == "custom"
        assert _supports_vision_override(cfg, "openai", "vision-model") is None

    def test_auto_requested_provider_uses_the_base_url_route(self):
        """``requested_provider="auto"`` is not a name: runtime canonicalizes it to ``custom``
        and the endpoint decides."""
        from agent.image_routing import decide_image_input_mode

        cfg = _bare_route_cfg(VISION_URL)
        cfg["model"].pop("provider")
        assert decide_image_input_mode("custom", "vision-model", cfg, requested_provider="auto") == "native"

    def test_explicit_active_base_url_beats_saved_model_base_url(self):
        """``--base-url B`` on a ``custom`` route must not read saved ``model.base_url: A``."""
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        cfg = _bare_route_cfg(VISION_URL)
        assert _supports_vision_override(cfg, "custom", "vision-model", base_url=OTHER_URL) is None
        assert decide_image_input_mode("custom", "vision-model", cfg, base_url=OTHER_URL) == "text"

    def test_runtime_base_url_beats_saved_model_base_url(self):
        """The live runtime endpoint outranks saved config, in both directions."""
        from agent.auxiliary_client import clear_runtime_main, set_runtime_main
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        clear_runtime_main()
        try:
            set_runtime_main("custom", "vision-model", base_url=OTHER_URL)
            saved_vision = _bare_route_cfg(VISION_URL)
            assert _supports_vision_override(saved_vision, "custom", "vision-model") is None
            assert decide_image_input_mode("custom", "vision-model", saved_vision) == "text"

            clear_runtime_main()
            set_runtime_main("custom", "vision-model", base_url=VISION_URL)
            saved_other = _bare_route_cfg(OTHER_URL)
            assert _supports_vision_override(saved_other, "custom", "vision-model") is True
            assert decide_image_input_mode("custom", "vision-model", saved_other) == "native"
        finally:
            clear_runtime_main()

    def test_named_route_matches_entry_by_provider_key(self):
        """A named route matches the entry's ``provider_key`` when its display ``name`` differs
        and the key's spelling does not match the route character-for-character."""
        from agent.image_routing import _supports_vision_override

        cfg = {
            "model": {"provider": "vision-gw", "base_url": VISION_URL},
            "providers": {
                "Vision-GW": {
                    "name": "Vision Gateway",
                    "base_url": VISION_URL,
                    "models": {"vision-model": {"supports_vision": True}},
                }
            },
        }
        assert _supports_vision_override(cfg, "custom", "vision-model") is True

    def test_saved_builtin_provider_does_not_hijack_live_custom_endpoint(self):
        """A live ``custom`` turn at VISION_URL keeps its own route even though saved config
        names ``openai``."""
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        cfg = _bare_route_cfg(VISION_URL)
        cfg["model"] = {"provider": "openai"}
        assert _supports_vision_override(cfg, "custom", "vision-model", base_url=VISION_URL) is True
        assert decide_image_input_mode("custom", "vision-model", cfg, base_url=VISION_URL) == "native"

    def test_auto_runtime_provider_does_not_borrow_a_stale_saved_route(self):
        """``provider="auto"`` is unnamed, but a saved ``model.provider: openai`` still describes
        its own saved endpoint; the entry there must not answer for it."""
        from agent.image_routing import _supports_vision_override

        cfg = _bare_route_cfg(VISION_URL)
        cfg["model"]["provider"] = "openai"
        assert _supports_vision_override(cfg, "auto", "vision-model") is None

    def test_media_input_uses_the_active_base_url(self):
        """Audio and video routing follow the same endpoint as images."""
        from agent.media_input import decide_media_input_mode

        cfg = {
            "model": {"provider": "custom"},
            "custom_providers": [
                {
                    "name": "vision-gateway",
                    "base_url": VISION_URL,
                    "models": {"vision-model": {"supports_vision": True, "supports_audio": True}},
                }
            ],
        }
        for kind in ("audio", "video"):
            assert decide_media_input_mode(
                kind, "custom", "vision-model", cfg,
                api_mode="chat_completions", base_url=VISION_URL) == "native"
            assert decide_media_input_mode(
                kind, "custom", "vision-model", cfg,
                api_mode="chat_completions", base_url=OTHER_URL) == "text"

    def test_legacy_display_name_with_space_matches_the_route_slug(self):
        """A legacy ``custom_providers`` entry named ``"Vision Gateway"`` answers to
        ``custom:vision-gateway`` through the shared alias set."""
        from agent.image_routing import _supports_vision_override

        cfg = {
            "model": {"provider": "vision-gateway", "base_url": VISION_URL},
            "custom_providers": [
                {
                    "name": "Vision Gateway",
                    "base_url": VISION_URL,
                    "models": {"vision-model": {"supports_vision": True}},
                }
            ],
        }
        assert _supports_vision_override(cfg, "custom", "vision-model") is True

    def test_explicit_empty_base_url_suppresses_the_saved_endpoint(self):
        """An explicit ``base_url=""`` means "no endpoint", not "use saved model.base_url"."""
        from agent.image_routing import _supports_vision_override, decide_image_input_mode

        cfg = _bare_route_cfg(VISION_URL)
        assert _supports_vision_override(cfg, "custom", "vision-model", base_url="") is None
        assert decide_image_input_mode("custom", "vision-model", cfg, base_url="") == "text"

    def test_other_named_custom_provider_ignores_stale_base_url_entry(self):
        """``custom:other`` owns another endpoint; a stale URL match must not lend it vision."""
        from agent.image_routing import _supports_vision_override

        cfg = {
            "model": {"provider": "custom:other", "base_url": VISION_URL},
            "custom_providers": [
                {"name": "other", "base_url": OTHER_URL, "models": {"vision-model": {}}},
                {
                    "name": "vision-gateway",
                    "base_url": VISION_URL,
                    "models": {"vision-model": {"supports_vision": True}},
                },
            ],
        }
        assert _supports_vision_override(
            cfg, "custom", "vision-model", requested_provider="custom:other"
        ) is None
