"""Tests for the dynamic schema builder."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
import hermes_yaml as yaml

from agent import video_gen_registry
from agent.video_gen_provider import VideoGenProvider


@pytest.fixture(autouse=True)
def _reset_registry():
    video_gen_registry._reset_for_tests()
    yield
    video_gen_registry._reset_for_tests()


@pytest.fixture
def cfg_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _write_cfg(home, cfg: dict):
    (home / "config.yaml").write_text(yaml.safe_dump(cfg))


class _BothModalitiesProvider(VideoGenProvider):
    """Supports both text-to-video AND image-to-video (the common case)."""

    @property
    def name(self) -> str:
        return "both"

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": "family-a", "modalities": ["text", "image"]}]

    def default_model(self) -> Optional[str]:
        return "family-a"

    def capabilities(self) -> dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": ["16:9", "9:16"],
            "resolutions": ["720p", "1080p"],
            "min_duration": 1,
            "max_duration": 15,
            "supports_audio": True,
            "supports_negative_prompt": True,
            "max_reference_images": 0,
        }

    def generate(self, prompt, **kwargs):
        return {"success": True}


class _ImageOnlyProvider(VideoGenProvider):
    """Backend with only image-to-video support (rare but possible)."""

    @property
    def name(self) -> str:
        return "img-only"

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": "img-only-v1", "modalities": ["image"]}]

    def default_model(self) -> Optional[str]:
        return "img-only-v1"

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["image"], "min_duration": 1, "max_duration": 10}

    def generate(self, prompt, **kwargs):
        return {"success": True}


@pytest.mark.parametrize("configured", [None, "both"])
def test_listing_video_tool_never_forces_discovery(cfg_home, monkeypatch, configured):
    import json
    from hermes_cli import plugins
    from tools import video_generation_tool as tool
    from tools.registry import registry

    _write_cfg(cfg_home, {"video_gen": {"provider": configured}})
    video_gen_registry.register_provider(_ImageOnlyProvider())
    if not configured:
        video_gen_registry.register_provider(_BothModalitiesProvider())

    refreshes = []

    def discover(force=False):
        if force:
            refreshes.append(force)
            if configured:
                video_gen_registry.register_provider(_BothModalitiesProvider())

    monkeypatch.setattr(plugins, "_ensure_plugins_discovered", discover)
    for _ in range(2):
        assert registry.get_definitions({"video_generate"}, quiet=True)
    assert not refreshes

    if configured:
        # The configured plugin was installed after initial discovery.
        assert json.loads(tool._handle_video_generate({"prompt": "a sunrise"}))["success"]
        assert refreshes == [True]


class TestDynamicSchemaBuilder:


    def test_builder_wired_into_registry(self):
        from tools.registry import discover_builtin_tools, registry

        discover_builtin_tools()
        entry = registry._tools["video_generate"]
        assert entry.dynamic_schema_overrides is not None
        out = entry.dynamic_schema_overrides()
        assert "description" in out

    def test_both_modalities_model_claims_both(self, cfg_home):
        from tools.video_generation_tool import _build_dynamic_video_schema

        video_gen_registry.register_provider(_BothModalitiesProvider())
        _write_cfg(cfg_home, {"video_gen": {"provider": "both", "model": "family-a"}})

        schema = _build_dynamic_video_schema()
        # Dual-modality (#95681 diet): capability surfaces as PARAMS —
        # image_url advertised; duration bounds from the model window.
        props = schema["parameters"]["properties"]
        assert "image_url" in props
        assert props["duration"]["minimum"] == 1
        assert props["duration"]["maximum"] == 15

    def test_a_backend_adds_its_own_usage_notes_to_the_description(self, cfg_home):
        """``description_notes`` from ``capabilities()`` end the description as ``- <note>`` lines, in
        order, for any backend; a backend that returns none adds nothing."""
        from tools.video_generation_tool import _build_dynamic_video_schema

        class _NotedProvider(_BothModalitiesProvider):
            name = "noted"

            def capabilities(self) -> dict[str, Any]:
                return {**super().capabilities(), "description_notes": ["first note", "second note"]}

        video_gen_registry.register_provider(_BothModalitiesProvider())
        video_gen_registry.register_provider(_NotedProvider())
        _write_cfg(cfg_home, {"video_gen": {"provider": "both", "model": "family-a"}})
        plain = _build_dynamic_video_schema()["description"]
        _write_cfg(cfg_home, {"video_gen": {"provider": "noted", "model": "family-a"}})
        noted = _build_dynamic_video_schema()["description"]

        assert noted.endswith("- first note\n- second note")
        assert "note" not in plain.splitlines()[-1]

    def test_i2v_only_model_does_not_claim_text_to_video(self, cfg_home):
        """A dual-modality backend with an i2v-only active model must not
        contradict the model caveat with a 'supports both' line."""
        from tools.video_generation_tool import _build_dynamic_video_schema

        class _DualBackendI2VModel(VideoGenProvider):
            @property
            def name(self) -> str:
                return "dual-i2v"

            def is_available(self) -> bool:
                return True

            def list_models(self):
                return [{
                    "id": "gemini-like",
                    "modalities": ["image"],
                    "min_duration": 3,
                    "max_duration": 10,
                }]

            def default_model(self):
                return "gemini-like"

            def capabilities(self):
                return {
                    "modalities": ["text", "image"],
                    "min_duration": 1,
                    "max_duration": 30,
                }

            def generate(self, prompt, **kwargs):
                return {"success": True}

        video_gen_registry.register_provider(_DualBackendI2VModel())
        _write_cfg(
            cfg_home,
            {"video_gen": {"provider": "dual-i2v", "model": "gemini-like"}},
        )

        schema = _build_dynamic_video_schema()
        desc = schema["description"]
        assert "image-to-video only" in desc
        assert "supports both text-to-video" not in desc
        # Prefer the active model's duration window over the backend union
        # — now expressed as param bounds, not prose.
        props = schema["parameters"]["properties"]
        assert props["duration"]["minimum"] == 3
        assert props["duration"]["maximum"] == 10
        # i2v-only still advertises image_url.
        assert "image_url" in props


def test_reference_lists_end_frame_and_camera_are_advertised_only_when_declared(cfg_home):
    from tools.video_generation_tool import _build_dynamic_video_schema

    class _Refs(_BothModalitiesProvider):
        def capabilities(self):
            return {**super().capabilities(), "max_reference_images": 7, "min_reference_images": 1, "max_reference_videos": 3,
                    "supports_end_image": True, "camera_motions": ["dolly_in", "static"]}

    _write_cfg(cfg_home, {"video_gen": {"provider": "both"}})
    video_gen_registry.register_provider(_BothModalitiesProvider())
    bare = _build_dynamic_video_schema()["parameters"]["properties"]
    assert not {"reference_image_urls", "reference_video_urls", "reference_audio_urls", "end_image_url", "camera_motion"} & set(bare)
    video_gen_registry._reset_for_tests()
    video_gen_registry.register_provider(_Refs())
    props = _build_dynamic_video_schema()["parameters"]["properties"]
    assert (props["reference_image_urls"]["maxItems"], props["reference_image_urls"]["minItems"]) == (7, 1)
    assert props["reference_video_urls"]["maxItems"] == 3 and "reference_audio_urls" not in props
    assert props["camera_motion"]["enum"] == ["dolly_in", "static"] and "end_image_url" in props
