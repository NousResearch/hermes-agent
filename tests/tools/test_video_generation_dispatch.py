"""Tests for the unified ``video_generate`` tool dispatch surface."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from agent import video_gen_registry
from agent.video_gen_provider import VideoGenProvider


@pytest.fixture(autouse=True)
def _reset_registry():
    video_gen_registry._reset_for_tests()
    yield
    video_gen_registry._reset_for_tests()


class _RecordingProvider(VideoGenProvider):
    """Captures the kwargs the tool layer hands it."""

    def __init__(self, name: str = "fake"):
        self._name = name
        self.last_kwargs: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return self._name

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": "model-a"}]

    def default_model(self) -> Optional[str]:
        return "model-a"

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": 3}

    def generate(self, prompt, **kwargs):
        self.last_kwargs = {"prompt": prompt, **kwargs}
        modality = "image" if kwargs.get("image_url") else "text"
        return {
            "success": True,
            "video": "https://example.com/v.mp4",
            "model": kwargs.get("model") or "model-a",
            "prompt": prompt,
            "modality": modality,
            "aspect_ratio": kwargs.get("aspect_ratio", ""),
            "duration": kwargs.get("duration") or 0,
            "provider": self._name,
        }


class _RaisingProvider(VideoGenProvider):
    @property
    def name(self) -> str:
        return "raises"

    def generate(self, prompt, **kwargs):
        raise RuntimeError("boom")


class TestUnifiedDispatch:
    def _run(self, args: dict[str, Any], *, configured: Optional[str] = None) -> dict[str, Any]:
        from tools import video_generation_tool
        import hermes_cli.plugins as plugins_module

        saved = video_generation_tool._read_configured_video_provider
        video_generation_tool._read_configured_video_provider = lambda: configured  # type: ignore
        saved_discover = plugins_module._ensure_plugins_discovered
        plugins_module._ensure_plugins_discovered = lambda *_a, **_k: None  # type: ignore
        try:
            raw = video_generation_tool._handle_video_generate(args)
        finally:
            video_generation_tool._read_configured_video_provider = saved  # type: ignore
            plugins_module._ensure_plugins_discovered = saved_discover  # type: ignore
        return json.loads(raw)

    def test_no_provider_returns_clear_error(self):
        result = self._run({"prompt": "a dog"})
        assert result["success"] is False
        assert result["error_type"] == "no_provider_configured"

    def test_unknown_provider_returns_clear_error(self):
        result = self._run({"prompt": "a dog"}, configured="ghost")
        assert result["success"] is False
        assert result["error_type"] == "provider_not_registered"




    def test_upscale_in_schema_and_forwarded(self):
        """`upscale` is advertised per-capability by the dynamic builder
        (#95681 diet — static schema no longer carries it) and forwarded
        to providers when set, omitted (not None) when unset."""
        provider = _RecordingProvider()
        video_gen_registry.register_provider(provider)
        result = self._run({"prompt": "a dog", "upscale": True}, configured="fake")
        assert result["success"] is True
        assert provider.last_kwargs["upscale"] is True

        self._run({"prompt": "a dog"}, configured="fake")
        assert "upscale" not in provider.last_kwargs

    def test_local_image_path_reaches_provider_as_data_url(self, tmp_path):
        """Video APIs fetch sources themselves, so a local path must arrive inlined, not as a path."""
        from PIL import Image
        src = tmp_path / "still.png"
        Image.new("RGB", (8, 8), "red").save(src)
        provider = _RecordingProvider()
        video_gen_registry.register_provider(provider)
        result = self._run({"prompt": "a dog", "image_url": str(src),
                            "reference_image_urls": ["https://example.com/ref.png"]}, configured="fake")
        assert result["success"] is True
        assert provider.last_kwargs["image_url"].startswith("data:image/png;base64,")
        assert provider.last_kwargs["reference_image_urls"] == ["https://example.com/ref.png"]

    @pytest.mark.parametrize("budget", [None, 200_000])
    def test_inline_images_shrink_only_under_a_declared_budget(self, budget):
        """A provider without ``max_inline_image_chars`` gets the caller's data: URL byte-for-byte."""
        import base64
        import io
        import os
        from PIL import Image
        buf = io.BytesIO()
        Image.frombytes("RGB", (1200, 1200), os.urandom(1200 * 1200 * 3)).save(buf, "PNG")  # past FAL's 3.5 MB
        big = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        provider = _RecordingProvider()
        if budget:
            provider.capabilities = lambda: {"modalities": ["text", "image"], "max_inline_image_chars": budget}
        video_gen_registry.register_provider(provider)
        assert self._run({"prompt": "a dog", "image_url": big}, configured="fake")["success"] is True
        sent = provider.last_kwargs["image_url"]
        assert (sent == big) if budget is None else (sent.startswith("data:image/") and len(sent) <= budget)


    def test_provider_that_takes_local_paths_gets_the_path_not_a_data_url(self, tmp_path):
        """A provider declaring ``accepts_local_image_paths`` (FAL uploads them on the managed route) must
        receive the file path itself, not a data: URL already downscaled to an inline body budget."""
        from PIL import Image
        src = tmp_path / "still.png"
        Image.new("RGB", (8, 8), "red").save(src)
        provider = _RecordingProvider()
        provider.capabilities = lambda: {"modalities": ["text", "image"], "accepts_local_image_paths": True,
                                         "max_inline_image_chars": 10}
        video_gen_registry.register_provider(provider)
        assert self._run({"prompt": "a dog", "image_url": str(src)}, configured="fake")["success"] is True
        assert provider.last_kwargs["image_url"] == str(src)

    @pytest.mark.parametrize(("args", "error"), [
        ({"reference_video_urls": ["https://e/v.mp4"]}, "does not take reference_video_urls"),
        ({"reference_image_urls": ["https://e/1.png", "https://e/2.png", "https://e/3.png", "https://e/4.png"]}, "at most 3"),
        ({"image_url": "https://e/s.png", "end_image_url": "https://e/e.png"}, "end frame"),
        ({"camera_motion": "dolly_in"}, "no camera controls"),
        ({"reference_image_urls": ["https://e/1.png", "  "]}, "reference_image_urls[1] is empty"),  # never dropped into a text job
        ({"reference_video_urls": {"url": "https://e/v.mp4"}}, "must be a list"),
        ({"image_url": "https://e/s.png", "end_image_url": ""}, "end_image_url must be a non-empty string"),
    ])
    def test_inputs_the_model_does_not_take_are_refused_not_dropped(self, args, error):
        """An undeclared reference list, end frame or camera move fails the call; the provider is never reached."""
        provider = _RecordingProvider()
        video_gen_registry.register_provider(provider)
        result = self._run({"prompt": "a dog", **args}, configured="fake")
        assert error in result["error"] and provider.last_kwargs == {}

    def test_only_an_omitted_start_image_means_text_to_video(self):
        """A blank or malformed ``image_url`` is a lost start frame: refused before the provider, never billed as a text job."""
        provider = _RecordingProvider()
        video_gen_registry.register_provider(provider)
        for bad in ("", "  \n", 7, ["https://e/s.png"]):
            result = self._run({"prompt": "a dog", "image_url": bad}, configured="fake")
            assert "image_url must be a non-empty string" in result["error"] and provider.last_kwargs == {}, bad
        for omitted in ({}, {"image_url": None}):
            provider.last_kwargs = {}
            assert self._run({"prompt": "a dog", **omitted}, configured="fake")["modality"] == "text"
            assert provider.last_kwargs["prompt"] == "a dog" and "image_url" not in provider.last_kwargs
        assert self._run({"prompt": "a dog", "image_url": " https://e/s.png "}, configured="fake")["modality"] == "image"
        assert provider.last_kwargs["image_url"] == "https://e/s.png"

    def test_declared_reference_media_end_frame_and_camera_reach_the_provider(self):
        provider = _RecordingProvider()
        provider.capabilities = lambda: {"modalities": ["text", "image"], "max_reference_images": 2, "max_reference_videos": 1,
                                         "max_reference_audios": 1, "supports_end_image": True, "camera_motions": ["dolly_in"],
                                         "accepts_local_image_paths": True}
        video_gen_registry.register_provider(provider)
        refs = {"reference_image_urls": ["https://e/a.png"], "reference_video_urls": ["https://e/v.mp4"],
                "reference_audio_urls": ["https://e/a.mp3"]}
        assert self._run({"prompt": "a dog", **refs}, configured="fake")["success"] is True
        assert {k: provider.last_kwargs.get(k) for k in refs} == refs
        frames = {"image_url": "https://e/s.png", "end_image_url": "https://e/e.png", "camera_motion": "dolly_in"}
        assert self._run({"prompt": "a dog", **frames}, configured="fake")["success"] is True
        assert {k: provider.last_kwargs.get(k) for k in frames} == frames

    def test_a_held_back_input_is_refused_with_the_providers_reason(self):
        provider = _RecordingProvider()
        provider.capabilities = lambda: {"modalities": ["text", "image"], "max_reference_audios": 0,
                                         "unsupported_reasons": {"reference_audio_urls": "waits on a gateway update; set FAL_KEY"}}
        video_gen_registry.register_provider(provider)
        result = self._run({"prompt": "a dog", "reference_audio_urls": ["/x/a.wav"]}, configured="fake")
        assert result["error"] == "reference_audio_urls: waits on a gateway update; set FAL_KEY." and provider.last_kwargs == {}

    def test_media_inputs_follow_the_declared_spec(self):
        """video_url/audio_url reach the provider only under a declared spec; anything outside it is refused, never dropped."""
        from tools import video_generation_tool
        provider = _RecordingProvider()
        provider.capabilities = lambda: {"modalities": ["text", "image", "video"], "resolutions": ["480p", "720p", "1080p"],
                                         "video_input": {"operation": "edit", "params": ["resolution"], "resolutions": ["auto", "480p"]}}
        video_gen_registry.register_provider(provider)
        ok = self._run({"prompt": "snow", "video_url": " https://e.com/c.mp4 ", "source_request_id": "r1", "resolution": "auto"},
                       configured="fake")
        assert ok["success"] is True
        assert {k: provider.last_kwargs.get(k) for k in ("video_url", "source_request_id", "aspect_ratio", "resolution")} == {
            "video_url": "https://e.com/c.mp4", "source_request_id": "r1", "aspect_ratio": None, "resolution": "auto"}
        provider.last_kwargs = {}
        for bad in ({"video_url": ""}, {"video_url": "  "}, {"video_url": 7}, {"duration": 5}, {"seed": 3}, {"upscale": True},
                    {"resolution": "1080p"}, {"resolution": " "}, {"image_url": "https://e.com/i.png"},
                    {"reference_image_urls": ["https://e.com/r.png"]}, {"reference_video_urls": ["https://e.com/r.mp4"]},
                    {"end_image_url": "https://e.com/e.png"}, {"camera_motion": "dolly_in"},
                    {"audio_url": "https://e.com/a.mp3"}, {"operation": "edit"}):
            args = {"prompt": "snow", "video_url": "https://e.com/c.mp4", **bad}
            assert "error" in self._run(args, configured="fake"), bad
        for bad in ({"source_request_id": "r1"}, {"resolution": "auto"}):  # edit-only values without a clip
            assert "error" in self._run({"prompt": "snow", **bad}, configured="fake"), bad
        assert provider.last_kwargs == {}
        props = video_generation_tool._media_input_schema(provider.capabilities(), [])
        assert sorted(props) == ["source_request_id", "video_url"]
        assert video_generation_tool._media_input_schema({"modalities": ["text"]}, []) == {}

    def test_avatar_numbers_are_bounded_and_schema_states_the_real_default(self):
        from tools import video_generation_tool
        provider = _RecordingProvider()
        caps = {"modalities": ["image", "audio"], "resolutions": ["480p", "720p"], "default_resolution": "480p",
                "audio_input": {"operation": "avatar", "params": ["resolution", "duration", "seed"], "resolutions": ["480p", "720p"],
                                "min_duration": 2, "max_duration": 28, "requires_image": True}}
        provider.capabilities = lambda: caps
        video_gen_registry.register_provider(provider)
        base = {"prompt": "hi", "audio_url": "https://e.com/a.mp3", "image_url": "https://e.com/f.png"}
        for bad in ({"duration": 99}, {"duration": 1}, {"duration": True}, {"seed": -1}, {"seed": 2**32}, {"resolution": "1080p"}):
            assert "error" in self._run({**base, **bad}, configured="fake"), bad
        assert provider.last_kwargs == {}
        assert self._run({**base, "duration": "4", "seed": 0}, configured="fake")["success"] is True
        assert (provider.last_kwargs["duration"], provider.last_kwargs["seed"]) == (4, 0)
        param = {"type": "string", "enum": ["480p", "720p"], "default": "720p"}
        video_generation_tool._widen_resolution_for_media(param, caps)
        assert param["default"] == "480p"
