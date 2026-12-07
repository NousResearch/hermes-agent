"""Integration tests for the xAI video gen plugin's simplified surface.

xAI exposes only text-to-video and image-to-video through the unified
``video_generate`` tool. We assert the endpoint hit and the payload shape
because routing is the part most likely to break silently.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest

from agent import video_gen_registry


@pytest.fixture(autouse=True)
def _reset_registry():
    video_gen_registry._reset_for_tests()
    yield
    video_gen_registry._reset_for_tests()


class _FakeResponse:
    def __init__(self, status: int = 200, payload: Optional[dict[str, Any]] = None):
        self.status_code = status
        self._payload = payload or {}
        self.text = json.dumps(self._payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("err", request=None, response=self)  # type: ignore

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self):
        self.posts: list[dict[str, Any]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append({"url": url, "json": json})
        return _FakeResponse(200, {"request_id": "req-123"})

    async def get(self, url, headers=None, timeout=None):
        return _FakeResponse(200, {
            "status": "done",
            "video": {"url": "https://xai-cdn/out.mp4", "duration": 8},
            "model": self.posts[-1]["json"]["model"],
        })


@pytest.fixture
def xai_provider(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    import plugins.video_gen.xai as xai_plugin

    captured: dict[str, _FakeAsyncClient] = {}

    def _client_factory():
        captured["client"] = _FakeAsyncClient()
        return captured["client"]

    monkeypatch.setattr(xai_plugin.httpx, "AsyncClient", _client_factory)

    async def _no_sleep(*a, **k):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    provider = xai_plugin.XAIVideoGenProvider()
    return provider, captured


def _last_post(captured) -> dict[str, Any]:
    return captured["client"].posts[-1]


class TestXAIEndpoint:
    """xAI uses one endpoint — ``/videos/generations`` — for both modes."""

    def test_text_to_video_hits_generations(self, xai_provider):
        provider, captured = xai_provider
        result = provider.generate("a dog on a skateboard")
        assert result["success"] is True
        assert _last_post(captured)["url"].endswith("/videos/generations")
        assert result["modality"] == "text"

    def test_image_to_video_hits_generations(self, xai_provider):
        provider, captured = xai_provider
        result = provider.generate(
            "animate this",
            image_url="https://example.com/cat.png",
        )
        assert result["success"] is True
        assert _last_post(captured)["url"].endswith("/videos/generations")
        assert result["modality"] == "image"


class TestXAIPayload:


    def test_local_image_path_is_sent_as_data_uri(self, xai_provider, tmp_path):
        provider, captured = xai_provider
        image_path = tmp_path / "frame.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")

        provider.generate("animate this", image_url=str(image_path))

        payload = _last_post(captured)["json"]
        assert payload["image"]["url"].startswith("data:image/png;base64,")

    def test_reference_images_payload(self, xai_provider):
        provider, captured = xai_provider
        provider.generate(
            "keep this character",
            reference_image_urls=[
                "https://example.com/a.png",
                "https://example.com/b.png",
            ],
        )
        payload = _last_post(captured)["json"]
        assert payload["reference_images"] == [
            {"url": "https://example.com/a.png"},
            {"url": "https://example.com/b.png"},
        ]


class TestXAIValidation:
    def test_missing_prompt_rejects(self, xai_provider):
        provider, captured = xai_provider
        result = provider.generate("")
        assert result["success"] is False
        assert result["error_type"] == "missing_prompt"
        # Never hit the network
        assert "client" not in captured or not captured["client"].posts


    def test_too_many_references_rejects(self, xai_provider):
        provider, _captured = xai_provider
        result = provider.generate(
            "x",
            reference_image_urls=[f"https://example.com/r{i}.png" for i in range(8)],
        )
        assert result["success"] is False
        assert result["error_type"] == "too_many_references"


class TestXAIClamping:
    def test_duration_clamped_to_15(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", duration=30)
        assert _last_post(captured)["json"]["duration"] == 15


    def test_invalid_aspect_ratio_soft_clamps(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", aspect_ratio="7:3")  # not in the documented set
        assert _last_post(captured)["json"]["aspect_ratio"] == "16:9"

    def test_wide_aspect_ratios_are_documented_and_pass_through(self, xai_provider):
        provider, captured = xai_provider
        for ratio in ("21:9", "5:2"):  # docs list both for all three video models
            provider.generate("x", aspect_ratio=ratio)
            assert _last_post(captured)["json"]["aspect_ratio"] == ratio

    def test_1080p_reaches_15_but_ref_mode_caps_at_720p(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", resolution="1080p", model="grok-imagine-video-1.5")
        assert _last_post(captured)["json"]["resolution"] == "1080p"
        refs = ["https://example.com/ref.png"]
        provider.generate("x", resolution="1080p", model="grok-imagine-video-1.5", reference_image_urls=refs)
        # reference-to-video answers 400 for 1080p live, so the plugin clamps instead of failing
        assert _last_post(captured)["json"]["resolution"] == "720p"

    def test_base_model_has_no_1080p_tier(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", resolution="1080p", model="grok-imagine-video")
        assert _last_post(captured)["json"]["resolution"] == "720p"

    def test_image_to_video_omits_aspect_ratio(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", image_url="https://example.com/still.png", aspect_ratio="21:9")
        payload = _last_post(captured)["json"]
        assert "image" in payload and "aspect_ratio" not in payload


class TestXAIPinnedFramesAndVoices:
    """1.5-only surfaces: preset voices, last frame and mid-clip keyframes (payload shapes verified live)."""

    def test_last_frame_and_keyframes_payload(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", model="grok-imagine-video-1.5", last_frame="https://example.com/end.png",
                          keyframes=[{"url": "https://example.com/mid.png", "timestamp_s": 2.0}])
        payload = _last_post(captured)["json"]
        assert payload["last_frame"] == {"url": "https://example.com/end.png"}
        assert payload["keyframes"] == [{"image": {"url": "https://example.com/mid.png"}, "timestamp_s": 2.0}]

    def test_pinned_frame_allows_empty_prompt(self, xai_provider):
        provider, captured = xai_provider
        result = provider.generate("", model="grok-imagine-video-1.5", last_frame="https://example.com/end.png")
        assert result["success"] is True
        assert "prompt" not in _last_post(captured)["json"]

    def test_voice_ids_become_reference_audios(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", model="grok-imagine-video-1.5", voice_ids=["eve", "leo"])
        assert _last_post(captured)["json"]["reference_audios"] == [{"voice_id": "eve"}, {"voice_id": "leo"}]

    def test_pins_fall_back_to_15_with_a_note(self, xai_provider):
        """No per-request model override exists, so a configured model without pins/voices falls back to 1.5."""
        provider, captured = xai_provider
        result = provider.generate("x", model="grok-imagine-video", last_frame="https://example.com/e.png")
        assert result["success"] is True
        assert _last_post(captured)["json"]["model"] == "grok-imagine-video-1.5"
        assert "grok-imagine-video has no preset voices" in result["model_note"]

    def test_keyframe_outside_clip_rejected(self, xai_provider):
        provider, _ = xai_provider
        result = provider.generate("x", model="grok-imagine-video-1.5", duration=6,
                                   keyframes=[{"url": "https://example.com/m.png", "timestamp_s": 9.5}])
        assert result["success"] is False and result["error_type"] == "invalid_keyframes"

    def test_too_many_keyframes(self, xai_provider):
        provider, _ = xai_provider
        frames = [{"url": f"https://example.com/{i}.png", "timestamp_s": 0.5 + i} for i in range(5)]
        result = provider.generate("x", model="grok-imagine-video-1.5", duration=10, keyframes=frames)
        assert result["success"] is False and result["error_type"] == "too_many_keyframes"

    def test_image_plus_refs_is_a_first_frame_pin_on_15(self, xai_provider):
        provider, captured = xai_provider
        provider.generate("x", model="grok-imagine-video-1.5", image_url="https://example.com/s.png",
                          reference_image_urls=["https://example.com/r.png"])
        payload = _last_post(captured)["json"]
        assert "image" in payload and "reference_images" in payload

    def test_image_plus_refs_falls_back_to_15_with_note(self, xai_provider):
        """Base cannot pin a first frame with references; the plugin upgrades instead of refusing."""
        provider, captured = xai_provider
        result = provider.generate("x", model="grok-imagine-video", image_url="https://example.com/s.png",
                                   reference_image_urls=["https://example.com/r.png"])
        assert result["success"] is True
        payload = _last_post(captured)["json"]
        assert payload["model"] == "grok-imagine-video-1.5"
        assert "image" in payload and "reference_images" in payload
        assert "first-frame pin" in result["model_note"]

    def test_capabilities_follow_the_configured_model(self, xai_provider, monkeypatch):
        provider, _ = xai_provider
        import plugins.video_gen.xai as xai_plugin

        monkeypatch.setattr(xai_plugin, "load_config", lambda: {"video_gen": {"model": "grok-imagine-video"}})
        base = provider.capabilities()
        assert base["resolutions"] == ["480p", "720p"]
        # declared on every model: the plugin falls back to 1.5 rather than hiding the surface
        assert {"voice_ids", "last_frame", "keyframes"} <= set(base["extra_properties"])

        monkeypatch.setattr(xai_plugin, "load_config", lambda: {"video_gen": {"model": "grok-imagine-video-1.5"}})
        full = provider.capabilities()
        assert "1080p" in full["resolutions"]
        assert {"voice_ids", "last_frame", "keyframes"} <= set(full["extra_properties"])

    def test_extend_reports_the_base_model_pin(self, monkeypatch):
        """Edit/extend exist only on the base model, so the swap is reported instead of happening silently."""
        import plugins.video_gen.xai as xai_plugin

        monkeypatch.setenv("XAI_API_KEY", "test-key")
        captured: dict[str, Any] = {}

        async def _fake_video_input(url, *, api_key, base_url):
            return {"url": url}

        async def _fake_submit(api_key, base_url, endpoint, payload, *, modality, operation,
                               aspect_ratio, duration, resolution=None):
            captured.update(endpoint=endpoint, payload=payload)
            return {"success": True, "model": payload["model"], "operation": operation}

        monkeypatch.setattr(xai_plugin, "_video_input_from_public_url", _fake_video_input)
        monkeypatch.setattr(xai_plugin, "_submit_xai_video_payload", _fake_submit)
        monkeypatch.setattr(xai_plugin, "_configured_model_id", lambda: "grok-imagine-video-1.5")

        result = xai_plugin.run_xai_video_extend(prompt="she walks forward", video_url="https://example.com/in.mp4",
                                                 duration=4)
        assert captured["endpoint"] == "extensions"
        assert captured["payload"]["model"] == "grok-imagine-video"
        assert "runs on grok-imagine-video" in result["model_note"]
