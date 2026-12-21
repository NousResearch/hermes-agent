"""Kling elements / multi-shot through the real FAL provider and the ``video_generate`` handler (``model_options``).

Skipped until the provider and tool take ``model_options`` (the wiring lands with the integration change). Only the
network edges are faked: the queue submit/wait and the upload PUTs; reading, staging and validation are real.
"""

from __future__ import annotations

import base64
import inspect
import io
import json

import pytest

from agent import video_gen_registry
from plugins.video_gen import fal as fal_plugin

pytestmark = pytest.mark.skipif("model_options" not in inspect.signature(fal_plugin.FALVideoGenProvider.generate).parameters,
                                reason="FAL provider does not take model_options yet")


@pytest.fixture(autouse=True)
def _reset_registry(monkeypatch):
    video_gen_registry._reset_for_tests()
    monkeypatch.setattr("tools.lazy_deps.ensure", lambda *args, **kwargs: None)
    yield
    video_gen_registry._reset_for_tests()


def _png(width=400, height=400) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 200, 90)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def route(monkeypatch):
    """``route(managed)`` → (jobs, uploads) with only submit/wait/upload faked."""
    from tools.managed_tool_gateway import ManagedToolGatewayConfig

    def setup(managed: bool, family: str):
        jobs: list = []
        uploads: list = []
        gateway = ManagedToolGatewayConfig(vendor="fal-queue", gateway_origin="https://fal-queue-gateway.example",
                                           nous_user_token="nous-token", managed_mode=True) if managed else None
        monkeypatch.setenv("FAL_VIDEO_MODEL", family)
        monkeypatch.setattr(fal_plugin, "_selected_family", lambda explicit: (explicit or family, "test"))
        monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
        monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: gateway)
        monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda endpoint, arguments: jobs.append((endpoint, arguments)) or object())
        monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {"video": {"url": "https://fake/out.mp4"}})

        def upload(data, mime, kind, token=None):
            uploads.append(kind)
            return f"https://v3.fal.media/files/{kind}{len(uploads) - 1}"
        monkeypatch.setattr("tools.fal_media_inputs._managed_token", lambda: "nous-token")
        monkeypatch.setattr("tools.fal_media_inputs._upload_managed", upload)
        monkeypatch.setattr("tools.fal_media_inputs._upload_direct", upload)
        return jobs, uploads
    return setup


@pytest.mark.parametrize("managed", [True, False], ids=["managed", "direct"])
def test_v3_pro_elements_ride_image_to_video_with_no_reference_list(route, managed):
    jobs, uploads = route(managed, "kling-v3-pro")
    result = fal_plugin.FALVideoGenProvider().generate(
        "@Element1 waves at the camera", model="kling-v3-pro", image_url=_png(), reference_image_urls=[_png(), _png()],
        duration=5, model_options={"elements": [{"frontal_image": 0, "reference_images": [1]}]})
    assert result["success"], result
    endpoint, payload = jobs[0]
    assert endpoint == "fal-ai/kling-video/v3/pro/image-to-video" and result["modality"] == "image"
    assert "reference_image_urls" not in payload and "image_urls" not in payload
    assert payload["start_image_url"] and set(payload["elements"][0]) == {"frontal_image_url", "reference_image_urls"}
    assert len(uploads) == (3 if managed else 0)  # direct inlines images as data: URLs


def test_o3_elements_use_reference_to_video_and_the_public_list_name(route):
    jobs, _uploads = route(True, "kling-o3")
    result = fal_plugin.FALVideoGenProvider().generate(
        "", model="kling-o3", reference_image_urls=[_png(), _png(), "https://x/style.png"],
        model_options={"elements": [{"frontal_image": 0, "reference_images": [1]}],
                       "multi_prompt": [{"prompt": "@Element1 enters, style of @Image1", "duration": 3}, {"prompt": "close-up", "duration": 3}]})
    assert result["success"], result
    endpoint, payload = jobs[0]
    assert endpoint == "fal-ai/kling-video/o3/standard/reference-to-video"
    assert payload["reference_image_urls"] == ["https://x/style.png"]  # the gateway renames it to image_urls
    assert "prompt" not in payload and payload["shot_type"] == "customize" and payload["duration"] == "6"


def test_provider_refusal_happens_before_any_upload(route):
    jobs, uploads = route(True, "kling-o3")
    result = fal_plugin.FALVideoGenProvider().generate(
        "p", model="kling-o3", reference_image_urls=[_png(), _png(200, 200)],
        model_options={"elements": [{"frontal_image": 0, "reference_images": [1]}]})
    assert not result["success"] and "reference_image_urls[1]" in result["error"]
    assert jobs == [] and uploads == []


def test_capabilities_and_tool_schema_advertise_the_options(route, monkeypatch):
    from tools import video_generation_tool as tool
    route(False, "kling-v3")
    provider = fal_plugin.FALVideoGenProvider()
    caps = provider.capabilities()
    assert set(caps["model_options"]) >= {"elements", "multi_prompt", "shot_type"}
    monkeypatch.setattr(tool, "_resolve_active_provider", lambda: provider)
    monkeypatch.setattr(tool, "_read_configured_video_model", lambda: "kling-v3")
    props = tool._build_dynamic_video_schema()["parameters"]["properties"]
    assert set(props["model_options"]["properties"]) >= {"elements", "multi_prompt", "shot_type"}
    assert "reference_image_urls" in props and "element" in props["reference_image_urls"]["description"]


def test_tool_passes_model_options_and_allows_a_storyboard_without_prompt(route, monkeypatch):
    from tools import video_generation_tool as tool
    jobs, _uploads = route(False, "kling-v3-turbo")
    provider = fal_plugin.FALVideoGenProvider()
    monkeypatch.setattr(tool, "_resolve_active_provider", lambda: provider)
    monkeypatch.setattr(tool, "_read_configured_video_model", lambda: "kling-v3-turbo")
    out = json.loads(tool._handle_video_generate({"prompt": "", "model_options": {"multi_prompt": [{"prompt": "A", "duration": 4}]}}))
    assert out["success"], out
    assert jobs[0][1]["multi_prompt"] == [{"prompt": "A", "duration": "4"}] and "shot_type" not in jobs[0][1]
    bad = json.loads(tool._handle_video_generate({"prompt": "p", "model_options": {"elements": [{"video": 0}]}}))
    assert "error" in bad and "elements" in bad["error"]


def test_model_options_never_ride_with_a_clip_edit_or_avatar():
    from agent.video_gen_provider import check_media_request
    caps = {"video_input": {"params": ["resolution"], "resolutions": ["auto"]}}
    _out, error = check_media_request(caps, {"video_url": "https://x/c.mp4", "model_options": {"shot_type": "intelligent"}})
    assert error and "model_options" in error
    assert check_media_request(caps, {"video_url": "https://x/c.mp4", "model_options": {}})[1] is None
