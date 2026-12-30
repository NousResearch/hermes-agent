"""A failed image or video call returns its error to the model and into the saved transcript: without credentials."""

import asyncio
import base64
import json

import httpx
import pytest

from tools import vision_tools as vision

KEY = "sk-proj-" + "Zx9Yw8Vu" * 6
SIGNATURE = "f00dfeed" * 4
SIGNED_URL = f"https://93.184.216.34/photo.png?width=640&sig={SIGNATURE}"


@pytest.fixture(autouse=True)
def _redaction_preference_off(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)


@pytest.fixture
def media(tmp_path):
    png = tmp_path / "photo.png"
    png.write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="))
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    return {"image": str(png), "video": str(mp4)}


@pytest.fixture
def expired_link(monkeypatch):
    """Every download is answered with 403, as an expired signed link is; httpx quotes the link in its error."""
    monkeypatch.setattr(
        "utils.url_safety.create_ssrf_safe_async_client",
        lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: httpx.Response(403))))


@pytest.mark.parametrize("kind, analyze", [
    ("image", vision.vision_analyze_tool), ("video", vision.video_analyze_tool)], ids=["image", "video"])
def test_a_provider_error_that_quotes_our_header_does_not_carry_the_key(monkeypatch, media, kind, analyze):
    async def refuse(**_kwargs):
        raise RuntimeError(f"Error code: 402 - insufficient credits for Authorization: Bearer {KEY}, see the billing page")

    monkeypatch.setattr(vision, "async_call_llm", refuse)
    result = json.loads(asyncio.run(analyze(media[kind], "describe", "test-model")))

    assert result["success"] is False
    for field in ("error", "analysis"):
        assert KEY not in result[field]
        assert "see the billing page" in result[field]  # the provider's own words still reach the model
    assert "top up" in result["analysis"]  # and the error is still recognised for what it is


@pytest.mark.parametrize("native", [False, True], ids=["auxiliary-model", "native"])
def test_a_failed_download_does_not_repeat_the_signature_of_the_link(expired_link, native):
    call = (vision._vision_analyze_native(SIGNED_URL, "describe") if native
            else vision.vision_analyze_tool(SIGNED_URL, "describe", "test-model"))
    result = asyncio.run(call)

    assert json.loads(result)["success"] is False
    assert SIGNATURE not in result
    assert "403" in result and "93.184.216.34/photo.png?width=640" in result


def test_an_unexpected_native_failure_does_not_repeat_a_credential(monkeypatch):
    async def broken(*_args, **_kwargs):
        raise RuntimeError(f"proxy refused Authorization: Bearer {KEY} for {SIGNED_URL}")

    monkeypatch.setattr(vision, "_prepare_image", broken)
    result = asyncio.run(vision._vision_analyze_native("/tmp/photo.png", "describe"))

    assert KEY not in result and SIGNATURE not in result
    assert "Native vision failed: proxy refused" in result


@pytest.mark.parametrize("before", ["", " \n"], ids=["plain", "leading-space"])
def test_the_debug_file_holds_the_link_without_its_signature(monkeypatch, tmp_path, expired_link, before):
    monkeypatch.setenv("VISION_TOOLS_DEBUG", "true")
    monkeypatch.setattr(vision, "_debug", vision.DebugSession("vision_tools", env_var="VISION_TOOLS_DEBUG"))
    monkeypatch.setattr(vision._debug, "log_dir", tmp_path)
    asyncio.run(vision.vision_analyze_tool(before + SIGNED_URL, "describe", "test-model"))

    (written,) = tmp_path.glob("vision_tools_debug_*.json")
    text = written.read_text(encoding="utf-8")
    assert SIGNATURE not in text
    assert json.loads(text)["tool_calls"][0]["parameters"]["image_url"].strip().startswith(
        "https://93.184.216.34/photo.png?width=640")


def test_the_debug_file_keeps_an_inline_image_as_it_was_sent():
    source = " data:image/png;base64," + KEY
    assert vision._debug_call_data("image", source, "describe", None)["parameters"]["image_url"] == source
