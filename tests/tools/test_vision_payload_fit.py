"""vision_analyze payload fitting: what actually goes over the wire for large local images.

Contracts:
- the auxiliary path fits an over-cap image to the long-edge cap BEFORE the first upload
  (``auxiliary.vision.max_dimension``, default 1568; 0 = send the original first);
- a region crop runs before that fit, so a zoom keeps full resolution;
- a lossy re-encode never paints transparent pixels with their hidden colour (WebP keeps alpha;
  PNG when the route can't decode WebP);
- an over-cap image lands AT the cap, not at some power-of-two fraction of the original;
- identical source bytes reuse the encoded payload; changed bytes never do.
"""

import asyncio
import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

Image = pytest.importorskip("PIL.Image")

from tools import vision_tools
from tools.vision_tools import (
    _EMBED_MAX_DIMENSION,
    _RESIZE_TARGET_BYTES,
    _resize_image_for_vision,
    vision_analyze_tool,
)


def _gradient(mode: str, size: tuple) -> "Image.Image":
    """A smooth, photo-like image (compresses realistically, unlike noise or flat fills)."""
    rgb = Image.merge("RGB", [
        Image.linear_gradient("L").resize(size),
        Image.linear_gradient("L").rotate(90).resize(size),
        Image.new("L", size, 90),
    ])
    return rgb.convert(mode) if mode != "RGB" else rgb


def _decode(data_url: str) -> "Image.Image":
    head, _, data = data_url.partition(",")
    img = Image.open(BytesIO(base64.b64decode(data)))
    img.load()
    img.info["data_url_mime"] = head[len("data:"):].split(";", 1)[0]
    return img


def _llm_response(text: str = "described"):
    choice = MagicMock()
    choice.message.content = text
    response = MagicMock()
    response.choices = [choice]
    return response


def _run_aux(image_url: str, region=None):
    """Run the aux path; return (result dict, [data URLs sent to the provider, in call order])."""
    sent = []

    async def _fake_llm(**kwargs):
        sent.append(kwargs["messages"][0]["content"][1]["image_url"]["url"])
        return _llm_response()

    with patch("tools.vision_tools.async_call_llm", new=AsyncMock(side_effect=_fake_llm)):
        result = json.loads(asyncio.run(vision_analyze_tool(image_url, "describe", "test/model", region=region)))
    return result, sent


class TestAuxPathFitsBeforeUpload:
    def test_over_cap_image_is_fitted_before_the_first_upload(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_VISION_MAX_DIMENSION", raising=False)
        src = tmp_path / "print.png"
        _gradient("RGB", (3000, 4000)).save(src, "PNG")

        result, sent = _run_aux(str(src))

        assert result["success"] is True
        assert len(sent) == 1, "one upload: no size-rejection round trip"
        img = _decode(sent[0])
        assert max(img.size) == _EMBED_MAX_DIMENSION
        assert img.size == (1176, 1568)
        assert len(sent[0]) <= _RESIZE_TARGET_BYTES
        # The model is told how to map coordinates back to the original.
        assert "3000x4000" in result["analysis"] and "1176x1568" in result["analysis"]

    def test_under_cap_image_is_sent_untouched(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_VISION_MAX_DIMENSION", raising=False)
        src = tmp_path / "small.png"
        _gradient("RGB", (800, 600)).save(src, "PNG")

        _, sent = _run_aux(str(src))

        assert sent[0] == "data:image/png;base64," + base64.b64encode(src.read_bytes()).decode("ascii")

    def test_max_dimension_zero_sends_the_original(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_VISION_MAX_DIMENSION", "0")
        src = tmp_path / "print.png"
        _gradient("RGB", (2000, 2600)).save(src, "PNG")

        _, sent = _run_aux(str(src))

        assert _decode(sent[0]).size == (2000, 2600)

    def test_configured_max_dimension_is_honoured(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_VISION_MAX_DIMENSION", "1000")
        src = tmp_path / "print.png"
        _gradient("RGB", (2000, 2600)).save(src, "PNG")

        _, sent = _run_aux(str(src))

        assert max(_decode(sent[0]).size) == 1000

    def test_region_crop_keeps_full_resolution(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_VISION_MAX_DIMENSION", raising=False)
        src = tmp_path / "print.png"
        _gradient("RGB", (3000, 4000)).save(src, "PNG")

        _, sent = _run_aux(str(src), region=[100, 200, 1100, 1000])

        assert _decode(sent[0]).size == (1000, 800)


class TestTransparencySurvivesLossyReencode:
    def _transparent_design(self, path):
        """Opaque art on the left half, fully transparent right half whose hidden RGB is black."""
        img = _gradient("RGBA", (2400, 3000))
        img.paste((0, 0, 0, 0), (1200, 0, 2400, 3000))
        img.save(path, "PNG")
        return path

    def test_transparent_pixels_keep_alpha_as_webp(self, tmp_path):
        if not vision_tools._pillow_has_webp():
            pytest.skip("Pillow built without WebP")
        src = self._transparent_design(tmp_path / "design.png")

        url = _resize_image_for_vision(
            src, mime_type="image/png", max_base64_bytes=_RESIZE_TARGET_BYTES,
            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)

        img = _decode(url)
        assert img.info["data_url_mime"] == "image/webp"
        assert img.mode == "RGBA"
        w, h = img.size
        assert img.getpixel((w - 5, h // 2))[3] == 0, "transparent half stays transparent"
        assert img.getpixel((5, h // 2))[3] == 255

    def test_route_without_webp_keeps_png_alpha(self, tmp_path):
        src = self._transparent_design(tmp_path / "design.png")
        no_webp = frozenset({"image/png", "image/jpeg", "image/gif"})

        with patch("tools.vision_tools_image_prep._supported_media_types", return_value=no_webp):
            url = _resize_image_for_vision(
                src, mime_type="image/png", max_base64_bytes=_RESIZE_TARGET_BYTES,
                max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)

        img = _decode(url)
        assert img.info["data_url_mime"] == "image/png"
        w, h = img.size
        assert img.getpixel((w - 5, h // 2))[3] == 0

    def test_fully_opaque_rgba_still_goes_jpeg(self, tmp_path):
        src = tmp_path / "opaque.png"
        _gradient("RGBA", (2400, 3000)).save(src, "PNG")

        url = _resize_image_for_vision(
            src, mime_type="image/png", max_base64_bytes=_RESIZE_TARGET_BYTES,
            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)

        assert url.startswith("data:image/jpeg;base64,")


class TestFitLandsAtTheCap:
    def test_over_cap_image_lands_at_the_long_edge_cap(self, tmp_path):
        # 4123 / 2 = 2061 (still over) / 2 = 1030: halving used to overshoot to 1030px.
        src = tmp_path / "tall.png"
        _gradient("RGB", (3300, 4123)).save(src, "PNG")
        scale: dict = {}

        url = _resize_image_for_vision(
            src, mime_type="image/png", max_base64_bytes=_RESIZE_TARGET_BYTES,
            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True, scale_out=scale)

        assert max(_decode(url).size) == _EMBED_MAX_DIMENSION
        assert scale == {"orig_width": 3300, "orig_height": 4123, "new_width": 1255, "new_height": 1568}

    def test_byte_budget_shrinks_from_the_cap_not_by_blind_halving(self, tmp_path):
        src = tmp_path / "tall.png"
        _gradient("RGB", (3300, 4123)).save(src, "PNG")
        budget = 64 * 1024

        url = _resize_image_for_vision(
            src, mime_type="image/png", max_base64_bytes=budget,
            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)

        assert len(url) <= budget
        assert max(_decode(url).size) <= _EMBED_MAX_DIMENSION


class TestEncodedPayloadReuse:
    def _count_resizes(self, monkeypatch):
        calls = []
        real = vision_tools._resize_image_for_vision

        def _counting(*args, **kwargs):
            calls.append(args[0])
            return real(*args, **kwargs)

        monkeypatch.setattr(vision_tools, "_resize_image_for_vision", _counting)
        return calls

    def test_same_bytes_reuse_the_payload_changed_bytes_do_not(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_VISION_MAX_DIMENSION", raising=False)
        calls = self._count_resizes(monkeypatch)
        src = tmp_path / "print.png"
        _gradient("RGB", (3000, 4000)).save(src, "PNG")

        first, sent1 = _run_aux(str(src))
        second, sent2 = _run_aux(str(src))
        assert len(calls) == 1, "second look at identical bytes skips decode/resize/encode"
        assert sent1 == sent2
        assert first["analysis"] == second["analysis"]  # the downscale disclosure survives a hit

        # Same path, new pixels (mtime may not even move): never served stale.
        _gradient("RGB", (2000, 4000)).save(src, "PNG")
        _, sent3 = _run_aux(str(src))
        assert len(calls) == 2
        assert _decode(sent3[0]).size == (784, 1568)

    def test_region_and_lane_are_part_of_the_key(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_VISION_MAX_DIMENSION", raising=False)
        calls = self._count_resizes(monkeypatch)
        src = tmp_path / "print.png"
        _gradient("RGB", (3000, 4000)).save(src, "PNG")

        _run_aux(str(src))
        _, cropped = _run_aux(str(src), region=[0, 0, 500, 400])
        assert len(calls) == 2
        assert _decode(cropped[0]).size == (500, 400)

        monkeypatch.setattr(vision_tools, "_native_turn_duplicate", lambda *a, **k: None)
        monkeypatch.setattr(vision_tools, "_repeat_refusal", lambda *a, **k: None)
        monkeypatch.setattr(vision_tools, "_resolve_repeat_cap", lambda: 0)
        monkeypatch.setattr(vision_tools, "_record_embed", lambda *a, **k: None)
        for _ in range(2):
            native = asyncio.run(vision_tools._vision_analyze_native(str(src), "q"))
            assert native["_multimodal"] is True
        assert len(calls) == 3, "native lane encodes once (its own budget), then reuses"

    def test_cache_is_bounded(self, monkeypatch):
        monkeypatch.setattr(vision_tools, "_PAYLOAD_CACHE_MAX_ENTRIES", 2)
        for i in range(3):
            vision_tools._payload_cache_put(("k", i), vision_tools._EncodedImage(f"data:x,{i}", 1, {}, {}))
        assert vision_tools._payload_cache_get(("k", 0)) is None
        assert vision_tools._payload_cache_get(("k", 2)).data_url == "data:x,2"
