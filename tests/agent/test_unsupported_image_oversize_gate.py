"""The format-flavored dimension rejection gate (OpenCode Zen/Go relaying DeepSeek's 8192 px cap).

The wording "You have uploaded an unsupported image ... webp, png, jpeg, gif" cannot tell an
oversized image from corrupt bytes, so the shrink retry is spent only when the request really
carries an inline image over the per-side cap. A small image with the same wording must keep its
format verdict (strip path), never get shrunk.
"""

from __future__ import annotations

import base64
import io

from PIL import Image

from agent.turn_recovery import _is_oversized_unsupported_image

_WORDING = (
    "HTTP 400: Upstream request failed: [invalid_request_error] .messages[0].image[0]: "
    "You have uploaded an unsupported image. Please make sure your image is valid and has one of "
    "the following formats: webp, png, jpeg, and gif."
)


def _png_url(width: int, height: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _request(url: str) -> list[dict]:
    return [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": url}},
    ]}]


def test_oversized_inline_image_matches_the_gate():
    assert _is_oversized_unsupported_image(Exception(_WORDING), _request(_png_url(100, 9000))) is True


def test_small_image_with_same_wording_keeps_format_verdict():
    assert _is_oversized_unsupported_image(Exception(_WORDING), _request(_png_url(100, 100))) is False


def test_other_error_wording_is_never_claimed():
    error = Exception("bad request: invalid api key")
    assert _is_oversized_unsupported_image(error, _request(_png_url(100, 9000))) is False


def test_no_inline_image_is_never_claimed():
    assert _is_oversized_unsupported_image(
        Exception(_WORDING), [{"role": "user", "content": "hello"}]) is False


def test_anthropic_base64_source_is_measured_too():
    url = _png_url(100, 9000)
    media_type, data = url.split(";base64,")
    request = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": media_type[5:], "data": data}},
    ]}]
    assert _is_oversized_unsupported_image(Exception(_WORDING), request) is True
