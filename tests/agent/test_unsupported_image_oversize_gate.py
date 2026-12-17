"""The format-flavored dimension rejection gate (OpenCode Zen/Go relaying DeepSeek's per-side cap).

The wording "You have uploaded an unsupported image ... webp, png, jpeg, gif" cannot tell an
oversized image from corrupt bytes, so the shrink retry is spent only when the request really
carries an image over DeepSeek's per-side cap: 8192 px, dropping to 4096 px once the request
counts 15+ images. A legal-size image with the same wording must keep its format verdict (strip
path), never get shrunk. The shrink target follows the same split (8000 px / 4000 px).
"""

from __future__ import annotations

import base64
import io

from PIL import Image

from agent.turn_recovery import (
    _image_error_max_dimension,
    _is_oversized_unsupported_image,
    _unsupported_image_shrink_target,
)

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


def _request_many(count: int, width: int, height: int) -> list[dict]:
    url = _png_url(width, height)
    return [{"role": "user", "content": [{"type": "text", "text": "these"}] + [
        {"type": "image_url", "image_url": {"url": url}} for _ in range(count)
    ]}]


def test_oversized_inline_image_matches_the_gate():
    assert _is_oversized_unsupported_image(Exception(_WORDING), _request(_png_url(100, 9000))) is True
    assert _unsupported_image_shrink_target(Exception(_WORDING), _request(_png_url(100, 9000))) == 8000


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


def test_fifteen_images_drop_the_cap_to_4096_and_the_target_to_4000():
    assert _is_oversized_unsupported_image(Exception(_WORDING), _request_many(15, 100, 5000)) is True
    assert _unsupported_image_shrink_target(Exception(_WORDING), _request_many(15, 100, 5000)) == 4000
    # 8000 px passes the 8192 cap but not the 4096 one: still caught once the request carries 15+ images.
    assert _unsupported_image_shrink_target(Exception(_WORDING), _request_many(15, 100, 8000)) == 4000


def test_fourteen_images_keep_the_8192_cap():
    assert _is_oversized_unsupported_image(Exception(_WORDING), _request_many(14, 100, 5000)) is False
    assert _unsupported_image_shrink_target(Exception(_WORDING), _request_many(14, 100, 9000)) == 8000


def test_legal_size_at_the_cap_is_not_claimed():
    # Exactly 8192 px is legal under the 8192 cap: the same wording there is a genuine format error.
    assert _is_oversized_unsupported_image(Exception(_WORDING), _request(_png_url(100, 8192))) is False


def test_deepseek_dimension_wording_parses_the_stated_ceiling():
    cap4096 = Exception(
        "The image is too large to process: its width and height must each be at most 4096 pixels.")
    cap8192 = Exception(
        "The image is too large to process: its width and height must each be at most 8192 pixels.")
    assert _image_error_max_dimension(cap4096) == 4096
    # 8192 is above the helper's 8000 ceiling by design: the caller's 8000 default fits under it.
    assert _image_error_max_dimension(cap8192) is None
