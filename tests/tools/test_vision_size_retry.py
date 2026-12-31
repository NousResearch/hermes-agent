"""vision_analyze: a size rejection triggers a bounded downscale-and-retry ladder, whatever the payload size.

Before, a rejection was retried once and only when the payload was over 5 MB, so an image under that which
a provider (or a proxy in front of it) still refused was never retried smaller.
"""

import itertools
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image

from tools.vision_tools import _is_explicit_size_error, _is_image_size_error, vision_analyze_tool

MAX_RETRIES = 3  # tools.vision_tools._SIZE_RETRY_MAX_ATTEMPTS; not imported so the tests also run on a tree without it
SIZE_REJECTION = "HTTP 413: Payload Too Large"


def _response(text="a picture"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _noise_png(path, width, height):
    Image.frombytes("RGB", (width, height), os.urandom(width * height * 3)).save(path, format="PNG")


def _recording_llm(outcomes):
    """AsyncMock that snapshots the image URL at call time (a retry mutates the same message)."""
    sent = []
    pending = list(outcomes)

    async def fake(**kwargs):
        sent.append(kwargs["messages"][0]["content"][1]["image_url"]["url"])
        outcome = pending.pop(0) if pending else pending_default
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    pending_default = Exception(SIZE_REJECTION)
    return AsyncMock(side_effect=fake), sent


async def _analyze(path, llm):
    with patch("tools.vision_tools.async_call_llm", llm):
        return json.loads(await vision_analyze_tool(str(path), "describe", "test/model"))


@pytest.mark.asyncio
async def test_rejection_of_a_payload_under_five_megabytes_is_retried_smaller(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)  # ~2.5 MB of base64: above the embed budget, below the old 5 MB guard
    llm, sent = _recording_llm([Exception(SIZE_REJECTION), _response()])

    result = await _analyze(img, llm)

    assert result["success"] is True
    assert len(sent) == 2
    assert len(sent[1]) <= len(sent[0]) // 2
    assert sent[1].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_ladder_keeps_shrinking_and_is_bounded(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm, sent = _recording_llm([])  # the provider refuses every size

    result = await _analyze(img, llm)

    assert result["success"] is False
    assert 2 <= len(sent) <= 1 + MAX_RETRIES
    assert all(len(later) < len(earlier) for earlier, later in itertools.pairwise(sent))


@pytest.mark.asyncio
async def test_payload_over_five_megabytes_first_retries_at_most_five_and_at_most_half(tmp_path):
    img = tmp_path / "big.png"
    _noise_png(img, 1500, 1300)  # ~7.8 MB of base64
    llm, sent = _recording_llm([Exception(SIZE_REJECTION), _response()])

    result = await _analyze(img, llm)

    assert result["success"] is True
    assert len(sent[0]) > 5 * 1024 * 1024
    assert len(sent[1]) <= 5 * 1024 * 1024  # the old retry target is still the ceiling
    assert len(sent[1]) <= len(sent[0]) // 2  # and a retry never asks for more than half of what was refused


@pytest.mark.asyncio
async def test_resize_that_reclaims_nothing_does_not_resend(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm, sent = _recording_llm([])

    async def no_progress(prepared, scale_info, **kwargs):
        return sent[0]  # as when Pillow is missing: the resize hands back the same image

    with patch("tools.vision_tools._resize_prepared", no_progress):
        result = await _analyze(img, llm)

    assert result["success"] is False
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_non_size_error_is_not_retried(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm = AsyncMock(side_effect=Exception("401 Unauthorized"))

    result = await _analyze(img, llm)

    assert result["success"] is False
    assert llm.call_count == 1


# Errors the broad _is_image_size_error accepts (through "invalid_request", "image_url" or a "413" inside an id) but
# that say nothing about size: for a payload at or under 5 MB they must cost one call, not a ladder of image calls.
NOT_ABOUT_SIZE = [
    "Error code: 400 - {'error': {'type': 'invalid_request_error', 'message': 'This model does not support image input'}}",
    "Error code: 400 - {'error': {'type': 'invalid_request_error', 'code': 'content_policy_violation'}}",
    "Error code: 500 - internal error (request id: req_8f413a)",
    "Error code: 400 - {'error': {'type': 'invalid_request_error', 'message': 'Invalid image_url'}}",
]
# Errors that state a size limit, with no 5 MB payload to hide behind.
STATES_A_SIZE_LIMIT = [
    "HTTP 413: Payload Too Large",
    "Error code: 413 - {'error': {'message': 'Request Entity Too Large'}}",
    "Error code: 400 - {'error': {'type': 'invalid_request_error', 'message': 'image exceeds 5 MB maximum'}}",
    "request_too_large: the request body is over the size limit",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", NOT_ABOUT_SIZE)
async def test_error_that_is_not_about_size_costs_one_call_under_five_megabytes(tmp_path, message):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)  # ~2.5 MB of base64
    llm = AsyncMock(side_effect=Exception(message))

    result = await _analyze(img, llm)

    assert result["success"] is False
    assert llm.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("message", STATES_A_SIZE_LIMIT)
async def test_error_that_states_a_size_limit_walks_the_ladder_under_five_megabytes(tmp_path, message):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm, sent = _recording_llm([Exception(message), _response()])

    result = await _analyze(img, llm)

    assert result["success"] is True
    assert len(sent) == 2
    assert len(sent[1]) < len(sent[0])


@pytest.mark.asyncio
async def test_generic_invalid_request_over_five_megabytes_keeps_its_single_retry(tmp_path):
    img = tmp_path / "big.png"
    _noise_png(img, 1500, 1300)  # ~7.8 MB of base64: the broad predicate still applies above 5 MB, as on main
    message = "Error code: 400 - {'error': {'type': 'invalid_request_error', 'message': 'Bad request'}}"
    llm, sent = _recording_llm([Exception(message)] * 3)

    result = await _analyze(img, llm)

    assert result["success"] is False
    assert len(sent) == 2  # one retry at <= 5 MB; the retry's own generic error is not laddered further


def test_explicit_size_error_reads_a_413_status_not_digits_in_an_id():
    err = Exception("boom")
    err.status_code = 413
    assert _is_explicit_size_error(err)
    assert not _is_explicit_size_error(Exception("Error code: 500 (request id: req_8f413a)"))


@pytest.mark.parametrize("message", ["connection reset by peer", "Connection refused", "proxy error: upstream unavailable"])
def test_transport_failures_are_not_mistaken_for_size_errors(message):
    assert not _is_image_size_error(Exception(message))


@pytest.mark.asyncio
async def test_scale_note_describes_the_payload_that_succeeded(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm, sent = _recording_llm([Exception(SIZE_REJECTION), Exception(SIZE_REJECTION), _response()])
    rungs = [
        ("data:image/jpeg;base64," + "A" * 900_000, {"orig_width": 900, "orig_height": 700, "new_width": 450, "new_height": 350}),
        ("data:image/jpeg;base64," + "A" * 450_000, {}),  # the next rung keeps every pixel: no downscale to disclose
    ]

    async def fake_resize(prepared, scale_info, **kwargs):
        url, scale = rungs.pop(0)
        scale_info.update(scale)
        return url

    with patch("tools.vision_tools._resize_prepared", fake_resize):
        result = await _analyze(img, llm)

    assert result["success"] is True
    assert len(sent) == 3
    assert "scale_note" not in result
