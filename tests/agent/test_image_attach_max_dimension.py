"""``vision.attach_max_dimension``: opt-in downscale of attached images (0 = native bytes)."""

import base64
import io
import os

import pytest

PIL = pytest.importorskip("PIL.Image")

from agent.image_replay import retain_tool_image
from agent.image_routing import _file_to_data_url
from gateway.session_api_media import commit_api_images, restore_api_images
from tests.agent.test_image_replay import _config, _live_turn, _rebuilt_request
from tests.gateway.fixtures.storage_handles import close_storage_handles


def _bytes(img, fmt="PNG", **save):
    out = io.BytesIO()
    img.save(out, fmt, **save)
    return out.getvalue()


def _native(data, mime="image/png"):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _decoded(url):
    return PIL.open(io.BytesIO(base64.b64decode(url.partition(",")[2])))


def _image_url(row):
    return next(p["image_url"]["url"] for p in row["content"] if p["type"] == "image_url")


def _screenshot():
    return _bytes(PIL.effect_noise((110, 240), 60).convert("RGB").resize((1100, 2400)))


def test_capped_attachment_fits_both_limits_and_replays_byte_identical(tmp_path):
    _config(attach_max_dimension=1568)
    data = _screenshot()
    live, path = _live_turn(tmp_path, "shot.png", "What does this say?", data)

    url = _image_url(live)
    assert url.startswith("data:image/jpeg;base64,") and len(url) <= 256 * 1024
    assert _decoded(url).size == (550, 1200)
    assert path.read_bytes() == data
    assert _rebuilt_request(tmp_path, [live])[0]["content"] == live["content"]


@pytest.mark.parametrize("cap", [0, 2400, -1, "1568px", True])
def test_image_within_the_cap_or_without_a_usable_cap_keeps_its_bytes(tmp_path, cap):
    _config(attach_max_dimension=cap)
    data = _screenshot()
    live, _ = _live_turn(tmp_path, "shot.png", "What does this say?", data)

    assert _image_url(live) == _native(data)
    assert _rebuilt_request(tmp_path, [live])[0]["content"] == live["content"]


def test_only_the_bytes_already_read_are_encoded(tmp_path):
    """A replay hands over verified bytes: the file may be gone or changed by then."""
    _config(attach_max_dimension=1568)
    url = _file_to_data_url(tmp_path / "gone.png", _screenshot())
    assert url and max(_decoded(url).size) <= 1568


def test_exhausted_byte_budget_sends_the_smallest_attempt_within_the_cap(tmp_path):
    """Random 2 px blocks stay random at half size, and the ladder's 64 px floor leaves no smaller step."""
    _config(attach_max_dimension=8000, embed_target_bytes=64 * 1024)
    data = _bytes(PIL.frombytes("RGB", (8000, 64), os.urandom(8000 * 64 * 3)).resize((16000, 128), PIL.NEAREST))
    live, _ = _live_turn(tmp_path, "strip.png", "What is this?", data)

    url = _image_url(live)
    assert _decoded(url).size == (8000, 64)
    assert 64 * 1024 < len(url) < len(_native(data))
    assert _rebuilt_request(tmp_path, [live])[0]["content"] == live["content"]


@pytest.mark.parametrize("data", [
    _bytes(PIL.new("RGB", (20000, 100), "white")),  # the 64 px floor keeps the long edge over the cap
    _screenshot()[:100_000],  # a cut-off upload still has a readable header
], ids=["thin-strip", "truncated"])
def test_image_that_cannot_be_capped_goes_out_native(tmp_path, data):
    _config(attach_max_dimension=1568)
    live, _ = _live_turn(tmp_path, "odd.png", "What is this?", data)
    assert _image_url(live) == _native(data)


def test_capped_phone_photo_is_upright(tmp_path):
    _config(attach_max_dimension=1000)
    upright = PIL.new("RGB", (1200, 1600), "blue")
    upright.paste("red", (0, 0, 1200, 800))
    exif = PIL.Exif()
    exif[0x0112] = 6  # stored a quarter turn off, as phones do
    data = _bytes(upright.transpose(PIL.Transpose.ROTATE_90), "JPEG", exif=exif)
    live, _ = _live_turn(tmp_path, "photo.jpg", "What is this?", data)

    with _decoded(_image_url(live)) as sent:
        assert sent.size == (600, 800)
        red, _, blue = sent.getpixel((300, 100))
        assert red > 200 and blue < 50


def test_images_sent_without_the_cap_replay_without_it(tmp_path):
    """A tool image keeps the size its scale note describes; an API client's inline image went out as sent."""
    _config(attach_max_dimension=1568)
    data = _screenshot()
    shown, hint = retain_tool_image(_native(data))
    assert shown == _native(data) and hint

    parts = [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": _native(data)}}]
    live = {"role": "user", "content": restore_api_images(parts, commit_api_images(parts))}
    assert _rebuilt_request(tmp_path, [live])[0]["content"] == live["content"]
