"""Inbound SimpleX inline images and stalled-transfer preview fallbacks."""
import asyncio
import base64
import copy
import logging
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageType
from plugins.platforms.simplex import adapter as _simplex

OWNER, STRANGER = 4, 9
_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)
_PNG_DATA_URI = "data:image/png;base64," + base64.b64encode(_PNG_BYTES).decode("ascii")


def _image_item(contact_id, *, image, text="", file_block=None):
    chat_item = {
        "chatDir": {"type": "directRcv"},
        "meta": {"itemTs": "2026-01-01T00:00:00Z"},
        "content": {"type": "rcvMsgContent", "msgContent": {"type": "image", "text": text, "image": image}},
    }
    if file_block is not None:
        chat_item["file"] = file_block
    return {
        "chatInfo": {"type": "direct", "contact": {"contactId": contact_id, "localDisplayName": "someone"}},
        "chatItem": chat_item,
    }


@pytest.fixture
def simplex(tmp_path, monkeypatch):
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "SIMPLEX_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", str(OWNER))
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")

    platform = Platform("simplex")
    adapter = _simplex.SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://127.0.0.1:1"}))
    adapter._file_wait_seconds = 0.02
    events = []

    async def send(_command):
        return True

    async def capture(event):
        events.append(event)

    adapter._send_fire_and_forget = send
    adapter.handle_message = capture
    adapter._enqueue_text_event = events.append
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: adapter.config})
    runner.adapters = {platform: adapter}
    runner.pairing_store = PairingStore()
    adapter.set_authorization_check(runner._make_adapter_auth_check(platform))
    return adapter, events


@pytest.mark.asyncio
async def test_valid_inline_png_is_cached_and_delivered_as_photo(simplex, tmp_path, monkeypatch):
    adapter, events = simplex
    cached = tmp_path / "inline.png"

    async def fake_cache(data, ext):
        assert data == _PNG_BYTES
        assert ext == ".png"
        cached.write_bytes(data)
        return str(cached)

    monkeypatch.setattr(_simplex, "cache_image_from_bytes_async", fake_cache)

    await adapter._handle_chat_item(_image_item(OWNER, image=_PNG_DATA_URI, text="look"))
    assert len(events) == 1
    ev = events[0]
    assert ev.message_type == MessageType.PHOTO
    assert ev.media_urls == [str(cached)]
    assert ev.media_types == ["image/png"]
    assert ev.text == "look"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_uri",
    [
        "data:image/png;base64," + "A" * (_simplex._INLINE_IMAGE_MAX_B64 + 4),
        "data:image/png;base64,!!!not-base64!!!",
        "data:image/png;base64," + base64.b64encode(b"not-an-image").decode("ascii"),
        "data:image/png;base64," + base64.urlsafe_b64encode(_PNG_BYTES + b"\xfb\xff").decode("ascii"),
        "",
    ],
    ids=["oversized", "invalid_b64", "bad_magic", "urlsafe_b64", "empty"],
)
@pytest.mark.parametrize("caption", ["", "see chart"])
async def test_unreadable_inline_image_appends_note_even_with_caption(simplex, caplog, bad_uri, caption):
    adapter, events = simplex
    with caplog.at_level(logging.INFO, logger=_simplex.logger.name):
        await adapter._handle_chat_item(_image_item(OWNER, image=bad_uri, text=caption))
    assert len(events) == 1
    ev = events[0]
    assert ev.media_urls == []
    assert _simplex._UNREADABLE_IMAGE_NOTE in ev.text
    if caption:
        assert ev.text == f"{caption}\n{_simplex._UNREADABLE_IMAGE_NOTE}"
    else:
        assert ev.text == _simplex._UNREADABLE_IMAGE_NOTE
    if bad_uri:
        assert bad_uri not in caplog.text


@pytest.mark.asyncio
async def test_unauthorized_sender_inline_image_is_not_decoded(simplex, monkeypatch):
    adapter, events = simplex
    called = False

    async def fake_cache(_data, _ext):
        nonlocal called
        called = True
        return "unused.png"

    monkeypatch.setattr(_simplex, "cache_image_from_bytes_async", fake_cache)

    await adapter._handle_chat_item(_image_item(STRANGER, image=_PNG_DATA_URI, text="hi"))
    assert called is False
    assert len(events) == 1
    assert events[0].media_urls == []


@pytest.mark.asyncio
async def test_stalled_captionless_photo_delivers_preview_then_late_full_file_attachment_only(
    simplex, tmp_path, monkeypatch
):
    adapter, events = simplex
    cached = tmp_path / "preview.png"
    full_file = tmp_path / "full.jpg"
    full_file.write_bytes(b"\xff\xd8\xfffull")

    async def fake_cache(data, ext):
        cached.write_bytes(data)
        return str(cached)

    monkeypatch.setattr(_simplex, "cache_image_from_bytes_async", fake_cache)

    got_preview = asyncio.Event()
    orig_capture = adapter.handle_message

    async def wait_capture(event):
        await orig_capture(event)
        got_preview.set()

    adapter.handle_message = wait_capture

    item = _image_item(
        OWNER,
        image=_PNG_DATA_URI,
        text="",
        file_block={"fileId": 77, "fileName": "full.jpg", "fileStatus": {"type": "rcvAccepted"}},
    )
    await adapter._handle_chat_item(copy.deepcopy(item))
    assert events == []

    await asyncio.wait_for(got_preview.wait(), timeout=5.0)
    assert len(events) == 1
    assert events[0].message_type == MessageType.PHOTO
    assert events[0].media_urls == [str(cached)]
    assert events[0].text == _simplex._PREVIEW_MISSING_FILE_NOTE

    await adapter._on_rcv_file_complete(
        {
            "rcvFileTransfer": {"fileId": 77, "fileSource": {"filePath": str(full_file)}},
            "chatItem": copy.deepcopy(item),
        }
    )
    assert len(events) == 2
    assert events[1].media_urls == [str(full_file)]
    assert events[1].text == ""
    assert Path(events[1].media_urls[0]).exists()


@pytest.mark.asyncio
async def test_stalled_captionless_photo_with_empty_preview_delivers_unreadable_note(simplex):
    adapter, events = simplex
    got_note = asyncio.Event()
    orig_enqueue = adapter._enqueue_text_event

    def wait_enqueue(event):
        orig_enqueue(event)
        got_note.set()

    adapter._enqueue_text_event = wait_enqueue
    item = _image_item(
        OWNER,
        image="",
        text="",
        file_block={"fileId": 88, "fileName": "full.jpg", "fileStatus": {"type": "rcvAccepted"}},
    )
    await adapter._handle_chat_item(copy.deepcopy(item))
    await asyncio.wait_for(got_note.wait(), timeout=5.0)

    assert len(events) == 1
    assert events[0].media_urls == []
    assert events[0].text == _simplex._UNREADABLE_IMAGE_NOTE


@pytest.mark.asyncio
async def test_preview_of_a_cancelled_transfer_is_labelled_as_a_preview(simplex, tmp_path, monkeypatch):
    adapter, events = simplex
    cached = tmp_path / "preview.png"

    async def fake_cache(data, _ext):
        cached.write_bytes(data)
        return str(cached)

    monkeypatch.setattr(_simplex, "cache_image_from_bytes_async", fake_cache)
    await adapter._handle_chat_item(_image_item(
        OWNER,
        image=_PNG_DATA_URI,
        text="look",
        file_block={"fileId": 99, "fileName": "full.jpg", "fileStatus": {"type": "rcvCancelled"}},
    ))
    assert [e.media_urls for e in events] == [[str(cached)]]
    assert events[0].text == f"look\n{_simplex._PREVIEW_MISSING_FILE_NOTE}"
