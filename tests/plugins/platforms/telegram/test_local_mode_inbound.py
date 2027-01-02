"""Inbound attachments in local Bot API mode are copied from disk, not buffered in memory.

With ``telegram-bot-api --local`` getFile answers with an absolute path on this machine and
``extra.base_url`` raises the inbound limit to 2 GiB; ``File.download_as_bytearray()`` would hold
such a file in memory twice before writing it to the cache.
"""

import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram.adapter import TelegramAdapter

PAYLOAD = b"local bot api payload " * 4096
TEXT = b"plain text from a local file\n"


def _local_file_obj(path: Path):
    """A Telegram File as a ``--local`` server reports it: ``file_path`` is an absolute path."""
    async def to_drive(custom_path=None, **_kwargs):
        if custom_path is None:
            return path
        shutil.copyfile(path, custom_path)
        return Path(custom_path)

    f = AsyncMock()
    f.file_path = str(path)
    f.download_as_bytearray = AsyncMock(return_value=bytearray(path.read_bytes()))
    f.download_to_drive = AsyncMock(side_effect=to_drive)
    return f


def _message():
    msg = MagicMock()
    msg.message_id = 42
    msg.text = ""
    msg.caption = None
    msg.date = None
    msg.photo = msg.video = msg.video_note = msg.audio = msg.voice = msg.sticker = msg.document = None
    msg.media_group_id = None
    msg.chat = MagicMock()
    msg.chat.id = 100
    msg.chat.type = "private"
    msg.chat.title = None
    msg.chat.full_name = "Test User"
    msg.from_user = MagicMock()
    msg.from_user.id = 1
    msg.from_user.full_name = "Test User"
    msg.message_thread_id = None
    msg.reply_text = AsyncMock()
    return msg


def _attach(msg, kind, file_obj, size):
    if kind in ("native-video", "voice"):
        media = MagicMock()
        media.file_size = size
        media.get_file = AsyncMock(return_value=file_obj)
        setattr(msg, "video" if kind == "native-video" else "voice", media)
        return
    doc = MagicMock()
    doc.file_name, doc.mime_type = {
        "document": ("archive.zip", "application/zip"),
        "video-document": ("clip.mp4", "video/mp4"),
        "text-document": ("notes.txt", "text/plain"),
    }[kind]
    doc.file_size = size
    doc.get_file = AsyncMock(return_value=file_obj)
    msg.document = doc


@pytest.fixture()
def local_adapter():
    config = PlatformConfig(enabled=True, token="fake-token", extra={
        "base_url": "http://127.0.0.1:8081/bot",
        "base_file_url": "http://127.0.0.1:8081/file/bot",
        "local_mode": True,
    })
    a = TelegramAdapter(config)
    a.handle_message = AsyncMock()
    a._is_callback_user_authorized = lambda user_id, **_kw: True
    return a


@pytest.fixture(autouse=True)
def _redirect_cache(tmp_path, monkeypatch):
    for name, folder in (("DOCUMENT_CACHE_DIR", "doc_cache"), ("VIDEO_CACHE_DIR", "video_cache"),
                         ("AUDIO_CACHE_DIR", "audio_cache")):
        monkeypatch.setattr(f"gateway.platforms.base.{name}", tmp_path / folder)


async def _receive(adapter, tmp_path, kind, payload, name):
    stored = tmp_path / "bot-api-files" / name
    stored.parent.mkdir()
    stored.write_bytes(payload)
    file_obj = _local_file_obj(stored)
    msg = _message()
    _attach(msg, kind, file_obj, len(payload))
    update = MagicMock()
    update.message = update.effective_message = msg
    await adapter._handle_media_message(update, MagicMock())
    return stored, file_obj, adapter.handle_message.call_args[0][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, name, expected_type", [
    ("document", "file_0.zip", MessageType.DOCUMENT),
    ("video-document", "file_0.mp4", MessageType.VIDEO),
    ("native-video", "file_0.mp4", MessageType.VIDEO),
    ("voice", "file_0.oga", MessageType.VOICE),
])
async def test_local_mode_attachment_is_cached_without_buffering(local_adapter, tmp_path, caplog, kind, name, expected_type):
    with caplog.at_level("INFO"):
        stored, file_obj, event = await _receive(local_adapter, tmp_path, kind, PAYLOAD, name)

    assert f"from the local Bot API disk ({len(PAYLOAD)} bytes)" in caplog.text

    assert event.message_type == expected_type
    assert len(event.media_urls) == 1
    cached = Path(event.media_urls[0])
    assert cached != stored, "the Bot API server's own file must not be handed out as the cache entry"
    assert cached.read_bytes() == PAYLOAD
    if kind != "document":  # cache_document_from_bytes writes with the umask, the other kinds owner-only
        assert cached.stat().st_mode & 0o777 == 0o600
    assert stored.read_bytes() == PAYLOAD, "the server's file must be left in place"
    file_obj.download_as_bytearray.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_mode_text_document_is_still_injected(local_adapter, tmp_path):
    _stored, file_obj, event = await _receive(local_adapter, tmp_path, "text-document", TEXT, "file_1.txt")

    assert "plain text from a local file" in event.text
    assert event.media_text_inlined == [True]
    file_obj.download_as_bytearray.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_mode_video_over_the_cap_is_refused_and_leaves_no_file(local_adapter, tmp_path, monkeypatch):
    # Above the 64 KiB read for classification, below the file: the refusal comes from the file size.
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: 80 * 1024)

    _stored, file_obj, event = await _receive(local_adapter, tmp_path, "native-video", PAYLOAD, "file_2.mp4")

    assert not event.media_urls
    assert "could not be downloaded" in (event.text or "")
    assert os.listdir(tmp_path / "video_cache") == []
    file_obj.download_as_bytearray.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_bot_api_root_file_is_copied_without_reading_it_whole(local_adapter, tmp_path, monkeypatch):
    # The server reports its own path; extra.local_bot_api_root says where its storage is mounted here.
    root = tmp_path / "mounted"
    stored = root / "123:abc" / "videos" / "file_3.mp4"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(PAYLOAD)
    local_adapter.config.extra["local_bot_api_root"] = str(root)
    file_obj = _local_file_obj(stored)
    file_obj.file_path = "/var/lib/telegram-bot-api/123:abc/videos/file_3.mp4"
    msg = _message()
    _attach(msg, "native-video", file_obj, len(PAYLOAD))
    update = MagicMock()
    update.message = update.effective_message = msg
    read_bytes = Path.read_bytes

    def no_whole_read(self):
        assert root not in self.parents, "a local Bot API file must not be read into memory"
        return read_bytes(self)
    monkeypatch.setattr(Path, "read_bytes", no_whole_read)

    await local_adapter._handle_media_message(update, MagicMock())

    monkeypatch.undo()
    event = local_adapter.handle_message.call_args[0][0]
    assert Path(event.media_urls[0]).read_bytes() == PAYLOAD
    file_obj.download_as_bytearray.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_mode_observed_image_over_the_cap_leaves_a_note_and_no_file(local_adapter, tmp_path, monkeypatch):
    # Above the 64 KiB read for classification, below the file: the head passes, the whole file does not.
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: 80 * 1024)
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "image_cache")
    stored = tmp_path / "file_4.png"
    stored.write_bytes(b"\x89PNG\r\n\x1a\n" + PAYLOAD)
    file_obj = _local_file_obj(stored)
    msg = _message()
    _attach(msg, "document", file_obj, stored.stat().st_size)
    msg.document.file_name, msg.document.mime_type = "scan.png", "image/png"
    event = MessageEvent(text="look")

    await local_adapter._cache_observed_media(msg, event)

    assert "could not be read, not cached" in event.text
    assert not event.media_urls
    assert os.listdir(tmp_path / "image_cache") == []
    file_obj.download_as_bytearray.assert_not_awaited()
