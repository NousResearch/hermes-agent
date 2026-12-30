"""Inbound attachments in local Bot API mode are copied from disk, not buffered in memory.

With ``telegram-bot-api --local`` getFile answers with an absolute path on this machine and
``extra.base_url`` raises the inbound limit to 2 GiB; ``File.download_as_bytearray()`` would hold
such a file in memory twice before writing it to the cache.
"""

import errno
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_rich_media import attach_rich_media
from plugins.platforms.telegram.telegram_voice_mention import admit_media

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
    if kind == "photo":
        msg.photo = [MagicMock(file_size=size, get_file=AsyncMock(return_value=file_obj))]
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


async def _receive(adapter, tmp_path, kind, payload, name, declared=None):
    stored = tmp_path / "bot-api-files" / name
    stored.parent.mkdir()
    stored.write_bytes(payload)
    file_obj = _local_file_obj(stored)
    msg = _message()
    _attach(msg, kind, file_obj, len(payload) if declared is None else declared)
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

    _stored, file_obj, event = await _receive(local_adapter, tmp_path, "native-video", PAYLOAD, "file_2.mp4", declared=1024)

    assert not event.media_urls
    assert "Ask the user to send a smaller file" in event.text
    event.raw_message.reply_text.assert_not_awaited()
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
    _attach(msg, "document", file_obj, 1024)
    msg.document.file_name, msg.document.mime_type = "scan.png", "image/png"
    event = MessageEvent(text="look")

    await local_adapter._cache_observed_media(msg, event)

    assert "could not be read, not cached" in event.text
    assert not event.media_urls
    assert os.listdir(tmp_path / "image_cache") == []
    file_obj.download_as_bytearray.assert_not_awaited()


CAP = 80 * 1024
OVER_CAP = CAP + 1


@pytest.fixture()
def media_cap(monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: CAP)


def _source_of(msg):
    return msg.video or msg.voice or msg.document or msg.photo[-1]


async def _receive_declared(adapter, tmp_path, kind, size, *, name=None, mime=None):
    stored = tmp_path / "file.bin"
    stored.write_bytes(TEXT)
    msg = _message()
    _attach(msg, kind, _local_file_obj(stored), size)
    if name:
        msg.document.file_name, msg.document.mime_type = name, mime
    update = MagicMock()
    update.message = update.effective_message = msg
    await adapter._handle_media_message(update, MagicMock())
    return _source_of(msg), adapter.handle_message.call_args[0][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, name, mime", [
    ("native-video", None, None), ("voice", None, None), ("document", "clip.mov", ""),
    ("document", "scan.png", "image/png"), ("document", "talk", "audio/mpeg"), ("document", "talk.mp3", None),
    ("photo", None, None)])
async def test_media_declared_over_the_cap_is_not_fetched(local_adapter, media_cap, tmp_path, kind, name, mime):
    source, event = await _receive_declared(local_adapter, tmp_path, kind, OVER_CAP, name=name, mime=mime)

    source.get_file.assert_not_awaited()
    assert not event.media_urls
    # The same file would be refused again: the user is not asked to retry, the agent asks for a smaller one.
    assert "Ask the user to send a smaller file" in event.text
    event.raw_message.reply_text.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, size", [("native-video", CAP), ("document", OVER_CAP), ("svg", OVER_CAP)])
async def test_media_at_the_cap_and_plain_documents_are_still_fetched(local_adapter, media_cap, tmp_path, kind, size):
    kind, name = ("document", "chart.svg") if kind == "svg" else (kind, None)  # no MIME type: cached as a document
    source, event = await _receive_declared(local_adapter, tmp_path, kind, size, name=name)

    source.get_file.assert_awaited_once()
    assert len(event.media_urls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["native-video", "voice"])
@pytest.mark.parametrize("size", [None, 0, -1])
async def test_undeclared_size_is_refused_on_a_custom_server_only(local_adapter, tmp_path, kind, size):
    source, event = await _receive_declared(local_adapter, tmp_path, kind, size)
    source.get_file.assert_not_awaited()
    assert not event.media_urls and "could not be verified" in event.text

    local_adapter._max_doc_bytes = 20 * 1024 * 1024  # Telegram's own server never hands out more
    source, event = await _receive_declared(local_adapter, tmp_path, kind, size)
    source.get_file.assert_awaited_once()
    assert len(event.media_urls) == 1


@pytest.mark.asyncio
async def test_observed_media_declared_over_the_cap_leaves_a_note(local_adapter, media_cap, tmp_path):
    msg = _message()
    _attach(msg, "native-video", AsyncMock(), OVER_CAP)
    event = MessageEvent(text="look")

    await local_adapter._cache_observed_media(msg, event)

    msg.video.get_file.assert_not_awaited()
    assert "could not be read, not cached" in event.text


@pytest.mark.asyncio
@pytest.mark.parametrize("size, note", [(OVER_CAP, "Ask the user to send a smaller file"), (None, "could not be verified")])
async def test_rich_block_media_with_a_refused_size_is_not_fetched(local_adapter, media_cap, size, note):
    msg, event = _rich_video(size), MessageEvent(text="look")
    local_adapter._bot = MagicMock(get_file=AsyncMock())

    await attach_rich_media(local_adapter, msg, event)

    local_adapter._bot.get_file.assert_not_awaited()
    assert note in event.text


@pytest.mark.asyncio
async def test_rich_block_photo_without_a_size_is_fetched_like_a_sent_photo(local_adapter, tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "image_cache")
    stored = tmp_path / "file_8.png"
    stored.write_bytes(b"\x89PNG\r\n\x1a\n" + PAYLOAD)
    photo = {"type": "photo", "photo": [{"file_id": "p1"}]}
    msg, event = SimpleNamespace(rich_message={"blocks": [photo]}), MessageEvent(text="look")
    local_adapter._bot = MagicMock(get_file=AsyncMock(return_value=_local_file_obj(stored)))

    await attach_rich_media(local_adapter, msg, event)

    assert Path(event.media_urls[0]).read_bytes() == stored.read_bytes()
    assert event.message_type == MessageType.PHOTO


def _rich_video(size):
    video = {"file_id": "v1", "file_size": size}
    return SimpleNamespace(rich_message=None, api_kwargs={"rich_message": {"blocks": [{"type": "video", "video": video}]}})


@pytest.mark.asyncio
async def test_rich_block_local_file_is_copied_without_buffering(local_adapter, tmp_path):
    stored = tmp_path / "file_5.mp4"
    stored.write_bytes(PAYLOAD)
    file_obj, event = _local_file_obj(stored), MessageEvent(text="look")
    local_adapter._bot = MagicMock(get_file=AsyncMock(return_value=file_obj))

    await attach_rich_media(local_adapter, _rich_video(len(PAYLOAD)), event)

    assert Path(event.media_urls[0]).read_bytes() == PAYLOAD
    file_obj.download_as_bytearray.assert_not_awaited()


@pytest.mark.asyncio
async def test_spoken_mention_check_does_not_fetch_a_voice_note_over_the_cap(local_adapter, media_cap):
    local_adapter._should_process_message = lambda _msg, spoken_mention=False: spoken_mention
    local_adapter._mention_patterns = [re.compile("hermes")]
    local_adapter.config.extra["voice_mention_patterns"] = True
    msg = _message()
    _attach(msg, "voice", AsyncMock(), OVER_CAP)

    assert await admit_media(local_adapter, msg) is None
    msg.voice.get_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_spoken_mention_check_copies_a_local_voice_note_without_buffering(local_adapter, tmp_path, monkeypatch):
    local_adapter._should_process_message = lambda _msg, spoken_mention=False: spoken_mention
    local_adapter._mention_patterns = [re.compile("hermes")]
    local_adapter.config.extra["voice_mention_patterns"] = True
    monkeypatch.setattr("plugins.platforms.telegram.telegram_voice_mention.spoken_mention_clips",
                        AsyncMock(side_effect=lambda paths, *_args, **_kw: paths))
    stored = tmp_path / "file_6.oga"
    stored.write_bytes(PAYLOAD)
    file_obj, msg = _local_file_obj(stored), _message()
    _attach(msg, "voice", file_obj, len(PAYLOAD))

    read_bytes = Path.read_bytes

    def no_whole_read(self):
        assert self != stored, "a local Bot API file must not be read into memory"
        return read_bytes(self)
    monkeypatch.setattr(Path, "read_bytes", no_whole_read)

    [clip] = await admit_media(local_adapter, msg)

    assert clip.endswith(".ogg") and Path(clip).read_bytes() == PAYLOAD
    file_obj.download_as_bytearray.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_copy_that_fails_halfway_is_retried_and_leaves_one_file(local_adapter, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.FETCH_RETRY_DELAYS", (0, 0))
    failures, copyfile = [OSError(5, "Input/output error", "/srv/123:abc/file_7.mp4")], shutil.copyfile

    def flaky_copy(src, dst):
        if failures:
            Path(dst).write_bytes(PAYLOAD[:10])
            raise failures.pop()
        return copyfile(src, dst)
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.shutil.copyfile", flaky_copy)

    _stored, _file_obj, event = await _receive(local_adapter, tmp_path, "native-video", PAYLOAD, "file_7.mp4")

    assert not failures and Path(event.media_urls[0]).read_bytes() == PAYLOAD
    assert len(os.listdir(tmp_path / "video_cache")) == 1
    assert "/srv/" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("over_http", [False, True])
async def test_a_copy_retry_asks_the_server_for_the_file_again(local_adapter, tmp_path, monkeypatch, over_http):
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.FETCH_RETRY_DELAYS", (0, 0))
    stale, moved = tmp_path / "file_9.mp4", tmp_path / "moved.mp4"
    stale.write_bytes(PAYLOAD)
    moved.write_bytes(PAYLOAD)
    first, second = _local_file_obj(stale), _local_file_obj(moved)
    if over_http:
        second.file_path = "videos/file_9.mp4"
    msg, copyfile = _message(), shutil.copyfile
    _attach(msg, "native-video", first, len(PAYLOAD))
    msg.video.get_file = AsyncMock(side_effect=[first, second])

    def copy_after_move(src, dst):
        stale.unlink(missing_ok=True)  # the server moved it after the lookup
        return copyfile(src, dst)
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.shutil.copyfile", copy_after_move)

    await local_adapter._handle_media_message(MagicMock(message=msg, effective_message=msg), MagicMock())

    event = local_adapter.handle_message.call_args[0][0]
    assert Path(event.media_urls[0]).read_bytes() == PAYLOAD
    assert second.download_as_bytearray.await_count == over_http
    assert len(os.listdir(tmp_path / "video_cache")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("copy_fails_on", [1, 2])
async def test_copy_and_lookup_retries_share_one_limit(local_adapter, tmp_path, monkeypatch, caplog, copy_fails_on):
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.FETCH_RETRY_DELAYS", (0, 0))
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.shutil.copyfile",
                        MagicMock(side_effect=OSError(5, "Input/output error", "/srv/123:abc/file_11.mp4")))
    stored, msg = tmp_path / "file_11.mp4", _message()
    stored.write_bytes(PAYLOAD)
    _attach(msg, "native-video", None, len(PAYLOAD))
    down = type("ConnectError", (Exception,), {})
    lookups = [down(), down(), down(), down()]
    lookups[copy_fails_on - 1] = _local_file_obj(stored)
    msg.video.get_file = AsyncMock(side_effect=lookups)

    await local_adapter._handle_media_message(MagicMock(message=msg, effective_message=msg), MagicMock())

    assert msg.video.get_file.await_count == 3
    assert "could not be downloaded" in local_adapter.handle_message.call_args[0][0].text
    assert "/srv/" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
async def test_a_full_disk_stops_after_one_copy(local_adapter, tmp_path, monkeypatch, caplog, code):
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.FETCH_RETRY_DELAYS", (0, 0))
    copyfile = MagicMock(side_effect=OSError(code, os.strerror(code), "/srv/123:abc/file_10.mp4", None, "cached.mp4"))
    monkeypatch.setattr("plugins.platforms.telegram.telegram_media_fetch.shutil.copyfile", copyfile)

    _stored, _file_obj, event = await _receive(local_adapter, tmp_path, "native-video", PAYLOAD, "file_10.mp4")

    copyfile.assert_called_once()
    assert not event.media_urls and "could not be downloaded" in event.text
    assert "Traceback" in caplog.text and "/srv/" not in caplog.text
