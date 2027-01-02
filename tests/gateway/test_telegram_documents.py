"""
Tests for Telegram document handling in gateway/platforms/telegram.py.

Covers: document type detection, download/cache flow, size limits,
        text injection, error handling.

Note: python-telegram-bot may not be installed in the test environment.
We mock the telegram module at import time to avoid collection errors.
"""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.context_references import parse_context_references
from gateway.config import PlatformConfig
from gateway.platforms.base import (
    SendResult,
    SUPPORTED_VIDEO_TYPES,
)
from gateway.platforms.event import MessageEvent, MessageType


# ---------------------------------------------------------------------------
# Mock the telegram package if it's not installed
# ---------------------------------------------------------------------------
# Now we can safely import
from plugins.platforms.telegram.adapter import MAX_TEXT_INJECT_BYTES, TelegramAdapter
from plugins.platforms.telegram.telegram_media_fetch import cache_replied_media
from tests.waiting import async_wait_until


# ---------------------------------------------------------------------------
# Helpers to build mock Telegram objects
# ---------------------------------------------------------------------------

def _make_file_obj(data: bytes = b"hello"):
    """Create a mock Telegram File with download_as_bytearray."""
    f = AsyncMock()
    f.download_as_bytearray = AsyncMock(return_value=bytearray(data))
    f.file_path = "documents/file.pdf"
    return f


def _make_document(
    file_name="report.pdf",
    mime_type="application/pdf",
    file_size=1024,
    file_obj=None,
):
    """Create a mock Telegram Document object."""
    doc = MagicMock()
    doc.file_name = file_name
    doc.mime_type = mime_type
    doc.file_size = file_size
    doc.get_file = AsyncMock(return_value=file_obj or _make_file_obj())
    return doc


def _make_message(document=None, caption=None, media_group_id=None, photo=None):
    """Build a mock Telegram Message with the given document/photo."""
    msg = MagicMock()
    msg.message_id = 42
    msg.text = caption or ""
    msg.caption = caption
    msg.date = None
    # Media flags — all None except explicit payload
    msg.photo = photo
    msg.video = None
    msg.video_note = None
    msg.audio = None
    msg.voice = None
    msg.sticker = None
    msg.document = document
    msg.media_group_id = media_group_id
    # Chat / user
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


def _make_update(msg):
    """Wrap a message in a mock Update.

    Mirrors python-telegram-bot, where ``Update.effective_message`` resolves to
    the underlying message for DMs/groups (and to ``channel_post`` for channel
    broadcasts).  The media handler resolves via ``_effective_update_message``,
    so the mock must expose ``effective_message`` like the real object does.
    """
    update = MagicMock()
    update.message = msg
    update.effective_message = msg
    return update


def _make_video(file_obj=None):
    video = MagicMock()
    video.get_file = AsyncMock(return_value=file_obj or _make_file_obj(b"video-bytes"))
    return video


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def adapter():
    config = PlatformConfig(enabled=True, token="fake-token")
    a = TelegramAdapter(config)
    # Capture events instead of processing them
    a.handle_message = AsyncMock()
    # After PR #28494 made the empty-allowlist callback auth fail-closed
    # (and #28492 wired _is_callback_user_authorized into _should_process_message),
    # document-routing tests need to bypass the new gate so messages from fake
    # senders reach handle_message.
    a._is_callback_user_authorized = lambda user_id, **_kw: True
    return a


@pytest.fixture(autouse=True)
def _redirect_cache(tmp_path, monkeypatch):
    """Point document/video cache to tmp_path so tests don't touch ~/.hermes."""
    monkeypatch.setattr(
        "gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache"
    )
    monkeypatch.setattr(
        "gateway.platforms.base.VIDEO_CACHE_DIR", tmp_path / "video_cache"
    )
    monkeypatch.setattr(
        "gateway.platforms.base.AUDIO_CACHE_DIR", tmp_path / "audio_cache"
    )
    monkeypatch.setattr(
        "gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "image_cache"
    )


# ---------------------------------------------------------------------------
# TestDocumentTypeDetection
# ---------------------------------------------------------------------------

class TestDocumentTypeDetection:
    @pytest.mark.asyncio
    async def test_document_detected_explicitly(self, adapter):
        doc = _make_document()
        msg = _make_message(document=doc)
        update = _make_update(msg)
        await adapter._handle_media_message(update, MagicMock())
        event = adapter.handle_message.call_args[0][0]
        assert event.message_type == MessageType.DOCUMENT


# ---------------------------------------------------------------------------
# TestDocumentDownloadBlock
# ---------------------------------------------------------------------------

def _make_photo(file_obj=None):
    photo = MagicMock()
    photo.get_file = AsyncMock(return_value=file_obj or _make_file_obj(b"photo-bytes"))
    return photo


class TestDocumentDownloadBlock:
    @pytest.mark.asyncio
    async def test_caption_preserved_with_injection(self, adapter):
        content = b"file text"
        file_obj = _make_file_obj(content)
        doc = _make_document(
            file_name="doc.txt", mime_type="text/plain",
            file_size=len(content), file_obj=file_obj,
        )
        msg = _make_message(document=doc, caption="Please summarize")
        update = _make_update(msg)

        await adapter._handle_media_message(update, MagicMock())
        event = adapter.handle_message.call_args[0][0]
        assert "file text" in event.text
        assert "Please summarize" in event.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("forwarded", [True, False])
    async def test_forwarded_caption_and_file_carry_no_live_reference(self, adapter, forwarded):
        """A forwarded caption and file were written by somebody else; the sender's own stay live."""
        content = b"read @file:notes.txt now"
        doc = _make_document(file_name="todo.txt", mime_type="text/plain", file_size=len(content),
                             file_obj=_make_file_obj(content))
        msg = _make_message(document=doc, caption="see @diff too")
        msg.forward_origin = MagicMock() if forwarded else None
        await adapter._handle_media_message(_make_update(msg), MagicMock())
        event = adapter.handle_message.call_args[0][0]
        assert len(parse_context_references(event.text)) == (0 if forwarded else 2)
        assert "notes.txt now" in event.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("forwarded", [True, False])
    async def test_forwarded_text_carries_no_live_reference(self, adapter, forwarded):
        """Also when our own handle, cut out of the text, was what kept a reference apart."""
        adapter._bot = MagicMock(username="hermes_bot", id=999)
        msg = _make_message()
        msg.text = "@hermes_bot read @file:notes.txt and @@hermes_bot diff now"
        msg.caption = msg.document = None
        msg.entities = []
        msg.forward_origin = MagicMock() if forwarded else None
        adapter._cache_replied_media = AsyncMock()
        event = await adapter._build_triggered_event(msg, MagicMock(update_id=7), MessageType.TEXT)
        assert event.text.replace("\uff20", "@") == "read @file:notes.txt and @diff now"
        assert len(parse_context_references(event.text)) == (0 if forwarded else 2)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size, wording", [(10**12, "too large"), (5, "could not be downloaded")])
    async def test_a_note_names_a_file_without_a_live_reference(self, adapter, size, wording):
        """The uploader picks a file's name, and the note about it joins the sender's text."""
        doc = _make_document(file_name="@diff report @file:notes.txt x.zip", mime_type="application/zip", file_size=size)
        doc.get_file = AsyncMock(side_effect=RuntimeError("no route"))
        await adapter._handle_media_message(_make_update(_make_message(document=doc)), MagicMock())
        event = adapter.handle_message.call_args[0][0]
        assert wording in event.text and "notes.txt x.zip" in event.text
        assert parse_context_references(event.text) == []



    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content, inlined",
        [
            (b"small text", True),
            (b"x" * MAX_TEXT_INJECT_BYTES, True),
            (b"x" * (MAX_TEXT_INJECT_BYTES + 1), False),
            (b"x" * (200 * 1024), False),
        ],
        ids=["small", "cap", "cap-plus-one", "large"])
    async def test_document_marks_media_text_inlined(self, adapter, content, inlined):
        """The per-attachment flag must track whether the text was injected, so the document
        note never claims the content is inlined when the >100 KB gate skipped it."""
        doc = _make_document(
            file_name="notes.txt", mime_type="text/plain",
            file_size=len(content), file_obj=_make_file_obj(content),
        )
        await adapter._handle_media_message(_make_update(_make_message(document=doc)), MagicMock())
        event = adapter.handle_message.call_args[0][0]
        assert ("[Content of" in event.text) is inlined
        assert event.media_text_inlined == [inlined]


    @pytest.mark.asyncio
    async def test_document_cache_failure_replies_and_signals_agent(self, adapter):
        """A failed document download must surface on BOTH ends, not silently.

        Regression for #23045 Bug 2: a CDN download/cache failure used to log a
        warning and fall through to an empty agent turn — user thinks the file
        arrived, agent sees nothing. Now the user gets a Telegram reply AND the
        agent's event.text carries an attempted-attachment notice.
        """
        doc = _make_document(file_name="notes.md", mime_type="text/markdown", file_size=100)
        doc.get_file = AsyncMock(side_effect=RuntimeError("Telegram CDN down"))
        msg = _make_message(document=doc)
        update = _make_update(msg)

        await adapter._handle_media_message(update, MagicMock())

        # 1. User is told the download failed, with the filename + exception type.
        msg.reply_text.assert_awaited_once()
        reply = msg.reply_text.await_args.args[0]
        assert "notes.md" in reply
        assert "RuntimeError" in reply

        # 2. The agent still gets a turn, but event.text now carries a notice so
        #    it knows an attachment was attempted and failed (not a silent empty turn).
        adapter.handle_message.assert_called_once()
        event = adapter.handle_message.call_args[0][0]
        assert event.media_urls == []  # nothing cached
        assert "could not be downloaded" in (event.text or "")
        assert "notes.md" in (event.text or "")


    @pytest.mark.asyncio
    async def test_voice_cache_failure_replies_and_signals_agent(self, adapter):
        """Same fail-closed contract applies to the voice site (#23045 Bug 2 class)."""
        msg = _make_message()
        msg.voice = MagicMock()
        msg.voice.file_size = 100
        msg.voice.get_file = AsyncMock(side_effect=RuntimeError("CDN down"))
        update = _make_update(msg)

        await adapter._handle_media_message(update, MagicMock())

        msg.reply_text.assert_awaited_once()
        adapter.handle_message.assert_called_once()
        event = adapter.handle_message.call_args[0][0]
        assert "could not be downloaded" in (event.text or "")

    @pytest.mark.asyncio
    async def test_video_note_failure_reply_is_localized(self, adapter, monkeypatch):
        monkeypatch.setenv("HERMES_LANGUAGE", "de")
        msg = _make_message()
        msg.video_note = _make_video()
        msg.video_note.file_size = 100
        msg.video_note.get_file = AsyncMock(side_effect=RuntimeError("CDN down"))

        await adapter._handle_media_message(_make_update(msg), MagicMock())

        reply = str(msg.reply_text.await_args)
        assert "Videodatei" in reply and "video note" not in reply
        assert "send a video note" in adapter.handle_message.call_args[0][0].text


class TestVideoDownloadBlock:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("attr", ["video", "video_note"])
    async def test_native_video_is_cached(self, adapter, attr):
        file_obj = _make_file_obj(b"fake-mp4")
        file_obj.file_path = f"{attr}s/clip.mp4"
        msg = _make_message()
        setattr(msg, attr, _make_video(file_obj))
        update = _make_update(msg)

        await adapter._handle_media_message(update, MagicMock())
        event = adapter.handle_message.call_args[0][0]
        assert event.message_type == MessageType.VIDEO
        assert len(event.media_urls) == 1
        assert os.path.exists(event.media_urls[0])
        assert event.media_types == [SUPPORTED_VIDEO_TYPES[".mp4"]]

    def test_media_handler_accepts_video_notes(self, adapter):
        class _Names:  # filter stand-in: | collects names; & and ~ only need to compose
            def __init__(self, *names):
                self.names = set(names)

            def __or__(self, other):
                return _Names(*self.names, *other.names)

            __and__ = __or__

            def __invert__(self):
                return self

        class _Filter(_Names):  # base of the adapter's own filters (rich_message)
            def __init__(self, name):
                super().__init__(name)

        fake_filters = SimpleNamespace(
            **{name: _Names(name) for name in ("TEXT", "COMMAND", "LOCATION", "VENUE", "CONTACT", "PHOTO", "VIDEO",
                                                "VIDEO_NOTE", "AUDIO", "VOICE")},
            Document=SimpleNamespace(ALL=_Names("DOCUMENT")), Sticker=SimpleNamespace(ALL=_Names("STICKER")),
            Dice=SimpleNamespace(ALL=_Names("DICE")), StatusUpdate=None, MessageFilter=_Filter)
        registered = {}
        with patch.multiple("plugins.platforms.telegram.adapter", filters=fake_filters,
                            TelegramMessageHandler=lambda flt, callback: registered.setdefault(callback, flt)):
            adapter._register_handlers(MagicMock())
        assert {"VIDEO", "VIDEO_NOTE"} <= registered[adapter._handle_media_message].names

    @pytest.mark.asyncio
    async def test_reply_to_a_video_note_caches_it(self, adapter):
        file_obj = _make_file_obj(b"fake-mp4")
        file_obj.file_path = "video_notes/file_1.mp4"
        replied = _make_message()
        replied.video_note = _make_video(file_obj)
        replied.video_note.file_size = 1024
        msg = _make_message()
        msg.reply_to_message = replied
        event = MessageEvent(text="what is in this?", message_type=MessageType.TEXT)

        await adapter._cache_replied_media(msg, event)
        assert event.message_type == MessageType.VIDEO
        assert event.media_types == ["video/mp4"]
        assert os.path.exists(event.media_urls[0])


# ---------------------------------------------------------------------------
# TestMediaGroups — media group (album) buffering
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestImageDocuments — photos sent "as a file" (uncompressed)
# ---------------------------------------------------------------------------

_HEIC_BYTES = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 64


class TestImageDocuments:
    """iOS sends uncompressed photos as HEIC documents; they must reach the agent
    as images instead of "could not be read as an image"."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("file_name,mime_type,ext", [
        ("IMG_0001.HEIC", "image/heic", ".heic"),
        (None, "image/heic", ".heic"),
        ("IMG_0002.HEIF", "image/heif", ".heif"),
    ])
    async def test_heic_document_is_cached_as_image(self, adapter, file_name, mime_type, ext):
        doc = _make_document(file_name=file_name, mime_type=mime_type,
                             file_size=len(_HEIC_BYTES), file_obj=_make_file_obj(_HEIC_BYTES))
        msg = _make_message(document=doc)

        await adapter._handle_media_message(_make_update(msg), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count, timeout=5)

        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.message_type == MessageType.PHOTO
        assert len(event.media_urls) == 1 and event.media_urls[0].endswith(ext)
        assert event.media_types == [mime_type]
        assert "could not be read" not in (event.text or "")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", [
        b"<!DOCTYPE html><html>error</html>",
        b"\x00\x00\x00\x18ftypheic",  # 12-byte stub: the box claims 24 bytes
        b"abcdftypheic is the HEIC brand, says this text file",  # box size 'abcd' is huge
    ])
    async def test_spoofed_heic_document_is_still_rejected(self, adapter, payload):
        doc = _make_document(file_name="photo.heic", mime_type="image/heic", file_size=40,
                             file_obj=_make_file_obj(payload))
        msg = _make_message(document=doc)

        await adapter._handle_media_message(_make_update(msg), MagicMock())

        event = adapter.handle_message.call_args[0][0]
        assert event.media_urls == []
        assert "could not be read as an image" in (event.text or "")


class TestMediaGroups:
    @pytest.mark.asyncio
    async def test_non_album_photo_burst_is_buffered_and_combined(self, adapter):
        first_photo = _make_photo(_make_file_obj(b"first"))
        second_photo = _make_photo(_make_file_obj(b"second"))

        msg1 = _make_message(caption="two images", photo=[first_photo])
        msg2 = _make_message(photo=[second_photo])

        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=["/tmp/burst-one.jpg", "/tmp/burst-two.jpg"]),
        ):
            await adapter._handle_media_message(_make_update(msg1), MagicMock())
            await adapter._handle_media_message(_make_update(msg2), MagicMock())
            assert adapter.handle_message.await_count == 0
            await asyncio.sleep(adapter.MEDIA_GROUP_WAIT_SECONDS + 0.05)

        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.text == "two images"
        assert event.media_urls == ["/tmp/burst-one.jpg", "/tmp/burst-two.jpg"]
        assert len(event.media_types) == 2


# ---------------------------------------------------------------------------
# TestSendVoice — outbound audio delivery
# ---------------------------------------------------------------------------

class TestSendVoice:
    """Tests for TelegramAdapter.send_voice() routing across audio formats."""

    @pytest.fixture()
    def connected_adapter(self, adapter):
        """Adapter with a mock bot attached."""
        bot = AsyncMock()
        adapter._bot = bot
        return adapter

    @pytest.mark.asyncio
    async def test_flac_falls_back_to_document(self, connected_adapter, tmp_path):
        """Telegram sendAudio does not accept FLAC — must fall back to sendDocument."""
        audio_file = tmp_path / "clip.flac"
        audio_file.write_bytes(b"fLaC" + b"\x00" * 32)

        mock_msg = MagicMock()
        mock_msg.message_id = 101
        connected_adapter._bot.send_voice = AsyncMock()
        connected_adapter._bot.send_audio = AsyncMock()
        connected_adapter._bot.send_document = AsyncMock(return_value=mock_msg)

        result = await connected_adapter.send_voice(
            chat_id="12345",
            audio_path=str(audio_file),
            caption="Audio",
        )

        assert result.success is True
        assert result.message_id == "101"
        connected_adapter._bot.send_document.assert_awaited_once()
        connected_adapter._bot.send_audio.assert_not_awaited()
        connected_adapter._bot.send_voice.assert_not_awaited()


# ---------------------------------------------------------------------------
# TestSendDocument — outbound file attachment delivery
# ---------------------------------------------------------------------------

class TestSendDocument:
    """Tests for TelegramAdapter.send_document() — sending files to users."""

    @pytest.fixture()
    def connected_adapter(self, adapter):
        """Adapter with a mock bot attached."""
        bot = AsyncMock()
        adapter._bot = bot
        return adapter

    @pytest.mark.asyncio
    async def test_send_document_success(self, connected_adapter, tmp_path):
        """A local file is sent via bot.send_document and returns success."""
        # Create a real temp file
        test_file = tmp_path / "report.pdf"
        test_file.write_bytes(b"%PDF-1.4 fake content")

        mock_msg = MagicMock()
        mock_msg.message_id = 99
        connected_adapter._bot.send_document = AsyncMock(return_value=mock_msg)

        result = await connected_adapter.send_document(
            chat_id="12345",
            file_path=str(test_file),
            caption="Here's the report",
        )

        assert result.success is True
        assert result.message_id == "99"
        connected_adapter._bot.send_document.assert_called_once()
        call_kwargs = connected_adapter._bot.send_document.call_args[1]
        assert call_kwargs["chat_id"] == 12345
        assert call_kwargs["filename"] == "report.pdf"
        assert call_kwargs["caption"] == "Here's the report"

    @pytest.mark.asyncio
    async def test_send_document_custom_filename(self, connected_adapter, tmp_path):
        """The file_name parameter overrides the basename for display."""
        test_file = tmp_path / "doc_abc123_ugly.csv"
        test_file.write_bytes(b"a,b,c\n1,2,3")

        mock_msg = MagicMock()
        mock_msg.message_id = 100
        connected_adapter._bot.send_document = AsyncMock(return_value=mock_msg)

        result = await connected_adapter.send_document(
            chat_id="12345",
            file_path=str(test_file),
            file_name="clean_data.csv",
        )

        assert result.success is True
        call_kwargs = connected_adapter._bot.send_document.call_args[1]
        assert call_kwargs["filename"] == "clean_data.csv"


    @pytest.mark.asyncio
    async def test_send_document_caption_truncated(self, connected_adapter, tmp_path):
        """Captions longer than 1024 chars are truncated."""
        test_file = tmp_path / "data.json"
        test_file.write_bytes(b"{}")

        mock_msg = MagicMock()
        mock_msg.message_id = 101
        connected_adapter._bot.send_document = AsyncMock(return_value=mock_msg)

        long_caption = "x" * 2000
        await connected_adapter.send_document(
            chat_id="12345",
            file_path=str(test_file),
            caption=long_caption,
        )

        call_kwargs = connected_adapter._bot.send_document.call_args[1]
        assert len(call_kwargs["caption"]) == 1024

    @pytest.mark.asyncio
    async def test_send_document_api_error_falls_back(self, connected_adapter, tmp_path):
        """If Telegram API raises, falls back to base class text message."""
        test_file = tmp_path / "file.pdf"
        test_file.write_bytes(b"data")

        connected_adapter._bot.send_document = AsyncMock(
            side_effect=RuntimeError("Telegram API error")
        )

        # The base fallback calls self.send() which is also on _bot, so mock it
        # to avoid cascading errors.
        connected_adapter.send = AsyncMock(
            return_value=SendResult(success=True, message_id="fallback")
        )

        result = await connected_adapter.send_document(
            chat_id="12345",
            file_path=str(test_file),
        )

        # Should have fallen back to base class
        assert result.success is True
        assert result.message_id == "fallback"


class TestTelegramPhotoBatching:
    @pytest.mark.asyncio
    async def test_flush_photo_batch_does_not_drop_newer_scheduled_task(self, adapter):
        old_task = MagicMock()
        new_task = MagicMock()
        batch_key = "session:photo-burst"
        adapter._pending_photo_batch_tasks[batch_key] = new_task
        adapter._pending_photo_batches[batch_key] = MessageEvent(
            text="",
            message_type=MessageType.PHOTO,
            source=SimpleNamespace(channel_id="chat-1"),
            media_urls=["/tmp/a.jpg"],
            media_types=["image/jpeg"],
        )

        with (
            patch("plugins.platforms.telegram.adapter.asyncio.current_task", return_value=old_task),
            patch("plugins.platforms.telegram.adapter.asyncio.sleep", new=AsyncMock()),
        ):
            await adapter._flush_photo_batch(batch_key)

        assert adapter._pending_photo_batch_tasks[batch_key] is new_task


# ---------------------------------------------------------------------------
# TestSendVideo — outbound video delivery
# ---------------------------------------------------------------------------

class TestSendVideo:
    """Tests for TelegramAdapter.send_video() — sending videos to users."""

    @pytest.fixture()
    def connected_adapter(self, adapter):
        bot = AsyncMock()
        adapter._bot = bot
        return adapter



    @pytest.mark.asyncio
    async def test_send_video_thread_id(self, connected_adapter, tmp_path):
        """metadata thread_id is forwarded as message_thread_id (required for Telegram forum groups)."""
        test_file = tmp_path / "clip.mp4"
        test_file.write_bytes(b"\x00\x00\x00\x1c" + b"ftyp" + b"\x00" * 100)

        mock_msg = MagicMock()
        mock_msg.message_id = 201
        connected_adapter._bot.send_video = AsyncMock(return_value=mock_msg)

        await connected_adapter.send_video(
            chat_id="12345",
            video_path=str(test_file),
            metadata={"thread_id": "789"},
        )

        call_kwargs = connected_adapter._bot.send_video.call_args[1]
        assert call_kwargs["message_thread_id"] == 789


# ---------------------------------------------------------------------------
# TestAttachmentAdmission (opt-in attachment admission, stage A)
# ---------------------------------------------------------------------------

def _admission_adapter(**extra):
    """An adapter with the operator's ``attachment_admission`` opt-in switched on."""
    config = PlatformConfig(enabled=True, token="fake-token", extra={"attachment_admission": True, **extra})
    a = TelegramAdapter(config)
    a.handle_message = AsyncMock()
    a._is_callback_user_authorized = lambda user_id, **_kw: True
    return a


async def _document_event(adapter, doc, caption=None):
    await adapter._handle_media_message(_make_update(_make_message(document=doc, caption=caption)), MagicMock())
    return adapter.handle_message.call_args[0][0]


class TestAttachmentAdmission:
    @pytest.mark.asyncio
    async def test_document_admission_off_by_default(self, adapter):
        """With no admission opt-in the small text document flows exactly as before."""
        content = b"file text"
        doc = _make_document(
            file_name="doc.txt", mime_type="text/plain",
            file_size=len(content), file_obj=_make_file_obj(content),
        )
        event = await _document_event(adapter, doc, caption="Please summarize")
        assert "[Content of" in event.text
        assert "Please summarize" in event.text
        assert doc.get_file.await_count == 1

    @pytest.mark.asyncio
    async def test_document_admission_refuses_unadmitted_ext_before_fetch(self, tmp_path):
        """A refused document is noted and never fetched, cached or inlined."""
        file_obj = _make_file_obj(b"secret plan text")
        doc = _make_document(
            file_name="plan.dat", mime_type="application/octet-stream",
            file_size=16, file_obj=file_obj,
        )
        event = await _document_event(_admission_adapter(attachment_admit_exts="pdf"), doc)
        assert doc.get_file.await_count == 0
        assert "[Content of" not in event.text
        assert "was not admitted by the attachment admission policy." in event.text
        assert event.media_urls == []
        assert event.media_text_inlined == []  # nothing was cached, nothing was tracked
        cached_files = list((tmp_path / "doc_cache").rglob("*")) if (tmp_path / "doc_cache").exists() else []
        assert not [p for p in cached_files if p.is_file()]

    @pytest.mark.asyncio
    async def test_document_admission_empty_list_refuses_everything(self):
        """A switched-on gate with no admitted types is fail-closed: every attachment is refused."""
        file_obj = _make_file_obj(b"file text")
        doc = _make_document(
            file_name="doc.txt", mime_type="text/plain",
            file_size=9, file_obj=file_obj,
        )
        event = await _document_event(_admission_adapter(), doc)
        assert doc.get_file.await_count == 0
        assert "was not admitted by the attachment admission policy." in event.text
        assert "[Content of" not in event.text

    @pytest.mark.asyncio
    async def test_document_admission_admitted_text_still_caches_and_inlines(self):
        """An admitted text document keeps the normal cache + inline flow under the gate."""
        content = b"file text"
        doc = _make_document(
            file_name="doc.txt", mime_type="text/plain",
            file_size=len(content), file_obj=_make_file_obj(content),
        )
        event = await _document_event(_admission_adapter(attachment_admit_exts=".pdf, text/"), doc)
        assert doc.get_file.await_count == 1
        assert "[Content of" in event.text
        assert event.media_urls

    @pytest.mark.asyncio
    async def test_document_size_branch_still_refuses_when_admission_is_on(self):
        """With the gate on, the size refusal note is byte-identical to the pre-existing one."""
        doc = _make_document(
            file_name="doc.txt", mime_type="text/plain",
            file_size=21 * 1024 * 1024, file_obj=_make_file_obj(b"bytes"),
        )
        event = await _document_event(_admission_adapter(attachment_admit_exts="txt"), doc)
        assert doc.get_file.await_count == 0
        assert "is too large or its size could not be verified. Maximum: 20 MB." in event.text

    @pytest.mark.asyncio
    async def test_observed_media_refused_by_admission(self):
        """An unmentioned group attachment outside the admission list is noted, never fetched."""
        file_obj = _make_file_obj(b"secret plan text")
        doc = _make_document(
            file_name="plan.dat", mime_type="application/octet-stream",
            file_size=16, file_obj=file_obj,
        )
        group_msg = _make_message(document=doc)
        adapter = _admission_adapter(attachment_admit_exts="pdf")
        event = MessageEvent(text="group chatter")
        await adapter._cache_observed_media(group_msg, event)
        assert doc.get_file.await_count == 0
        assert "was refused by the configured attachment admission policy." in event.text

    @pytest.mark.asyncio
    async def test_replied_media_refused_by_admission(self):
        """A replied-to attachment outside the admission list is noted, never fetched."""
        file_obj = _make_file_obj(b"secret plan text")
        doc = _make_document(
            file_name="plan.dat", mime_type="application/octet-stream",
            file_size=16, file_obj=file_obj,
        )
        msg = MagicMock()
        msg.reply_to_message = _make_message(document=doc)
        adapter = _admission_adapter(attachment_admit_exts="pdf")
        event = MessageEvent(text="the clarify answer")
        await cache_replied_media(adapter, msg, event)
        assert doc.get_file.await_count == 0
        assert "was refused by the configured attachment admission policy." in event.text
        assert event.media_urls == []

    @pytest.mark.asyncio
    async def test_observed_photo_stays_size_only_under_admission(self):
        """A nameless/MIME-less photo cache (observed group screenshot) is not a document:
        under the gate it keeps today's size-only handling and is cached as before."""
        file_obj = _make_file_obj(b"photo-bytes")
        photo = [_make_photo(file_obj=file_obj)]
        photo[0].file_size = 12  # verifiable size: today's size-only observed path admits it
        group_msg = _make_message(photo=photo)
        adapter = _admission_adapter()
        event = MessageEvent(text="group chatter")
        await adapter._cache_observed_media(group_msg, event)
        assert photo[0].get_file.await_count == 1  # fetched, not refused by the admission gate
        assert "refused by" not in event.text
