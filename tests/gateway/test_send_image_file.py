"""
Tests for native local-file sends on Telegram, Discord and Slack.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import pytest

from gateway.config import PlatformConfig


def _run(coro):
    """Run a coroutine in a fresh event loop for sync-style tests."""
    return asyncio.run(coro)




# ---------------------------------------------------------------------------
# Telegram send_image_file tests
# ---------------------------------------------------------------------------
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_media import _file_url_to_path
from gateway.telegram_identity import MovedMessageId


class TestTelegramSendImageFile:
    @pytest.fixture
    def adapter(self):
        config = PlatformConfig(enabled=True, token="fake-token")
        a = TelegramAdapter(config)
        a._bot = MagicMock()
        return a

    def test_sends_local_image_as_photo(self, adapter, tmp_path):
        """send_image_file should call bot.send_photo with the opened file."""
        img = tmp_path / "screenshot.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)  # Minimal PNG-like

        mock_msg = MagicMock()
        mock_msg.message_id = 42
        adapter._bot.send_photo = AsyncMock(return_value=mock_msg)

        result = _run(
            adapter.send_image_file(chat_id="12345", image_path=str(img))
        )
        assert result.success
        assert result.message_id == "42"
        adapter._bot.send_photo.assert_awaited_once()

        # Verify photo arg was a file object (opened in rb mode)
        call_kwargs = adapter._bot.send_photo.call_args
        assert call_kwargs.kwargs["chat_id"] == 12345


    def test_returns_error_when_not_connected(self, adapter):
        """send_image_file should return error when bot is None."""
        adapter._bot = None
        result = _run(
            adapter.send_image_file(chat_id="12345", image_path="/tmp/img.png")
        )
        assert not result.success
        assert "Not connected" in result.error


    def test_gif_delegates_to_animation_path(self, adapter, tmp_path):
        """Direct send_image_file callers must not route GIFs to send_photo."""
        gif_path = tmp_path / "direct.gif"
        gif_path.write_bytes(b"GIF89a")
        adapter.send_animation = AsyncMock(
            return_value=MagicMock(success=True, message_id="44")
        )
        adapter._bot.send_photo = AsyncMock()

        _run(
            adapter.send_image_file(
                chat_id="12345",
                image_path=str(gif_path),
                caption="animated",
                metadata={"thread_id": "789"},
            )
        )

        adapter.send_animation.assert_awaited_once()
        kwargs = adapter.send_animation.await_args.kwargs
        assert kwargs["animation_url"] == gif_path.resolve().as_uri()
        assert kwargs["caption"] == "animated"
        assert kwargs["metadata"] == {"thread_id": "789"}
        adapter._bot.send_photo.assert_not_awaited()

    @pytest.mark.parametrize("filename", ["encoded image.png", "literal%20name.png"])
    def test_file_url_image_uses_decoded_path(self, adapter, tmp_path, filename):
        image_path = (tmp_path / "folder with spaces" / filename).resolve()
        image_path.parent.mkdir()
        payload = b"\x89PNG" + b"\x00" * 32
        image_path.write_bytes(payload)
        uploaded = {}

        async def send_photo(**kwargs):
            uploaded["file"] = kwargs["photo"]
            uploaded["path"] = kwargs["photo"].name
            uploaded["payload"] = kwargs["photo"].read()
            return MagicMock(message_id=45)

        adapter._bot.send_photo = AsyncMock(side_effect=send_photo)

        result = _run(
            adapter.send_image_file(
                chat_id="12345",
                image_path=image_path.as_uri(),
            )
        )

        assert result.success is True
        assert uploaded["path"] == str(image_path)
        assert uploaded["payload"] == payload
        assert uploaded["file"].closed is True

    def test_file_url_image_fallback_uses_decoded_path(self, adapter, tmp_path):
        image_path = (tmp_path / "folder with spaces" / "fallback image.png").resolve()
        image_path.parent.mkdir()
        image_path.write_bytes(b"\x89PNG")
        adapter._bot.send_photo = AsyncMock(side_effect=RuntimeError("photo failed"))
        adapter.send_document = AsyncMock(
            return_value=MagicMock(success=True, message_id="46")
        )

        result = _run(
            adapter.send_image_file(
                chat_id="12345",
                image_path=image_path.as_uri(),
                caption="fallback caption",
            )
        )

        assert result.success is True
        adapter.send_document.assert_awaited_once()
        assert adapter.send_document.await_args.kwargs["file_path"] == str(image_path)
        assert adapter.send_document.await_args.kwargs["caption"] == "fallback caption"

    def test_quoted_file_url_gif_uploads(self, adapter, tmp_path):
        """Production ``file://`` + ``quote(path)`` must open the GIF, not a UNC prefix."""
        gif_path = (tmp_path / "clip.gif").resolve()
        payload = b"GIF89a" + b"\x00" * 16
        gif_path.write_bytes(payload)
        uploaded = {}

        async def send_animation(**kwargs):
            uploaded["payload"] = kwargs["animation"].read()
            uploaded["name"] = kwargs["animation"].name
            return MagicMock(message_id=70)

        adapter._bot.send_animation = AsyncMock(side_effect=send_animation)
        result = _run(adapter.send_animation(
            "12345", "file://" + quote(str(gif_path)), caption="gif"))

        assert result.success is True
        assert uploaded["payload"] == payload
        assert Path(uploaded["name"]) == gif_path
        adapter._bot.send_photo.assert_not_called()

    def test_remote_gif_in_migrated_group_keeps_moved_message_id(self, adapter, tmp_path, monkeypatch):
        """A remote GIF sent after a group becomes a supergroup keeps the chat its message id is in."""
        home = tmp_path / "hermes-home"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        old_chat_id, new_chat_id = -12345, -10012345
        monkeypatch.setattr(
            "plugins.platforms.telegram.telegram_chat_migration.migrated_chats",
            lambda: {str(old_chat_id): new_chat_id},
        )
        adapter._bot.send_animation = AsyncMock(
            return_value=MagicMock(message_id=73, chat_id=new_chat_id)
        )

        result = _run(adapter.send_animation(
            chat_id=str(old_chat_id), animation_url="https://example.com/anim.gif"
        ))

        assert result.success is True
        assert isinstance(result.message_id, MovedMessageId)
        assert result.message_id == "73"
        assert result.message_id.chat_id == str(new_chat_id)

    def test_quoted_file_url_gif_through_send_image_file(self, adapter, tmp_path):
        gif_path = (tmp_path / "direct.gif").resolve()
        payload = b"GIF89a-direct"
        gif_path.write_bytes(payload)
        uploaded = {}

        async def send_animation(**kwargs):
            uploaded["payload"] = kwargs["animation"].read()
            return MagicMock(message_id=71)

        adapter._bot.send_animation = AsyncMock(side_effect=send_animation)
        result = _run(adapter.send_image_file(
            chat_id="12345", image_path="file://" + quote(str(gif_path)), caption="still"))

        assert result.success is True
        assert uploaded["payload"] == payload

    @pytest.mark.parametrize("make_url", [
        lambda path: "file://" + quote(str(path)),
        lambda path: path.as_uri(),
    ])
    def test_literal_percent20_gif_decodes_once(self, adapter, tmp_path, make_url):
        """``%2520`` is one decode: the file name keeps a literal ``%20``."""
        gif_path = (tmp_path / "a%20.gif").resolve()
        payload = b"GIF89a-pct"
        gif_path.write_bytes(payload)
        url = make_url(gif_path)
        assert "%2520" in url
        uploaded = {}

        async def send_animation(**kwargs):
            uploaded["payload"] = kwargs["animation"].read()
            uploaded["name"] = kwargs["animation"].name
            return MagicMock(message_id=72)

        adapter._bot.send_animation = AsyncMock(side_effect=send_animation)
        result = _run(adapter.send_animation("12345", url))

        assert result.success is True
        assert uploaded["payload"] == payload
        assert Path(uploaded["name"]) == gif_path


@pytest.mark.parametrize(("url", "expected"), [
    ("file://C%3A%5Ctmp%5Cp0.png", r"C:\tmp\p0.png"),
    ("file://C%3A/tmp/p0.png", "C:/tmp/p0.png"),
    ("file://%5C%5Cserver%5Cshare%5Cp0.png", "\\\\server\\share\\p0.png"),
    ("file://C:\\dir\\a%2520.gif", r"C:\dir\a%20.gif"),
])
def test_quoted_native_file_url_decodes_once(url, expected):
    assert _file_url_to_path(url) == expected


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(("url", "expected"), [
    ("file:///D:/dir/a%2520.gif", r"D:\dir\a%20.gif"),
    ("file://server/share/a%2520.gif", "\\\\server\\share\\a%20.gif"),
    ("file:////server/share/p0.png", "\\\\server\\share\\p0.png"),
])
def test_windows_standard_file_urls_decode_once(url, expected):
    assert _file_url_to_path(url) == expected


@pytest.mark.platforms("posix")
def test_posix_file_url_decodes_percent_once():
    assert _file_url_to_path("file:///tmp/a%2520.gif") == "/tmp/a%20.gif"


# ---------------------------------------------------------------------------
# Discord send_image_file tests
# ---------------------------------------------------------------------------


def _ensure_discord_mock():
    """Install mock discord module so DiscordAdapter can be imported."""
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return

    class _ForumChannel:
        """Real type so ``isinstance(channel, ForumChannel)`` does not raise on the mock module."""

    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.ForumChannel = _ForumChannel

    for name in ("discord", "discord.ext", "discord.ext.commands"):
        sys.modules.setdefault(name, discord_mod)


_ensure_discord_mock()

import discord as discord_mod_ref
from plugins.platforms.discord.adapter import DiscordAdapter


class TestDiscordSendImageFile:
    @pytest.fixture
    def adapter(self):
        config = PlatformConfig(enabled=True, token="fake-token")
        a = DiscordAdapter(config)
        a._client = MagicMock()
        return a


    def test_send_document_uploads_file_attachment(self, adapter, tmp_path):
        """send_document should upload a native Discord attachment."""
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

        mock_channel = MagicMock()
        mock_msg = MagicMock()
        mock_msg.id = 100
        mock_channel.send = AsyncMock(return_value=mock_msg)
        adapter._client.get_channel = MagicMock(return_value=mock_channel)

        with patch.object(discord_mod_ref, "File", MagicMock()) as file_cls:
            result = _run(
                adapter.send_document(
                    chat_id="67890",
                    file_path=str(pdf),
                    file_name="renamed.pdf",
                    metadata={"thread_id": "123"},
                )
            )

        assert result.success
        assert result.message_id == "100"
        # #66797: path-based File sent via plural files=[...] (matches the
        # image-batch path; the singular file= handle form could race the
        # multipart encoder and silently drop the attachment).
        sent_files = mock_channel.send.call_args.kwargs.get("files")
        assert sent_files and len(sent_files) == 1
        assert file_cls.call_args.kwargs["filename"] == "renamed.pdf"

    def test_send_video_uploads_file_attachment(self, adapter, tmp_path):
        """send_video should upload a native Discord attachment."""
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 50)

        mock_channel = MagicMock()
        mock_msg = MagicMock()
        mock_msg.id = 101
        mock_channel.send = AsyncMock(return_value=mock_msg)
        adapter._client.get_channel = MagicMock(return_value=mock_channel)

        with patch.object(discord_mod_ref, "File", MagicMock()) as file_cls:
            result = _run(
                adapter.send_video(
                    chat_id="67890",
                    video_path=str(video),
                    metadata={"thread_id": "123"},
                )
            )

        assert result.success
        assert result.message_id == "101"
        # #66797: path-based File sent via plural files=[...] (see above).
        sent_files = mock_channel.send.call_args.kwargs.get("files")
        assert sent_files and len(sent_files) == 1
        assert file_cls.call_args.kwargs["filename"] == "clip.mp4"


# ---------------------------------------------------------------------------
# Slack send_image_file tests
# ---------------------------------------------------------------------------


def _ensure_slack_mock():
    """Install mock slack_bolt module so SlackAdapter can be imported."""
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return

    slack_mod = MagicMock()
    for name in ("slack_bolt", "slack_bolt.async_app", "slack_sdk", "slack_sdk.web.async_client"):
        sys.modules.setdefault(name, slack_mod)


_ensure_slack_mock()

from plugins.platforms.slack.adapter import SlackAdapter


class TestSlackSendImageFile:
    @pytest.fixture
    def adapter(self):
        config = PlatformConfig(enabled=True, token="xoxb-fake")
        a = SlackAdapter(config)
        a._app = MagicMock()
        return a


    def test_returns_error_when_not_connected(self, adapter):
        adapter._app = None
        result = _run(
            adapter.send_image_file(chat_id="C12345", image_path="/tmp/img.png")
        )
        assert not result.success
        assert "Not connected" in result.error
