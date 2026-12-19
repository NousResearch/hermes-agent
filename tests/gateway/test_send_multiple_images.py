"""
Tests for ``send_multiple_images`` native batching across platforms.

Covers:
    - Base default loop (per-image fallback for platforms without native batching)
    - Telegram: ``bot.send_media_group`` with chunking at 10
    - Discord: ``channel.send(files=[...])`` with chunking at 10
    - Slack: ``files_upload_v2(file_uploads=[...])`` with chunking at 10
    - Mattermost: single post with ``file_ids`` list (chunk at 5)
    - Email: single email with multiple MIME attachments

Signal's native implementation is covered by test_signal.py.
"""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Base default loop
# ---------------------------------------------------------------------------


class _StubAdapter(BasePlatformAdapter):
    """Minimal adapter that records per-image send calls."""

    name = "stub"

    def __init__(self):
        self.sent_images = []
        self.sent_animations = []
        self.sent_files = []

    async def connect(self, *, is_reconnect: bool = False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, **kwargs):
        from gateway.platforms.base import SendResult
        return SendResult(success=True)

    async def get_chat_info(self, chat_id):
        return {}

    async def send_image(self, chat_id, image_url, caption=None, **kwargs):
        from gateway.platforms.base import SendResult
        self.sent_images.append((chat_id, image_url, caption))
        return SendResult(success=True, message_id=str(len(self.sent_images)))

    async def send_animation(self, chat_id, animation_url, caption=None, **kwargs):
        from gateway.platforms.base import SendResult
        self.sent_animations.append((chat_id, animation_url, caption))
        return SendResult(success=True, message_id=str(len(self.sent_animations)))

    async def send_image_file(self, chat_id, image_path, caption=None, **kwargs):
        from gateway.platforms.base import SendResult
        self.sent_files.append((chat_id, image_path, caption))
        return SendResult(success=True, message_id=str(len(self.sent_files)))


class TestBaseDefaultLoop:
    def test_loops_per_image_by_default(self, tmp_path):
        local = tmp_path / "foo.png"
        a = _StubAdapter()
        images = [
            ("https://x.com/a.png", "alt 1"),
            ("https://x.com/b.png", "alt 2"),
            (local.as_uri(), "local"),
            ("https://x.com/c.gif", ""),
        ]
        _run(a.send_multiple_images("chat1", images))
        # 2 URL images + 1 animation + 1 local file
        assert len(a.sent_images) == 2
        assert len(a.sent_animations) == 1
        assert len(a.sent_files) == 1
        assert a.sent_files[0][1] == str(local)


from plugins.platforms.telegram.adapter import TelegramAdapter


class TestTelegramMultiImage:
    @pytest.fixture
    def adapter(self):
        config = PlatformConfig(enabled=True, token="fake-token")
        a = TelegramAdapter(config)
        a._bot = MagicMock()
        a._bot.send_media_group = AsyncMock(return_value=[MagicMock(message_id=1)])
        return a

    def test_single_batch_under_10_calls_send_media_group_once(self, adapter):
        """3 photos → one send_media_group call with 3 items."""
        import telegram
        images = [(f"https://x.com/{i}.png", f"alt{i}") for i in range(3)]
        # Make InputMediaPhoto a concrete class that records its args
        telegram.InputMediaPhoto = MagicMock(side_effect=lambda media, caption=None: {"media": media, "caption": caption})

        _run(adapter.send_multiple_images("12345", images))

        adapter._bot.send_media_group.assert_awaited_once()
        call_kwargs = adapter._bot.send_media_group.call_args.kwargs
        assert call_kwargs["chat_id"] == 12345
        assert len(call_kwargs["media"]) == 3

    def test_batch_over_10_chunks(self, adapter):
        """15 photos → two send_media_group calls (10 + 5)."""
        import telegram
        images = [(f"https://x.com/{i}.png", "") for i in range(15)]
        telegram.InputMediaPhoto = MagicMock(side_effect=lambda media, caption=None: {"media": media})

        _run(adapter.send_multiple_images("12345", images))

        assert adapter._bot.send_media_group.await_count == 2
        sizes = [len(c.kwargs["media"]) for c in adapter._bot.send_media_group.await_args_list]
        assert sizes == [10, 5]

    @pytest.mark.parametrize("body,sends,ambiguous", [("json", 2, None), ("html", 1, True)])
    def test_album_on_a_5xx_resends_only_telegrams_json_answer(self, adapter, body, sends, ambiguous):
        """Telegram's JSON 502 (PTB's unchained ``NetworkError('Bad Gateway')``) was not posted: the
        same sendMediaGroup goes again, as text does. A proxy's HTML 502 page (PTB's NetworkError
        chained to the failed body parse) may follow a posted album: one request, ambiguous."""
        import json
        import telegram
        from telegram.error import NetworkError, TelegramError
        telegram.InputMediaPhoto = MagicMock(side_effect=lambda media, caption=None: {"media": media})
        if body == "json":
            first = NetworkError("Bad Gateway")
        else:
            try:
                try:
                    json.loads("<html>")
                except ValueError as parse:
                    raise TelegramError("Invalid server response") from parse
            except TelegramError as invalid:
                first = NetworkError("Bad Gateway (502). Parsing the server response b'<html>' failed")
                first.__cause__ = invalid
        adapter._bot.send_media_group = AsyncMock(side_effect=[first, [MagicMock(message_id=1)]])
        adapter.send_image = AsyncMock()

        with patch("asyncio.sleep", new=AsyncMock()):
            result = _run(adapter.send_multiple_images("12345", [(f"https://x.com/{i}.png", "") for i in range(2)]))

        assert result.success is True
        assert adapter._bot.send_media_group.await_count == sends
        assert (result.raw_response or {}).get("ambiguous") is ambiguous
        adapter.send_image.assert_not_awaited()


    def test_local_file_gif_uses_readable_animation_upload(self, adapter, tmp_path):
        """A URL-encoded local GIF is uploaded as animation, never as photo."""
        gif_path = tmp_path / "animated image.gif"
        payload = b"GIF89a" + b"\x00" * 32
        gif_path.write_bytes(payload)
        uploaded = {}

        async def send_animation(**kwargs):
            animation = kwargs["animation"]
            uploaded["file"] = animation
            uploaded["payload"] = animation.read()
            return MagicMock(message_id=91)

        adapter._bot.send_animation = AsyncMock(side_effect=send_animation)
        adapter._bot.send_photo = AsyncMock()

        _run(
            adapter.send_multiple_images(
                "12345", [(gif_path.resolve().as_uri(), "animated caption")]
            )
        )

        adapter._bot.send_animation.assert_awaited_once()
        adapter._bot.send_photo.assert_not_awaited()
        adapter._bot.send_media_group.assert_not_awaited()
        assert uploaded["payload"] == payload
        assert uploaded["file"].closed is True

    def test_mixed_local_gif_and_png_separates_animation_from_album(
        self, adapter, tmp_path
    ):
        """GIF + PNG sends one animation and a one-photo media group."""
        import telegram

        gif_path = tmp_path / "animated.gif"
        gif_path.write_bytes(b"GIF89a")
        png_path = tmp_path / "still.png"
        png_path.write_bytes(b"\x89PNG")
        telegram.InputMediaPhoto = MagicMock(
            side_effect=lambda media, caption=None: {
                "media": media,
                "caption": caption,
            }
        )
        adapter._bot.send_animation = AsyncMock(
            return_value=MagicMock(message_id=92)
        )
        adapter._bot.send_photo = AsyncMock()

        _run(
            adapter.send_multiple_images(
                "12345",
                [
                    (gif_path.resolve().as_uri(), "moving"),
                    (png_path.resolve().as_uri(), "still"),
                ],
            )
        )

        adapter._bot.send_animation.assert_awaited_once()
        adapter._bot.send_media_group.assert_awaited_once()
        media = adapter._bot.send_media_group.await_args.kwargs["media"]
        assert len(media) == 1
        adapter._bot.send_photo.assert_not_awaited()

    def test_missing_local_gif_returns_error_without_provider_send(
        self, adapter, tmp_path
    ):
        missing = tmp_path / "missing animation.gif"
        adapter._bot.send_animation = AsyncMock()
        adapter._bot.send_photo = AsyncMock()
        adapter._bot.send_document = AsyncMock()

        result = _run(
            adapter.send_animation("12345", missing.resolve().as_uri())
        )

        assert result.success is False
        assert "not found" in result.error.lower()
        adapter._bot.send_animation.assert_not_awaited()
        adapter._bot.send_photo.assert_not_awaited()
        adapter._bot.send_document.assert_not_awaited()

    def test_https_gif_stays_on_animation_path(self, adapter):
        adapter._bot.send_animation = AsyncMock(
            return_value=MagicMock(message_id=93)
        )
        adapter._bot.send_photo = AsyncMock()
        adapter.send_image = AsyncMock(
            return_value=SendResult(success=True, message_id="photo")
        )

        _run(
            adapter.send_multiple_images(
                "12345", [("https://example.test/animated.gif?size=large", "")]
            )
        )

        adapter._bot.send_animation.assert_awaited_once()
        adapter._bot.send_photo.assert_not_awaited()
        adapter._bot.send_media_group.assert_not_awaited()
        adapter.send_image.assert_not_awaited()

    def test_local_animation_failure_falls_back_to_document(self, adapter, tmp_path):
        gif_path = tmp_path / "fallback.gif"
        gif_path.write_bytes(b"GIF89a")
        adapter._bot.send_animation = AsyncMock(side_effect=Exception("bad animation"))
        adapter.send_document = AsyncMock(
            return_value=SendResult(success=True, message_id="document")
        )
        adapter.send_image = AsyncMock(
            return_value=SendResult(success=True, message_id="photo")
        )

        result = _run(
            adapter.send_animation(
                "12345",
                gif_path.resolve().as_uri(),
                caption="keep caption",
                metadata={"thread_id": "77"},
            )
        )

        assert result.success is True
        adapter.send_document.assert_awaited_once()
        assert adapter.send_document.await_args.kwargs["file_path"] == str(
            gif_path.resolve()
        )
        assert adapter.send_document.await_args.kwargs["caption"] == "keep caption"
        assert adapter.send_document.await_args.kwargs["metadata"] == {
            "thread_id": "77"
        }
        adapter.send_image.assert_not_awaited()

    def test_quoted_file_urls_upload_gif_batch(self, adapter, tmp_path):
        """A batch of ``file://`` + ``quote(path)`` GIFs is uploaded, not reported missing."""
        payloads = []
        images = []
        for index in range(2):
            path = (tmp_path / f"g{index}.gif").resolve()
            payload = b"GIF89a" + bytes([index])
            path.write_bytes(payload)
            payloads.append(payload)
            images.append(("file://" + quote(str(path)), f"g{index}"))
        seen = []

        async def send_animation(**kwargs):
            seen.append(kwargs["animation"].read())
            return MagicMock(message_id=80 + len(seen))

        adapter._bot.send_animation = AsyncMock(side_effect=send_animation)
        adapter._bot.send_photo = AsyncMock()
        result = _run(adapter.send_multiple_images("12345", images))

        assert result.success is True
        assert seen == payloads
        adapter._bot.send_photo.assert_not_awaited()
        adapter._bot.send_media_group.assert_not_awaited()

    def test_quoted_file_urls_upload_photo_album(self, adapter, tmp_path):
        """Ordinary photos use the same quoted file URL and still join one album."""
        import telegram

        payloads = []
        images = []
        for name in ("p0.png", "my photo.png"):
            path = (tmp_path / name).resolve()
            payload = b"\x89PNG" + name.encode("ascii")
            path.write_bytes(payload)
            payloads.append(payload)
            images.append(("file://" + quote(str(path)), ""))
        telegram.InputMediaPhoto = MagicMock(
            side_effect=lambda media, caption=None: {"media": media, "caption": caption})
        seen = []

        async def send_media_group(**kwargs):
            for item in kwargs["media"]:
                seen.append(item["media"].read())
            return [MagicMock(message_id=1)]

        adapter._bot.send_media_group = AsyncMock(side_effect=send_media_group)
        result = _run(adapter.send_multiple_images("12345", images))

        assert result.success is True
        assert seen == payloads
        assert result.error is None


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------


def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return
    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    for name in ("discord", "discord.ext", "discord.ext.commands"):
        sys.modules.setdefault(name, discord_mod)


_ensure_discord_mock()

from plugins.platforms.discord.adapter import DiscordAdapter


class TestDiscordMultiImage:
    @pytest.fixture
    def adapter(self):
        config = PlatformConfig(enabled=True, token="fake-token")
        a = DiscordAdapter(config)
        a._client = MagicMock()
        return a


    def test_url_batch_follows_safe_redirect_location_header(self, adapter, monkeypatch):
        """Redirect handling preserves aiohttp's case-insensitive Location behavior."""
        import plugins.platforms.discord.adapter as discord_adapter

        public_url = "https://cdn.example.test/image.png"
        redirected_url = "https://assets.example.test/image.png"
        requested_urls = []

        class RedirectResponse:
            status = 302
            headers = {"Location": redirected_url}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def read(self):
                raise AssertionError("redirect responses must not be read")

        class ImageResponse:
            status = 200
            headers = {"Content-Type": "image/png"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def read(self):
                return b"\x89PNG"

        class FakeSession:
            def get(self, url, **kwargs):
                assert kwargs.get("allow_redirects") is False
                requested_urls.append(url)
                if url == public_url:
                    return RedirectResponse()
                assert url == redirected_url
                return ImageResponse()

            async def close(self):
                return None

        fake_aiohttp = types.SimpleNamespace(
            ClientSession=lambda **kwargs: FakeSession(),
            ClientTimeout=lambda **kwargs: kwargs,
        )
        monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)
        monkeypatch.setattr(discord_adapter, "is_safe_url", lambda url: True)

        mock_channel = MagicMock()
        mock_channel.send = AsyncMock(return_value=MagicMock(id=1))
        adapter._client.get_channel = MagicMock(return_value=mock_channel)
        adapter._is_forum_parent = MagicMock(return_value=False)

        _run(adapter.send_multiple_images("67890", [(public_url, "caption")]))

        assert requested_urls == [public_url, redirected_url]
        mock_channel.send.assert_awaited_once()

    def test_send_image_blocks_private_redirect_before_send(self, adapter, monkeypatch):
        import plugins.platforms.discord.adapter as discord_adapter

        public_url = "https://cdn.example.test/image.png"
        private_url = "http://169.254.169.254/latest/meta-data/"

        class FakeResponse:
            status = 302
            headers = {"Location": private_url}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def read(self):
                return b"metadata-secret"

        class FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def get(self, url, **kwargs):
                assert kwargs.get("allow_redirects") is False
                return FakeResponse()

        fake_aiohttp = types.SimpleNamespace(
            ClientSession=lambda **kwargs: FakeSession(),
            ClientTimeout=lambda **kwargs: kwargs,
        )
        monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)
        monkeypatch.setattr(
            discord_adapter,
            "is_safe_url",
            lambda url: not str(url).startswith("http://169.254.169.254"),
        )
        adapter._is_forum_parent = MagicMock(return_value=False)
        mock_channel = MagicMock()
        mock_channel.send = AsyncMock(return_value=MagicMock(id=1))
        adapter._client.get_channel = MagicMock(return_value=mock_channel)
        adapter._client.fetch_channel = AsyncMock(return_value=mock_channel)
        adapter.send = AsyncMock()

        _run(adapter.send_image("67890", public_url, "caption"))

        mock_channel.send.assert_not_awaited()


# ---------------------------------------------------------------------------
# Slack
# ---------------------------------------------------------------------------


def _ensure_slack_mock():
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return
    slack_mod = MagicMock()
    for name in (
        "slack_bolt", "slack_bolt.app", "slack_bolt.app.async_app",
        "slack_bolt.adapter", "slack_bolt.adapter.socket_mode",
        "slack_bolt.adapter.socket_mode.async_handler",
        "slack_sdk", "slack_sdk.web", "slack_sdk.web.async_client",
        "slack_sdk.errors",
    ):
        sys.modules.setdefault(name, slack_mod)


_ensure_slack_mock()

from plugins.platforms.slack.adapter import SlackAdapter


class TestSlackMultiImage:
    @pytest.fixture
    def adapter(self):
        config = PlatformConfig(enabled=True, token="xoxb-fake")
        a = SlackAdapter(config)
        a._app = MagicMock()
        a._resolve_thread_ts = MagicMock(return_value=None)
        a._record_uploaded_file_thread = MagicMock()
        client = MagicMock()
        client.files_upload_v2 = AsyncMock(return_value={"ok": True})
        a._get_client = MagicMock(return_value=client)
        return a

    def test_single_batch_of_local_files_sends_one_upload(self, adapter, tmp_path):
        paths = []
        for i in range(3):
            p = tmp_path / f"img_{i}.png"
            p.write_bytes(b"\x89PNG" + b"\x00" * 20)
            paths.append(p)

        images = [(f"file://{p}", "") for p in paths]
        _run(adapter.send_multiple_images("C12345", images))

        client = adapter._get_client("C12345")
        client.files_upload_v2.assert_awaited_once()
        kwargs = client.files_upload_v2.await_args.kwargs
        assert len(kwargs["file_uploads"]) == 3


# ---------------------------------------------------------------------------
# Mattermost
# ---------------------------------------------------------------------------


from plugins.platforms.mattermost.adapter import MattermostAdapter


class TestMattermostMultiImage:
    @pytest.fixture
    def adapter(self):
        # Minimal construction via object.__new__ to avoid full setup
        a = object.__new__(MattermostAdapter)
        a._base_url = "https://mm.example.com"
        a._token = "fake"
        a._session = MagicMock()
        a._reply_mode = "thread"
        a._api_post = AsyncMock(return_value={"id": "post123"})
        a._upload_file = AsyncMock(side_effect=lambda *args, **kwargs: f"fid_{a._upload_file.await_count}")
        return a

    def test_local_files_uploaded_and_single_post(self, adapter, tmp_path):
        """3 local images → 3 uploads + 1 post with 3 file_ids."""
        paths = []
        for i in range(3):
            p = tmp_path / f"img_{i}.png"
            p.write_bytes(b"\x89PNG" + b"\x00" * 20)
            paths.append(p)

        images = [(f"file://{p}", "") for p in paths]
        _run(adapter.send_multiple_images("channel123", images))

        assert adapter._upload_file.await_count == 3
        adapter._api_post.assert_awaited_once()
        payload = adapter._api_post.await_args.args[1]
        assert payload["channel_id"] == "channel123"
        assert len(payload["file_ids"]) == 3


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------


from plugins.platforms.email.adapter import EmailAdapter


class TestEmailMultiImage:
    @pytest.fixture
    def adapter(self):
        a = object.__new__(EmailAdapter)
        a._address = "bot@example.com"
        a._password = "secret"
        a._smtp_host = "smtp.example.com"
        a._smtp_port = 587
        a._thread_context = {}
        return a

    def test_local_files_attached_in_single_email(self, adapter, tmp_path):
        """3 local images → one SMTP send with 3 attachments."""
        paths = []
        for i in range(3):
            p = tmp_path / f"img_{i}.png"
            p.write_bytes(b"\x89PNG" + b"\x00" * 20)
            paths.append(p)

        images = [(f"file://{p}", f"alt {i}") for i, p in enumerate(paths)]

        with patch.object(
            adapter, "_send_email_with_attachments", MagicMock(return_value="<msgid@x>")
        ) as mock_send:
            _run(adapter.send_multiple_images("user@example.com", images))

        mock_send.assert_called_once()
        to_addr, body, file_paths = mock_send.call_args.args
        assert to_addr == "user@example.com"
        assert len(file_paths) == 3
        assert "alt 0" in body


