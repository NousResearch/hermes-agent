"""Regression for #160210: a text link is not a delivered image."""

import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from plugins.platforms.mattermost.adapter import MattermostAdapter
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["slack", "mattermost"])
@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize("link_ok", [True, False])
async def test_batch_success_requires_image_delivery(platform, with_image, link_ok, monkeypatch, tmp_path):
    from utils import url_safety

    monkeypatch.setattr(url_safety, "is_safe_url", lambda _url: False)
    config = PlatformConfig(enabled=True, token="test-token")
    if platform == "slack":
        adapter = SlackAdapter(config)
        adapter._app = MagicMock()
        adapter._dm_target = AsyncMock(return_value="channel")
        upload = AsyncMock()
        client = MagicMock()
        client.files_upload_v2 = upload
        adapter._client_for = MagicMock(return_value=client)
        adapter._record_uploaded_file_thread = MagicMock()
    else:
        adapter = MattermostAdapter(config)
        upload = AsyncMock(return_value="image-id")
        adapter._upload_file = upload
        adapter._post_message = AsyncMock(return_value={"id": "image-post"})
    adapter.send = AsyncMock(return_value=SendResult(success=link_ok, message_id="link"))
    url = "http://169.254.169.254/latest/meta-data/"

    images = [(url, "metadata")]
    if with_image:
        image = tmp_path / "image.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n")
        images.append((image.as_uri(), "picture"))

    result = await adapter.send_multiple_images("channel", images)

    adapter.send.assert_awaited_once_with("channel", f"metadata\n{url}", metadata=None)
    if with_image:
        upload.assert_awaited_once()
    else:
        upload.assert_not_awaited()
    assert result.success is with_image
    assert result.error == (None if with_image else "all images failed to send")
    assert result.link_fallback is (link_ok and not with_image)  # a refused link send reached no one


class _LinkOnlyAdapter(BasePlatformAdapter):
    """No native ``send_image``: the URL as text IS this platform's image delivery."""

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="text")


class _NativeAdapter(_LinkOnlyAdapter):
    """A native ``send_image`` whose upload was refused, falling back to the base link send."""

    async def send_image(self, chat_id, image_url, caption=None, reply_to=None, metadata=None):
        return await super().send_image(chat_id, image_url, caption, reply_to, metadata=metadata)


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_cls, delivered", [(_NativeAdapter, False), (_LinkOnlyAdapter, True)])
async def test_base_batch_counts_a_link_only_where_it_is_the_image(adapter_cls, delivered):
    adapter = adapter_cls(PlatformConfig(enabled=True, token="t"), Platform.SIGNAL)

    sent = await adapter.send_image("chat", "https://example.com/cat.png", "cat")
    result = await adapter.send_multiple_images("chat", [("https://example.com/cat.png", "cat")])

    assert sent.success is True  # the link itself went out either way
    assert result.success is delivered


@pytest.mark.asyncio
async def test_telegram_linked_photo_is_not_delivered_but_keeps_its_footer(monkeypatch):
    from gateway.runtime_footer import caption_landed, caption_with_footer
    from plugins.platforms.telegram.telegram_album import send_photo_album

    monkeypatch.setitem(sys.modules, "telegram", types.ModuleType("telegram"))  # no media groups
    adapter = types.SimpleNamespace(
        name="telegram", media_caption_limit=1024, _is_animation_url=lambda _url: False,
        send_image=AsyncMock(return_value=SendResult(success=True, message_id="text", link_fallback=True)))
    images, _ = caption_with_footer(adapter, [("https://example.com/cat.png", "cat")], "model · 5%")

    result = await send_photo_album(adapter, "chat", images)

    assert result.success is False
    assert caption_landed(result, images) is True  # the link text carried the footer: no second footer


class _RecordingAdapter(_NativeAdapter):
    """Records chat text; its native upload fails (a CDN 500)."""

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.texts.append(content)
        return SendResult(success=True, message_id="text")

    async def send_image_file(self, chat_id, image_path, caption=None, reply_to=None, metadata=None, **kwargs):
        return SendResult(success=False, error="upload failed: HTTP 500")


@pytest.mark.asyncio
@pytest.mark.parametrize("image_url, link_shown", [("file:///srv/cat.png", False), ("https://example.com/cat.png", True)])
async def test_failed_image_batch_tells_the_user_once(image_url, link_shown):
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource

    adapter = _RecordingAdapter(PlatformConfig(enabled=True, token="t"), Platform.SIGNAL)
    adapter.texts = []
    event = MessageEvent(text="", source=SessionSource(platform=Platform.SIGNAL, chat_id="chat"))

    await adapter._send_image_batch(event, [(image_url, "")], {}, 0.0, lambda _result: None)

    # Upload refused: one notice. Native send refused but the URL went out as text: no second notice.
    notices = [t for t in adapter.texts if "Couldn't deliver the image" in t]
    assert (adapter.texts == [image_url]) is link_shown
    assert len(notices) == (0 if link_shown else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("permanent, notified, notices", [(False, False, 0), (True, False, 1), (True, True, 0)])
async def test_deferred_photo_only_suppresses_its_own_failure_notice(permanent, notified, notices):
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource

    adapter = _RecordingAdapter(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
    adapter.texts = []
    event = MessageEvent(text="", source=SessionSource(platform=Platform.TELEGRAM, chat_id="chat"))
    images = [(f"https://example.org/{i}.png", "") for i in range(3)]
    failed = [(images[0][0], "flood control")]
    if permanent:
        failed.append((images[1][0], "Bad Gateway"))
    adapter.send_multiple_images = AsyncMock(return_value=SendResult(
        success=True, raw_response={"failed": failed, "deferred": [images[0][0]], "failure_notice_sent": notified}))

    await adapter._send_image_batch(event, images, {}, 0.0, lambda _result: None)

    assert len(adapter.texts) == notices


@pytest.mark.asyncio
async def test_telegram_gif_only_batch_reports_its_link_fallback(monkeypatch):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    monkeypatch.setitem(sys.modules, "telegram", types.SimpleNamespace(InputMediaPhoto=object))
    adapter = types.SimpleNamespace(
        name="telegram", _bot=object(), _is_animation_url=lambda url: url.endswith(".gif"),
        send_animation=AsyncMock(return_value=SendResult(success=True, message_id="text", link_fallback=True)))

    result = await TelegramAdapter.send_multiple_images(adapter, "chat", [("https://example.com/cat.gif", "")])

    # The GIF went out as its URL in text: not delivered, but no "couldn't deliver" notice either.
    assert result.success is False
    assert result.link_fallback is True
