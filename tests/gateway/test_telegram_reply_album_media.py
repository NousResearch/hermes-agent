"""A reply to one item of a Telegram album reaches the agent with the whole album (#181503)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_media_group import remember_album_item, tracking_album_item


def _photo(message_id, group, chat_id=1):
    return SimpleNamespace(message_id=message_id, media_group_id=group, chat=SimpleNamespace(id=chat_id))


async def _attached(adapter, replied_to):
    adapter._download_observed_media = AsyncMock(side_effect=lambda msg, _what: (
        "ok", CachedMedia(f"{msg.chat.id}-{msg.message_id}.jpg", "image/jpeg", "image", "photo")))
    event = MessageEvent(text="describe these", message_type=MessageType.TEXT)
    await adapter._cache_replied_media(SimpleNamespace(reply_to_message=replied_to), event)
    return event.media_urls


@pytest.mark.asyncio
async def test_reply_to_one_album_item_attaches_the_album_in_order_and_nothing_else():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    # The user's album arrives out of order; another chat reuses the group id; the bot sent an album too.
    for msg in (_photo(12, "a"), _photo(10, "a"), _photo(11, "a"), _photo(10, "a", chat_id=2)):
        with tracking_album_item(adapter, msg):
            pass
    for msg in (_photo(20, "bot"), _photo(21, "bot")):
        remember_album_item(adapter, msg)

    for replied_id in (10, 12):
        assert await _attached(adapter, _photo(replied_id, "a")) == ["1-10.jpg", "1-11.jpg", "1-12.jpg"]
    assert await _attached(adapter, _photo(21, "bot")) == ["1-20.jpg", "1-21.jpg"]
    assert await _attached(adapter, _photo(30, None)) == ["1-30.jpg"]
    assert await _attached(adapter, _photo(40, "before-restart")) == ["1-40.jpg"]


@pytest.mark.asyncio
async def test_album_items_are_downloaded_one_at_a_time():
    """With a small connection pool, downloads started together time out waiting, the replied-to photo's too."""
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    for message_id in range(10, 14):
        remember_album_item(adapter, _photo(message_id, "a"))
    busy = False

    async def download(msg, _what):
        nonlocal busy
        if busy:
            return "failed", None
        busy = True
        await asyncio.sleep(0)
        busy = False
        return "ok", CachedMedia(f"{msg.message_id}.jpg", "image/jpeg", "image", "photo")

    adapter._download_observed_media = download
    event = MessageEvent(text="describe these", message_type=MessageType.TEXT)
    await adapter._cache_replied_media(SimpleNamespace(reply_to_message=_photo(13, "a")), event)
    assert event.media_urls == ["10.jpg", "11.jpg", "12.jpg", "13.jpg"]
