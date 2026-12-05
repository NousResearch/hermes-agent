"""A comment plus several forwarded posts reach the agent as one turn, in the order they were sent.

Telegram delivers every forwarded post as its own update, and the adapter batches text, photos and
albums on separate timers. A forwarded text that follows a photo flushed first and started a turn
while the photo batch was still debouncing, so the burst ran as two turns in reverse order. Driven
through the real handlers and the real per-chat FIFO update processor, in production order.
"""

import asyncio
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from plugins.platforms.telegram.update_admission import PerChatUpdateProcessor
from tests.gateway.test_telegram_documents import _make_file_obj, _make_message, _make_photo
from tests.plugins.platforms.telegram.test_text_then_photo_one_turn import _adapter, _text, _update
from tests.waiting import async_wait_until


def _burst_adapter():
    adapter = _adapter()
    adapter._media_batch_delay_seconds = 0.8  # production burst window: longer than the short-text delay
    adapter._app = SimpleNamespace(update_processor=PerChatUpdateProcessor(8))
    return adapter


def _photo(name: str, message_id: int, *, user_id: int = 1, album=None, release: Optional[asyncio.Event] = None):
    file_obj = _make_file_obj(name.encode())
    if release is not None:
        async def download():
            await release.wait()
            return bytearray(name.encode())
        file_obj.download_as_bytearray = AsyncMock(side_effect=download)
    msg = _make_message(photo=[_make_photo(file_obj)], media_group_id=album)
    msg.message_id, msg.from_user.id, msg.reply_to_message = message_id, user_id, None
    return msg


def _comment(text: str, message_id: int, *, user_id: int = 1):
    msg = _text(text, user_id)
    msg.message_id = message_id
    return msg


def _feed(adapter, msg) -> asyncio.Task:
    """One Telegram update through the per-chat FIFO, as PTB would schedule it."""
    update = _update(msg)
    update.effective_chat = msg.chat
    handler = adapter._handle_media_message if msg.photo else adapter._handle_text_message
    return asyncio.create_task(adapter._app.update_processor.do_process_update(update, handler(update, MagicMock())))


def _settled(adapter) -> bool:
    return adapter.handle_message.await_count > 0 and not any((
        adapter._pending_text_batches, adapter._pending_text_batch_tasks, adapter._pending_photo_batches,
        adapter._pending_photo_batch_tasks, adapter._media_group_events, adapter._committed_flush_tasks))


async def _turns(adapter, *messages, release: Optional[asyncio.Event] = None):
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
               new=AsyncMock(side_effect=lambda data, **_kw: f"/cache/{data.decode()}.jpg")):
        updates = [_feed(adapter, msg) for msg in messages]
        if release is not None:  # the earlier batch flushes while the last update is still downloading
            await async_wait_until(lambda: not adapter._pending_photo_batches and (
                adapter._committed_flush_tasks or adapter.handle_message.await_count), timeout=5, what="first batch flushed")
            release.set()
        await asyncio.gather(*updates)
        await async_wait_until(lambda: _settled(adapter), timeout=15, what="burst dispatched")
    return [(c.args[0].text, c.args[0].media_urls) for c in adapter.handle_message.await_args_list]


@pytest.mark.asyncio
async def test_comment_photo_post_and_text_post_are_one_turn_in_order():
    turns = await _turns(_burst_adapter(), _comment("remind me about these", 1), _photo("post", 2),
                         _comment("second forwarded post", 3))
    assert turns == [("remind me about these\n\nsecond forwarded post", ["/cache/post.jpg"])]


@pytest.mark.asyncio
async def test_album_then_single_photo_is_one_turn_in_order():
    turns = await _turns(_burst_adapter(), _photo("a1", 1, album="g1"), _photo("a2", 2, album="g1"), _photo("p3", 3))
    assert turns == [("", ["/cache/a1.jpg", "/cache/a2.jpg", "/cache/p3.jpg"])]


@pytest.mark.asyncio
async def test_photo_still_downloading_joins_the_flushed_burst():
    release = asyncio.Event()
    turns = await _turns(_burst_adapter(), _photo("p1", 1), _photo("p2", 2, release=release), release=release)
    assert turns == [("", ["/cache/p1.jpg", "/cache/p2.jpg"])]


@pytest.mark.asyncio
async def test_lone_message_is_not_held():
    adapter = _burst_adapter()
    await _feed(adapter, _comment("hello", 1))
    # Well under the burst hold cap: nothing else is arriving, so the text flushes on its own timer.
    await async_wait_until(lambda: adapter.handle_message.await_count == 1, timeout=2, what="lone text dispatched")


@pytest.mark.asyncio
async def test_burst_never_merges_two_senders():
    """The other sender's text flushes while this sender's burst is held: it runs as its own turn."""
    adapter = _burst_adapter()
    adapter._is_user_authorized_from_message = lambda _msg: True
    turns = await _turns(adapter, _photo("p1", 1, user_id=1), _comment("mine", 2, user_id=1),
                         _comment("theirs", 3, user_id=2))
    assert sorted(turns) == [("mine", ["/cache/p1.jpg"]), ("theirs", [])]
