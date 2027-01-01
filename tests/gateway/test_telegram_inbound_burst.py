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


def _placed(msg, message_id: int, thread: Optional[int], reply_to: Optional[int]):
    """Give ``msg`` its id, its DM topic (a real topic message gets its own FIFO lane) and a quoted reply."""
    msg.message_id, msg.quote = message_id, None
    if thread is not None:
        msg.message_thread_id, msg.is_topic_message, msg.forum_topic_created = thread, True, None
    msg.reply_to_message = None
    if reply_to is not None:
        msg.reply_to_message = replied = _make_message()
        replied.message_id, replied.text, replied.entities, replied.from_user.id = reply_to, f"quoted {reply_to}", None, 5
    return msg


def _photo(name: str, message_id: int, *, user_id: int = 1, album=None, release: Optional[asyncio.Event] = None,
           thread: Optional[int] = None, reply_to: Optional[int] = None):
    file_obj = _make_file_obj(name.encode())
    if release is not None:
        async def download():
            await release.wait()
            return bytearray(name.encode())
        file_obj.download_as_bytearray = AsyncMock(side_effect=download)
    msg = _make_message(photo=[_make_photo(file_obj)], media_group_id=album)
    msg.from_user.id = user_id
    return _placed(msg, message_id, thread, reply_to)


def _comment(text: str, message_id: int, *, user_id: int = 1, thread: Optional[int] = None,
             reply_to: Optional[int] = None):
    return _placed(_text(text, user_id), message_id, thread, reply_to)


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


@pytest.mark.asyncio
async def test_shared_dm_threads_keep_separate_bursts():
    """``dm_threads: shared`` gives two threads one session, but each thread keeps its own turn and answer."""
    adapter = _burst_adapter()
    adapter.config.extra["dm_threads"] = "shared"
    turns = await _turns(adapter, _photo("p1", 1, thread=501), _comment("about this", 2, thread=501),
                         _comment("other thread", 3, thread=777))
    assert sorted(turns) == [("about this", ["/cache/p1.jpg"]), ("other thread", [])]


@pytest.mark.asyncio
async def test_reset_drops_a_held_burst():
    """A /new or /stop while a burst is held discards it: only what the user sent afterwards becomes a turn."""
    adapter = _burst_adapter()
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
               new=AsyncMock(side_effect=lambda data, **_kw: f"/cache/{data.decode()}.jpg")):
        await asyncio.gather(_feed(adapter, _photo("p1", 1)), _feed(adapter, _comment("before reset", 2)))
        # The text batch flushed and leads the burst while the photo batch still debounces.
        await async_wait_until(lambda: not adapter._pending_text_batches and adapter._committed_flush_tasks,
                               timeout=5, what="text leads the burst")
        session_key = adapter._event_session_key(next(iter(adapter._pending_photo_batches.values())))
        adapter._discard_text_debounce(session_key)  # where the base adapter honours /new, /stop and /reset
        await _feed(adapter, _comment("after reset", 3))
        await async_wait_until(lambda: _settled(adapter), timeout=15, what="post-reset turn dispatched")
    assert [(c.args[0].text, c.args[0].media_urls) for c in adapter.handle_message.await_args_list] == [("after reset", [])]


@pytest.mark.asyncio
async def test_quoted_question_after_a_photo_keeps_its_quote():
    adapter = _burst_adapter()
    await _turns(adapter, _photo("p1", 1), _comment("what is this?", 2, reply_to=900))
    [event] = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert (event.text, event.media_urls) == ("what is this?", ["/cache/p1.jpg"])
    assert (event.reply_to_message_id, event.reply_to_text) == ("900", "quoted 900")


@pytest.mark.asyncio
async def test_conflicting_replies_stay_separate_turns():
    adapter = _burst_adapter()
    await _turns(adapter, _photo("p1", 1, reply_to=900), _comment("and this one?", 2, reply_to=901))
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert sorted((e.text, e.media_urls, e.reply_to_message_id) for e in events) == [
        ("", ["/cache/p1.jpg"], "900"), ("and this one?", [], "901")]


@pytest.mark.asyncio
async def test_download_in_another_topic_does_not_hold_the_burst():
    """Same user, photo in topic 10, a slow photo download in topic 20: topic 10 dispatches on time."""
    adapter, release = _burst_adapter(), asyncio.Event()
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
               new=AsyncMock(side_effect=lambda data, **_kw: f"/cache/{data.decode()}.jpg")):
        updates = [_feed(adapter, _photo("p1", 1, thread=10)), _feed(adapter, _photo("p2", 2, thread=20, release=release))]
        try:
            await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5, what="topic 10 dispatched")
        finally:
            release.set()
            await asyncio.gather(*updates)
        first = adapter.handle_message.await_args_list[0].args[0]
        assert (first.media_urls, first.source.thread_id) == (["/cache/p1.jpg"], "10")
        await async_wait_until(lambda: _settled(adapter) and adapter.handle_message.await_count == 2, timeout=15,
                               what="topic 20 dispatched")


@pytest.mark.asyncio
async def test_photo_album_photo_keeps_each_item_in_order():
    """Photos 1 and 4 share the photo-burst batch, the album 2-3 between them has its own: still 1, 2, 3, 4."""
    turns = await _turns(_burst_adapter(), _photo("p1", 1), _photo("a2", 2, album="g2"), _photo("a3", 3, album="g2"),
                         _photo("p4", 4))
    assert turns == [("", ["/cache/p1.jpg", "/cache/a2.jpg", "/cache/a3.jpg", "/cache/p4.jpg"])]
