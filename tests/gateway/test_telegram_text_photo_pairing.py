import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.event import MessageType
from plugins.platforms.telegram import adapter as telegram_adapter
from plugins.platforms.telegram.telegram_text_photo_pairing import (
    absorb_claimed_text, claim_pending_text, release_text_claim,
)
from tests.gateway.test_telegram_documents import _make_file_obj, _make_update
from tests.gateway.test_telegram_reply_quote import _make_adapter, _make_message


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict_after_claim", [False, True])
async def test_conflicting_reply_targets_flush_as_separate_turns(conflict_after_claim):
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    adapter._text_batch_delay_seconds = 0
    adapter._media_batch_delay_seconds = 0
    text = _make_message(text="question", reply_to_text="first", reply_to_id=43)
    photo = _make_message(text="", reply_to_text="second", reply_to_id=44)
    photo.photo = [SimpleNamespace()]
    pending = adapter._build_message_event(text, MessageType.TEXT)
    event = adapter._build_message_event(photo, MessageType.PHOTO)
    event.media_urls = ["photo.jpg"]
    key = adapter._text_batch_key(pending)
    adapter._pending_text_batches[key] = pending
    if conflict_after_claim:
        event.reply_to_message_id = "43"
        event.reply_to_text = "first"
    claim_pending_text(adapter, photo, event)
    if conflict_after_claim:
        event.reply_to_message_id = "44"
        event.reply_to_text = "second"
    absorb_claimed_text(adapter, photo, event)
    release_text_claim(adapter, photo)
    adapter._pending_photo_batches["photo"] = event
    await asyncio.gather(adapter._flush_text_batch(key), adapter._flush_photo_batch("photo"))
    turns = [call.args[0] for call in adapter.handle_message.await_args_list]
    assert {turn.reply_to_message_id for turn in turns} == {"43", "44"}
    assert len(turns) == 2
    assert next(turn for turn in turns if turn.reply_to_message_id == "43").text == "question"


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up", [False, True])
async def test_photo_pairs_with_matching_overflow_text(follow_up):
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    first = _make_message(text="x" * 4000, reply_to_text="first", reply_to_id=43)
    second = _make_message(text="second question", reply_to_text="second", reply_to_id=44)
    photo = _make_message(text="", reply_to_text="second", reply_to_id=44)
    photo.photo = [SimpleNamespace()]
    first_event = adapter._build_message_event(first, MessageType.TEXT)
    second_event = adapter._build_message_event(second, MessageType.TEXT)
    photo_event = adapter._build_message_event(photo, MessageType.PHOTO)
    photo_event.media_urls = ["photo.jpg"]
    adapter._enqueue_text_event(first_event)
    adapter._enqueue_text_event(second_event)
    claim_pending_text(adapter, photo, photo_event)
    await adapter._route_photo_event(photo, photo_event)
    release_text_claim(adapter, photo)
    if follow_up:
        third = _make_message(text="third question", reply_to_text="third", reply_to_id=45)
        adapter._enqueue_text_event(adapter._build_message_event(third, MessageType.TEXT))
    await asyncio.wait_for(asyncio.gather(
        *adapter._pending_text_batch_tasks.values(), *adapter._pending_photo_batch_tasks.values(),
    ), timeout=5)

    turns = [call.args[0] for call in adapter.handle_message.await_args_list]
    expected = ["43", "44", "45"] if follow_up else ["43", "44"]
    assert [turn.reply_to_message_id for turn in turns] == expected
    assert turns[0].text == first.text
    assert turns[1].text == second.text
    assert turns[1].media_urls == ["photo.jpg"]
    assert not adapter._pending_text_batches


def _enqueue_reply(adapter, target, text):
    message = _make_message(text=text, reply_to_text=f"quoted {target}", reply_to_id=target)
    message.message_id = 1000 + target
    event = adapter._build_message_event(message, MessageType.TEXT)
    key = adapter._text_batch_slot(event)
    adapter._enqueue_text_event(event)
    return key


def _photo_message(message_id, target=None):
    message = _make_message(text="", reply_to_text=f"quoted {target}" if target else None, reply_to_id=target)
    message.message_id = message_id
    message.caption = message.sticker = message.voice = message.audio = message.video = message.document = None
    message.photo = [SimpleNamespace()]
    message.reply_text = AsyncMock()
    return message


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["live", "replay"])
async def test_unquoted_photo_burst_keeps_absorbed_reply_in_order(disconnect):
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    first_photo = _photo_message(1000)
    event = adapter._build_message_event(first_photo, MessageType.PHOTO)
    event.media_urls = ["first.jpg"]
    await adapter._route_photo_event(first_photo, event)

    first_text = "x" * 4000
    _enqueue_reply(adapter, 43, first_text)
    _enqueue_reply(adapter, 44, "second question")
    next_photo = _photo_message(1045, target=44)
    event = adapter._build_message_event(next_photo, MessageType.PHOTO)
    event.media_urls = ["second.jpg"]
    claim_pending_text(adapter, next_photo, event)
    await adapter._route_photo_event(next_photo, event)
    release_text_claim(adapter, next_photo)

    if disconnect:
        await adapter.disconnect()
        adapter.handle_message.assert_not_awaited()
        adapter._mark_connected()
    await asyncio.wait_for(adapter._settle_delayed_inbound(), timeout=10)

    turns = [call.args[0] for call in adapter.handle_message.await_args_list]
    assert [turn.reply_to_message_id for turn in turns] == ["43", "44"]
    assert [turn.text for turn in turns] == [first_text, "second question"]
    assert [turn.media_urls for turn in turns] == [[], ["first.jpg", "second.jpg"]]


@pytest.mark.asyncio
async def test_photo_claim_pairs_after_reply_starts_waiting(monkeypatch):
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    adapter._is_callback_user_authorized = lambda *args, **kwargs: True
    first_text = "x" * 4000
    first_key = _enqueue_reply(adapter, 43, first_text)
    _enqueue_reply(adapter, 44, "second question")
    first_flush = adapter._pending_text_batch_tasks[first_key]
    second_waiting_for_first = asyncio.Event()
    photo_claimed = asyncio.Event()
    wait_earlier_batches = telegram_adapter.wait_earlier_batches

    async def observe_batch_wait(adapter, event, lanes):
        if event.message_type == MessageType.TEXT:
            if event.reply_to_message_id == "44":
                second_waiting_for_first.set()
            if event.reply_to_message_id == "43":
                await photo_claimed.wait()
        await wait_earlier_batches(adapter, event, lanes)

    async def get_file():
        photo_claimed.set()
        await first_flush
        # Let the reply already blocked on 43 resume before the download completes.
        await asyncio.sleep(0)
        return _make_file_obj()

    monkeypatch.setattr(telegram_adapter, "wait_earlier_batches", observe_batch_wait)
    monkeypatch.setattr(telegram_adapter, "cache_image_from_bytes_async", AsyncMock(return_value="paired.jpg"))
    photo = _photo_message(1045, target=44)
    photo.photo[0].get_file = get_file
    await asyncio.wait_for(second_waiting_for_first.wait(), timeout=10)
    await asyncio.wait_for(adapter._handle_media_message(_make_update(photo), None), timeout=10)
    await asyncio.wait_for(adapter._settle_delayed_inbound(), timeout=10)

    turns = [call.args[0] for call in adapter.handle_message.await_args_list]
    assert [turn.reply_to_message_id for turn in turns] == ["43", "44"]
    assert [turn.text for turn in turns] == [first_text, "second question"]
    assert [turn.media_urls for turn in turns] == [[], ["paired.jpg"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [False, True], ids=["pending-first", "committed-first"])
async def test_failed_photo_download_keeps_absorbed_reply_in_order(committed):
    adapter = _make_adapter()
    adapter._is_callback_user_authorized = lambda *args, **kwargs: True
    first_dispatch_started = asyncio.Event()
    finish_first_dispatch = asyncio.Event()
    failure_reported = asyncio.Event()
    turns = []

    async def handle(event):
        if committed and event.reply_to_message_id == "43":
            first_dispatch_started.set()
            await finish_first_dispatch.wait()
        turns.append(event)

    async def report_failure(*args, **kwargs):
        failure_reported.set()

    adapter.handle_message = handle
    first_text = "x" * 4000
    _enqueue_reply(adapter, 43, first_text)
    if committed:
        await asyncio.wait_for(first_dispatch_started.wait(), timeout=10)
    _enqueue_reply(adapter, 44, "second question")
    photo = _photo_message(1045, target=44)
    photo.photo[0].get_file = AsyncMock(side_effect=RuntimeError("download failure"))
    photo.reply_text.side_effect = report_failure
    media_handler = asyncio.create_task(adapter._handle_media_message(_make_update(photo), None))
    try:
        await asyncio.wait_for(failure_reported.wait(), timeout=10)
    finally:
        finish_first_dispatch.set()
    await asyncio.wait_for(media_handler, timeout=10)
    await asyncio.wait_for(adapter._settle_delayed_inbound(), timeout=10)

    assert [turn.reply_to_message_id for turn in turns] == ["43", "44"]
    assert turns[0].text == first_text
    assert turns[1].text.startswith("second question")
    assert "could not be downloaded" in turns[1].text
    assert turns[1].media_urls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["live", "replay"])
async def test_paired_photo_burst_keeps_original_position_when_second_photo_joins(disconnect):
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    _enqueue_reply(adapter, 43, "first question")
    first_photo = _photo_message(1044, target=43)
    first_event = adapter._build_message_event(first_photo, MessageType.PHOTO)
    first_event.media_urls = ["first.jpg"]
    claim_pending_text(adapter, first_photo, first_event)
    await adapter._route_photo_event(first_photo, first_event)
    release_text_claim(adapter, first_photo)

    _enqueue_reply(adapter, 44, "second question")
    second_photo = _photo_message(1046, target=43)
    second_event = adapter._build_message_event(second_photo, MessageType.PHOTO)
    second_event.media_urls = ["second.jpg"]
    await adapter._route_photo_event(second_photo, second_event)

    if disconnect:
        await adapter.disconnect()
        adapter.handle_message.assert_not_awaited()
        adapter._mark_connected()
    await asyncio.wait_for(adapter._settle_delayed_inbound(), timeout=10)

    turns = [call.args[0] for call in adapter.handle_message.await_args_list]
    assert [turn.reply_to_message_id for turn in turns] == ["43", "44"]
    assert [turn.text for turn in turns] == ["first question", "second question"]
    assert [turn.media_urls for turn in turns] == [["first.jpg", "second.jpg"], []]
