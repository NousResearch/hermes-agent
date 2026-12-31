import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.event import MessageType
from plugins.platforms.telegram.telegram_text_photo_pairing import (
    absorb_claimed_text, claim_pending_text, release_text_claim,
)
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
async def test_photo_pairs_with_matching_overflow_text():
    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    adapter._text_batch_delay_seconds = 0
    adapter._media_batch_delay_seconds = 0
    first = _make_message(text="first question", reply_to_text="first", reply_to_id=43)
    second = _make_message(text="second question", reply_to_text="second", reply_to_id=44)
    photo = _make_message(text="", reply_to_text="second", reply_to_id=44)
    photo.photo = [SimpleNamespace()]
    first_event = adapter._build_message_event(first, MessageType.TEXT)
    second_event = adapter._build_message_event(second, MessageType.TEXT)
    photo_event = adapter._build_message_event(photo, MessageType.PHOTO)
    photo_event.media_urls = ["photo.jpg"]
    first_key = adapter._text_batch_slot(first_event)
    adapter._pending_text_batches[first_key] = first_event
    second_key = adapter._text_batch_slot(second_event)
    assert second_key != first_key
    adapter._pending_text_batches[second_key] = second_event

    claim_pending_text(adapter, photo, photo_event)
    absorb_claimed_text(adapter, photo, photo_event)
    release_text_claim(adapter, photo)
    adapter._pending_photo_batches["photo"] = photo_event
    await asyncio.gather(adapter._flush_text_batch(first_key), adapter._flush_photo_batch("photo"))
    turns = {call.args[0].reply_to_message_id: call.args[0] for call in adapter.handle_message.await_args_list}
    assert set(turns) == {"43", "44"}
    assert turns["43"].text == "first question"
    assert turns["44"].text == "second question"
    assert turns["44"].media_urls == ["photo.jpg"]
    assert second_key not in adapter._pending_text_batches
