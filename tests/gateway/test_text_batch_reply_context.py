"""Reply context survives the inbound text batch.

The batch merges chunks a sender typed in quick succession into one turn, but a merged event has one
set of ``reply_to_*`` fields. Before this, the batch copied only text and media, so a reply sent right
after a plain message reached the agent with no quote, and a reply to Y that joined a batch replying to
X reached it under X's quote. The busy paths got the same rules in a577a59ab5; these pin the idle batch.
"""

import asyncio
from typing import Any

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.waiting import async_wait_until


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True), Platform.TELEGRAM)
        self._text_batch_delay_seconds = 0.0
        self._text_batch_split_delay_seconds = 0.0
        self.dispatched: list = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        pass

    async def send(self, *a: Any, **k: Any) -> None:
        pass

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {}

    async def handle_message(self, event: MessageEvent) -> None:
        self.dispatched.append(event)


def _event(text: str, reply_to: str | None = None) -> MessageEvent:
    event = MessageEvent(text=text, message_type=MessageType.TEXT,
                         source=SessionSource(platform=Platform.TELEGRAM, chat_id="c", chat_type="dm", user_id="u"))
    if reply_to is not None:
        event.reply_to_message_id, event.reply_to_text = reply_to, f"quoted {reply_to}"
    return event


async def _drain(adapter: _Adapter) -> None:
    """Every batch flushed and every flush task finished (the early flush of a conflicting batch too)."""
    await async_wait_until(lambda: not adapter._pending_text_batches and all(
        t.done() for t in [*adapter._pending_text_batch_tasks.values(), *adapter._background_tasks]),
        what="text batches flushed")


@pytest.mark.asyncio
async def test_reply_after_plain_message_keeps_its_quote():
    """"look at this" then a reply to message 7: one turn, and the agent still sees what was quoted."""
    adapter = _Adapter()
    adapter._enqueue_text_event(_event("look at this"))
    adapter._enqueue_text_event(_event("why did this fail?", reply_to="7"))
    await _drain(adapter)
    assert len(adapter.dispatched) == 1
    turn = adapter.dispatched[0]
    assert turn.text == "look at this\nwhy did this fail?"
    assert (turn.reply_to_message_id, turn.reply_to_text) == ("7", "quoted 7")


@pytest.mark.asyncio
async def test_replies_to_different_messages_stay_separate_turns_in_order():
    """A merged turn can carry one quote, so a reply to Y never rides under X's quote: X's batch goes
    first, on its own, and the reply to Y starts the next batch."""
    adapter = _Adapter()
    adapter._enqueue_text_event(_event("about X", reply_to="1"))
    adapter._enqueue_text_event(_event("about Y", reply_to="2"))
    await _drain(adapter)
    assert [(e.text, e.reply_to_message_id, e.reply_to_text) for e in adapter.dispatched] == [
        ("about X", "1", "quoted 1"), ("about Y", "2", "quoted 2")]


@pytest.mark.asyncio
async def test_follow_up_without_a_quote_joins_the_reply_batch():
    """A plain follow-up after a reply has no quote of its own to lose: it joins, the quote stays."""
    adapter = _Adapter()
    adapter._enqueue_text_event(_event("about X", reply_to="1"))
    adapter._enqueue_text_event(_event("and also this"))
    await _drain(adapter)
    assert [(e.text, e.reply_to_message_id) for e in adapter.dispatched] == [("about X\nand also this", "1")]


@pytest.mark.asyncio
async def test_telegram_early_flushed_batch_dispatches_before_the_next_one():
    """Telegram dispatches batches through a committed chain (a batch waits for the one before it).
    The batch flushed early for a conflicting reply joins that chain: while X's dispatch is still in
    flight, the reply to Y waits for it instead of overtaking it (zero batch delays: the worst case)."""
    from tests.gateway.test_telegram_text_batching import TestHoldInboundAcrossReconnect, _make_adapter

    adapter = _make_adapter()
    TestHoldInboundAcrossReconnect._zero_batch_delays(adapter)
    adapter._background_tasks = set()
    release_x, log = asyncio.Event(), []

    async def _handle(event):
        log.append(("enter", event.text))
        if event.text == "about X":
            await release_x.wait()  # e.g. a forum-topic create on the way to the session
        log.append(("exit", event.text))

    adapter.handle_message = _handle
    adapter._enqueue_text_event(_event("about X", reply_to="1"))
    adapter._enqueue_text_event(_event("about Y", reply_to="2"))
    await async_wait_until(lambda: ("enter", "about X") in log, what="X dispatched")
    assert ("enter", "about Y") not in log  # Y waits behind X, not beside it
    release_x.set()
    await async_wait_until(lambda: ("exit", "about Y") in log, what="Y dispatched")
    assert log == [("enter", "about X"), ("exit", "about X"), ("enter", "about Y"), ("exit", "about Y")]
