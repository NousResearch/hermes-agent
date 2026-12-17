"""Google Chat typing cards when turns run concurrently in sibling threads of one space.

The space has one typing-card slot, while each turn's stop and close marks belong to its own thread
(``(chat, thread)``). These tests drive the real message pipeline (``_process_message_background``:
typing metadata, processing hooks, refresh stop) with the Chat API stubbed at the adapter edge.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway.config import PlatformConfig
from gateway.platforms.base import ProcessingOutcome, SendResult
from gateway.platforms.event import MessageEvent
from tests.waiting import async_wait_until

THREAD_A, THREAD_B = "spaces/S/threads/A", "spaces/S/threads/B"


@pytest.fixture()
def adapter():
    from plugins.platforms.google_chat.adapter import GoogleChatAdapter
    return GoogleChatAdapter(PlatformConfig(enabled=True, extra={"project_id": "p"}))


class _Space:
    """Stub Chat API for one space: messages by name in creation order, typing cards per thread."""

    def __init__(self, adapter):
        self.messages, self.cards = {}, {THREAD_A: 0, THREAD_B: 0}
        adapter._create_message, adapter._patch_message = self.create, self.patch

    async def create(self, chat_id, body):
        name = f"spaces/S/messages/M{len(self.messages) + 1}"
        self.messages[name] = [body["thread"]["name"], body["text"]]
        self.cards[body["thread"]["name"]] += body["text"] == t("platform.google_chat.typing.thinking")
        return SendResult(success=True, message_id=name)

    async def patch(self, name, body):
        self.messages[name][1] = body["text"]
        return SendResult(success=True, message_id=name)


def _start_turn(adapter, thread, n):
    source = adapter.build_source(chat_id="spaces/S", chat_name="S", chat_type="group",
                                  user_id="u@example.com", user_name="U", thread_id=thread)
    event = MessageEvent(text=f"msg {n}", source=source, message_id=f"spaces/S/messages/in{n}")
    return asyncio.create_task(adapter._process_message_background(event, f"session-{n}"))


async def _streamed_reply(adapter, thread, text):
    await adapter.send("spaces/S", text, metadata={"thread_id": thread})  # first stream chunk
    await adapter._stop_typing_with_metadata("spaces/S", {"thread_id": thread})  # the agent ended


@pytest.mark.asyncio
async def test_sibling_thread_card_waits_for_the_finishing_turn_to_close(adapter):
    """A streams its reply, its agent ends, and it spends a while before closing; B is still
    working. B's card must not be posted in that while: A would reap the space's one card slot and
    label B's card "no reply". Once A closes, B gets one card in its own thread, and B's reply
    lands in it."""
    space = _Space(adapter)
    keep_typing, send_typing = adapter._keep_typing, adapter.send_typing
    ticks_b = 0

    async def _fast_keep_typing(chat_id, interval=2.0, metadata=None, stop_event=None):
        await keep_typing(chat_id, interval=0.01, metadata=metadata, stop_event=stop_event)

    async def _counted_send_typing(chat_id, metadata=None):
        nonlocal ticks_b
        ticks_b += (metadata or {}).get("thread_id") == THREAD_B
        await send_typing(chat_id, metadata=metadata)

    adapter._keep_typing, adapter.send_typing = _fast_keep_typing, _counted_send_typing
    b_started, a_done = asyncio.Event(), asyncio.Event()
    b_cards_while_a_finished = None

    async def _handler(event):
        nonlocal b_cards_while_a_finished
        if event.source.thread_id == THREAD_A:
            await async_wait_until(lambda: space.cards[THREAD_A] == 1, what="thread A's card")
            b_started.set()
            await async_wait_until(lambda: ticks_b, what="thread B's refresh loop")
            await _streamed_reply(adapter, THREAD_A, "reply A")
            seen = ticks_b  # A persists its turn while B's loop ticks
            await async_wait_until(lambda: ticks_b >= seen + 3, what="3 ticks of thread B")
            b_cards_while_a_finished = space.cards[THREAD_B]
        else:
            await a_done.wait()
            await async_wait_until(lambda: space.cards[THREAD_B], what="thread B's card")
            await _streamed_reply(adapter, THREAD_B, "reply B")

    adapter._message_handler = _handler
    turn_a = _start_turn(adapter, THREAD_A, 1)
    await b_started.wait()
    turn_b = _start_turn(adapter, THREAD_B, 2)
    await turn_a
    a_done.set()
    await turn_b

    assert b_cards_while_a_finished == 0
    assert space.cards == {THREAD_A: 1, THREAD_B: 1}
    assert list(space.messages.values()) == [[THREAD_A, "reply A"], [THREAD_B, "reply B"]]


@pytest.mark.asyncio
async def test_typing_marks_stay_bounded(adapter):
    """Every thread that ran a turn leaves a stop and a close mark; a thread that never posts again
    must not pin them for the life of the process. The newest marks still hold: a straggling
    send_typing for the thread that just closed posts nothing."""
    from plugins.platforms.google_chat.adapter import _TYPING_MARKS_MAX
    adapter._create_message = AsyncMock()
    for n in range(_TYPING_MARKS_MAX + 10):
        thread = f"spaces/S/threads/T{n}"
        await adapter._stop_typing_with_metadata("spaces/S", {"thread_id": thread})
        event = MagicMock()
        event.source.chat_id, event.source.thread_id = "spaces/S", thread
        await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    assert len(adapter._typing_stopped) <= _TYPING_MARKS_MAX
    assert len(adapter._typing_closed) <= _TYPING_MARKS_MAX
    await adapter.send_typing("spaces/S", metadata={"thread_id": thread})
    adapter._create_message.assert_not_awaited()
