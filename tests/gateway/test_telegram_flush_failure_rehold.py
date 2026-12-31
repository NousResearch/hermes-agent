"""Telegram: a buffered event failing before acceptance is re-held, not silently lost (#160276),
and an event the gateway already accepted is never re-held (that would deliver it twice)."""

import asyncio

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SessionSource
from gateway.platforms.event import MessageEvent, MessageType


def _adapter(accepted_texts):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    held, dispatched = [], []
    adapter._hold_inbound_event = lambda ev, *, where, schedule=True: held.append((ev.text, where))

    async def handle(ev):  # fails like a thread-exhausted host: "can't start new thread"
        dispatched.append(ev.text)
        ev._gateway_accepted = ev.text in accepted_texts
        raise RuntimeError("can't start new thread")

    adapter.handle_message = handle
    return adapter, held, dispatched


def _event(text):
    return MessageEvent(
        text=text, message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm", user_id="1"))


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted, expected_held", [
    (False, [("msg", "text-flush-failed")]),
    (True, []),
])
async def test_flush_failure_reholds_only_unaccepted_events(accepted, expected_held):
    adapter, held, dispatched = _adapter({"msg"} if accepted else set())
    pending = {"k": _event("msg")}

    with pytest.raises(RuntimeError, match="can't start new thread"):
        await adapter._flush_buffered(pending, {}, "k", 0, "text", pause=lambda _: asyncio.sleep(0))

    assert dispatched == ["msg"]
    assert pending == {}
    assert held == expected_held


@pytest.mark.asyncio
async def test_failed_redispatch_does_not_rehold_an_accepted_event():
    adapter, held, dispatched = _adapter({"accepted"})
    adapter._held_inbound_events = [_event("accepted"), _event("next")]

    await adapter._redispatch_held_inbound()

    assert dispatched == ["accepted"]
    assert held == [("next", "redispatch-failed")]


@pytest.mark.asyncio
async def test_message_held_through_a_failed_replay_goes_out_after_the_next_good_handoff():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    failures, delivered = [1, 1], []  # the flush, then its one immediate replay

    async def handle(ev):
        if ev.text == "first" and failures:
            failures.pop()
            raise RuntimeError("can't start new thread")
        ev._gateway_accepted = True
        delivered.append(ev.text)

    async def flush(text):
        await adapter._flush_buffered({"k": _event(text)}, {}, "k", 0, "text", pause=lambda _: asyncio.sleep(0))

    adapter.handle_message, adapter._should_drop_delayed_delivery = handle, lambda: False
    with pytest.raises(RuntimeError):
        await flush("first")
    await adapter._held_inbound_redispatch_task
    assert delivered == []
    await flush("second")
    await adapter._held_inbound_redispatch_task
    assert delivered == ["second", "first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["flush", "replay"])
async def test_handoff_cancelled_after_acceptance_is_not_held_again(path):
    """A disconnect can cancel the hand-off while it awaits the busy notice, after the message was queued."""
    adapter, held, _ = _adapter(set())

    async def cancelled(ev):
        ev._gateway_accepted = True
        raise asyncio.CancelledError

    adapter.handle_message = cancelled
    with pytest.raises(asyncio.CancelledError):
        if path == "flush":
            await adapter._flush_buffered({"k": _event("msg")}, {}, "k", 0, "text", pause=lambda _: asyncio.sleep(0))
        else:
            adapter._held_inbound_events = [_event("msg"), _event("next")]
            await adapter._redispatch_held_inbound()
    assert held == ([] if path == "flush" else [("next", "redispatch-cancelled")])
