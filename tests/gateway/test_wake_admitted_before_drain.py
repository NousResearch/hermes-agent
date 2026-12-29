"""A wake admitted before a restart drain begins must still run.

Its producer was told the wake was delivered and will not retry it, so the drain gate and
pending follow-up preservation must not drop it (#138123).
"""

import asyncio

import pytest

from gateway.platforms.event import MessageEvent
from gateway.wake import deliver_wake
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source

WAKE = "[kanban] Task t_1 completed."


async def drain(adapter):
    while adapter._background_tasks:
        await asyncio.gather(*list(adapter._background_tasks), return_exceptions=True)
        await asyncio.sleep(0)


def wake_route():
    runner, adapter = make_restart_runner()
    adapter.gateway_runner = runner
    adapter.set_message_handler(runner._handle_message)
    runner._delivery_adapter_for = lambda source: adapter
    turns = []

    async def agent_turn(event, source, quick_key, run_generation):
        turns.append(event.text)

    runner._handle_message_with_agent = agent_turn
    return runner, adapter, make_restart_source(), turns


@pytest.mark.asyncio
async def test_wake_claimed_before_drain_runs():
    runner, adapter, source, turns = wake_route()
    await deliver_wake(adapter, text=WAKE, source=source)
    runner._draining = True  # /restart begins before the claimed turn reaches the drain gate
    await drain(adapter)
    assert turns == [WAKE]
    assert adapter.sent == []  # no drain notice for work the gateway already accepted


@pytest.mark.asyncio
async def test_wake_queued_before_drain_runs_while_human_input_waits():
    runner, adapter, source, _turns = wake_route()
    key = adapter._event_session_key(MessageEvent(text="", source=source))
    adapter._active_sessions[key] = asyncio.Event()  # a turn is running in this chat
    await deliver_wake(adapter, text=WAKE, source=source)
    runner._draining = True  # /restart begins while the wake waits behind that turn
    event, text = await runner._run_agent_drain_pending(
        {"final_response": "done"}, adapter, source, key
    )
    assert text == WAKE and event.internal  # runs next instead of being discarded

    runner._enqueue_fifo(key, MessageEvent(text="a human follow-up", source=source), adapter)
    event, text = await runner._run_agent_drain_pending(
        {"final_response": "done"}, adapter, source, key
    )
    assert (event, text) == (None, None)
    assert adapter._pending_messages[key].text == "a human follow-up"


@pytest.mark.asyncio
async def test_wake_queued_behind_human_follow_ups_still_runs_during_the_drain():
    """The receipted wake runs next. All three human follow-ups stay queued in order."""
    runner, adapter, source, _turns = wake_route()
    key = adapter._event_session_key(MessageEvent(text="", source=source))
    adapter._active_sessions[key] = asyncio.Event()  # a turn is running in this chat
    for text in ("first human follow-up", "second human follow-up"):
        runner._enqueue_fifo(key, MessageEvent(text=text, source=source), adapter)
    await deliver_wake(adapter, text=WAKE, source=source)
    runner._enqueue_fifo(key, MessageEvent(text="third human follow-up", source=source), adapter)
    runner._draining = True
    # A turn that ended without a result leaves the queue to the adapter.
    assert await runner._run_agent_drain_pending(None, adapter, source, key) == (None, None)
    event, text = await runner._run_agent_drain_pending(
        {"final_response": "done"}, adapter, source, key
    )
    assert text == WAKE and event.internal
    assert adapter._pending_messages[key].text == "first human follow-up"
    assert [e.text for e in runner._overflow_queue(key)] == ["second human follow-up", "third human follow-up"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [None, {"compression_exhausted": True}, {"failure_reason": "content_policy_blocked"}])
async def test_receipted_wakes_run_after_settlement_even_behind_human_input(prior):
    runner, adapter, source, turns = wake_route()
    opener = MessageEvent(text="first", source=source)
    human = MessageEvent(text="human", source=source)
    key = adapter._event_session_key(opener)
    settled = False

    async def handler(event):
        nonlocal settled
        if event is opener:
            runner._enqueue_fifo(key, human, adapter)
            for text in ("wake A", "wake B"):
                await deliver_wake(adapter, text=text, source=source)
            runner._draining = True
            assert await runner._run_agent_drain_pending(prior, adapter, source, key) == (None, None)
            settled = True
        else:
            assert settled and event.internal
            turns.append(event.text)

    adapter.set_message_handler(handler)
    await adapter.handle_message(opener)
    await drain(adapter)
    assert turns == ["wake A", "wake B"]
    assert adapter._pending_messages[key] is human
    assert not runner._overflow_queue(key)
