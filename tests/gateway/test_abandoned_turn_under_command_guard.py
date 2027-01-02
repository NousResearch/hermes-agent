"""A turn GC-closed while a session command (``/stop``) holds the guard still runs its own
event cleanup (crash marker, its generation's callback) without touching the command's state."""

import asyncio

import pytest

from gateway.platforms.base import MessageEvent, MessageType
from tests.gateway.test_queued_followup_processing_hooks import SESSION_KEY, HookRecordingAdapter, _source
from tests.gateway.test_turn_close_inside_run_agent import _drive_until


@pytest.mark.parametrize("bind_during_command", [False, True])
def test_abandoned_turn_cleans_its_event_under_a_command_guard(bind_during_command, tmp_path):
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
    original_home = get_hermes_home()
    adapter, seen, entered = HookRecordingAdapter(), [], []
    fired, released = asyncio.Event(), asyncio.Event()
    event = MessageEvent(text="one", message_type=MessageType.TEXT, source=_source(), message_id="one")
    pending = MessageEvent(text="two", message_type=MessageType.TEXT, source=_source(), message_id="two")
    loop = asyncio.new_event_loop()

    async def handler(evt):
        if not bind_during_command:
            adapter._active_sessions[SESSION_KEY]._hermes_run_generation = 7  # ty: ignore[missing-attribute]  # dynamic generation on the session guard
        def callback():
            seen.append(get_hermes_home())
            fired.set()
        adapter.register_post_delivery_callback(SESSION_KEY, callback, generation=7)
        evt._gateway_marker_released = released
        entered.append(evt)
        await loop.create_future()  # never resolves: the turn is suspended when GC closes it

    adapter._message_handler = handler
    turn = adapter._process_message_in_task(event, SESSION_KEY)
    try:
        loop.run_until_complete(asyncio.wait_for(_drive_until(turn, lambda: entered), 10))
        command_guard = asyncio.Event()
        adapter._active_sessions[SESSION_KEY] = command_guard  # /stop installed its own guard
        if bind_during_command:
            entered[0]._hermes_run_generation = 7
            command_guard._hermes_run_generation = 7  # ty: ignore[missing-attribute]  # generation bound after /stop
        adapter._pending_messages[SESSION_KEY] = pending
        token = set_hermes_home_override(tmp_path / "other")
        try:
            turn.close()
        finally:
            reset_hermes_home_override(token)
        loop.run_until_complete(asyncio.wait_for(fired.wait(), timeout=5))
        assert released.is_set()
        assert seen == [original_home]
        assert adapter._active_sessions[SESSION_KEY] is command_guard
        assert adapter._pending_messages.get(SESSION_KEY) is pending
        assert SESSION_KEY not in adapter._session_tasks
    finally:
        for task in asyncio.all_tasks(loop):
            task.cancel()
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()
