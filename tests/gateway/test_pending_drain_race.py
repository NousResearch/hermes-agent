"""Regression tests: pending-drain + finally-cleanup races must not spawn
duplicate agents OR silently drop messages that arrived during cleanup.

Two related races in gateway/platforms/base.py:_process_message_background:

1. Pending-drain path (previous line 1931):
   ``del self._active_sessions[session_key]`` opened a window where a
   concurrent inbound message could pass the Level-1 guard, spawn its
   own _process_message_background, and run simultaneously with the
   recursive drain.  Two agents on one session_key = duplicate responses.

2. Finally-cleanup path (previous line 1990-1991):
   Between the awaits in finally (typing_task, stop_typing) and the
   ``del self._active_sessions[session_key]``, a new message could
   land in _pending_messages.  The del ran anyway, and the message was
   silently dropped — user never got a reply.

Fix: keep the _active_sessions entry live across the turn chain and
clear the Event instead of deleting; in finally, drain any
late-arrival pending message by spawning a task instead of
dropping it.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
)
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key


class _StubAdapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def send(self, chat_id, text, **kwargs):
        return None

    async def get_chat_info(self, chat_id):
        return {}


def _make_adapter():
    adapter = _StubAdapter(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
    adapter._send_with_retry = AsyncMock(return_value=None)
    return adapter


def _make_event(text="hi", chat_id="42"):
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm"
        ),
    )


def _sk(chat_id="42"):
    return build_session_key(
        SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm")
    )


@pytest.mark.asyncio
async def test_pending_drain_keeps_active_session_guard_live():
    """Fix for R5: during pending-drain cleanup, _active_sessions must stay
    populated so concurrent inbound messages can't spawn a duplicate
    _process_message_background.  We only CLEAR the Event, never delete."""
    adapter = _make_adapter()
    sk = _sk()

    # Register a slow handler so the agent is "mid-processing" when the
    # pending message arrives.
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_processed = asyncio.Event()
    handoff_entered = asyncio.Event()
    release_handoff = asyncio.Event()

    async def handler(event):
        first_started.set()
        await release_first.wait()
        if event.text == "M2":
            second_processed.set()
        return "done"

    adapter._message_handler = handler

    original_stop_refresh = adapter._stop_typing_refresh

    async def stop_typing_during_handoff(*args, **kwargs):
        handoff_entered.set()
        await release_handoff.wait()
        return await original_stop_refresh(*args, **kwargs)

    adapter._stop_typing_refresh = stop_typing_during_handoff

    # Spawn M1 through handle_message.
    await adapter.handle_message(_make_event(text="M1"))

    # Wait until M1 is actively running inside the handler.
    await asyncio.wait_for(first_started.wait(), timeout=5.0)

    # Assert: session is active.
    assert sk in adapter._active_sessions
    active_event = adapter._active_sessions[sk]

    # Simulate pending message (M2) queued while M1 runs.
    adapter._pending_messages[sk] = _make_event(text="M2")

    # Release M1 — pending-drain block now runs.  During its cleanup
    # awaits, _active_sessions[sk] must remain populated (same object
    # reference) so any M3 arriving in that window hits the busy-handler.
    release_first.set()

    try:
        # Pause inside the handoff's typing cleanup. Production has already
        # cleared the guard and has not yet transferred task ownership.
        await asyncio.wait_for(handoff_entered.wait(), timeout=5.0)

        # Across the drain transition, the Event object must be the SAME
        # reference (not replaced, not deleted).
        assert sk in adapter._active_sessions, (
            "_active_sessions[session_key] was deleted during pending-drain — "
            "opens a window for duplicate-agent spawn"
        )
        assert adapter._active_sessions[sk] is active_event, (
            "_active_sessions[session_key] was replaced during pending-drain — "
            "the old Event may have waiters that now won't be signaled"
        )

        # Finish drain without relying on scheduler speed.
        release_handoff.set()
        await asyncio.wait_for(second_processed.wait(), timeout=5.0)
    finally:
        release_handoff.set()
        await adapter.cancel_background_tasks()


@pytest.mark.asyncio
async def test_finally_cleanup_drains_late_arrival_pending():
    """Fix for R6: if a message lands in _pending_messages during the
    finally-block cleanup awaits, the finally must spawn a drain task
    instead of deleting _active_sessions and dropping the message."""
    adapter = _make_adapter()
    sk = _sk()

    processed = []
    late_processed = asyncio.Event()

    async def handler(event):
        processed.append(event.text)
        if event.text == "LATE":
            late_processed.set()
        return "ok"

    adapter._message_handler = handler

    # Instrument stop_typing to inject a late-arrival pending message
    # during the finally-block await window.  This exactly simulates the
    # R6 race: the message arrives after the response has been sent but
    # before _active_sessions is deleted.
    original_stop = adapter.stop_typing if hasattr(adapter, "stop_typing") else None

    injected = {"done": False}

    async def stop_typing_injects_pending(*args, **kwargs):
        # Yield so the injection happens mid-await.
        await asyncio.sleep(0)
        if not injected["done"]:
            adapter._pending_messages[sk] = _make_event(text="LATE")
            injected["done"] = True
        if original_stop:
            return await original_stop(*args, **kwargs)
        return None

    adapter.stop_typing = stop_typing_injects_pending

    # Send M1.
    await adapter.handle_message(_make_event(text="M1"))

    # Drain: wait for the late-drain task itself to process LATE.
    await asyncio.wait_for(late_processed.wait(), timeout=5.0)

    await adapter.cancel_background_tasks()

    assert "M1" in processed, "M1 was not processed"
    assert "LATE" in processed, (
        "Late-arrival pending message was silently dropped — finally "
        "cleanup should have spawned a drain task"
    )


@pytest.mark.asyncio
async def test_shutdown_owns_a_pending_followup_when_the_turn_finishes(monkeypatch):
    from tests.gateway.restart_test_helpers import make_restart_runner

    runner, adapter = make_restart_runner()
    adapter.gateway_runner = runner
    key = adapter._event_session_key(_make_event())
    queued = _make_event("after restart")
    deliveries = []

    async def handle(event):
        deliveries.append(event.text)
        adapter._pending_messages[key] = queued
        runner._draining = True

    adapter.set_message_handler(handle)
    await adapter.handle_message(_make_event("first turn"))
    await asyncio.gather(*tuple(adapter._background_tasks))
    assert deliveries == ["first turn"]
    assert adapter._pending_messages.get(key) is queued
    writes = []
    monkeypatch.setattr("gateway.shutdown_flush.flush_pending_to_file",
                        lambda pending, reason: writes.append((dict(pending), reason)))
    await adapter.cancel_background_tasks()
    assert writes == [({key: queued}, "adapter_shutdown")]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["typing", "before_successor_starts"])
async def test_shutdown_keeps_the_queued_event_during_transfer(phase, monkeypatch):
    from gateway.platforms.base_post_delivery import finish_session_task
    from tests.gateway.restart_test_helpers import make_restart_runner

    runner, adapter = make_restart_runner()
    adapter.gateway_runner = runner
    first, waiting = _make_event("first"), _make_event("queued exactly once")
    key = adapter._event_session_key(first)
    entered = asyncio.Event()
    if phase == "typing":
        async def handler(event):
            assert event is first
            runner._enqueue_fifo(key, waiting, adapter)

        async def pause(*args, **kwargs):
            if key in adapter._pending_messages and not entered.is_set():
                entered.set()
                await asyncio.Event().wait()

        adapter.set_message_handler(handler)
        adapter._stop_typing_refresh = pause
        await adapter.handle_message(first)
        await asyncio.wait_for(entered.wait(), timeout=5)
    else:
        guard = adapter._active_sessions[key] = asyncio.Event()
        runner._enqueue_fifo(key, waiting, adapter)
        finish_session_task(adapter, key, guard)
    runner._draining = True
    written = []
    monkeypatch.setattr("gateway.shutdown_flush.flush_pending_to_file",
                        lambda pending, reason: written.append(dict(pending)))
    await adapter.cancel_background_tasks()
    assert written == [{key: waiting}]
