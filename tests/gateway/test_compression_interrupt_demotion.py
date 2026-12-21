"""Regression tests for #56391.

When context compression is in flight (state.db compression lock held),
gateway ``busy_input_mode='interrupt'`` must demote to queue semantics so a
rapid message burst cannot start a follow-up turn against the pre-rotation
parent and fork orphaned compression siblings.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.platforms.base import (
    SessionSource,
    build_session_key,
)
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner

def _make_event(text: str = "hello", chat_id: str = "123") -> MessageEvent:
    source = SessionSource(
        platform=MagicMock(value="telegram"),
        chat_id=chat_id,
        chat_type="private",
        user_id="user1",
    )
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id="msg1",
    )

def _make_runner(*, session_id: str = "parent-session") -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._draining = False
    runner.adapters = {}
    runner.config = MagicMock()
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda _source: True
    runner._busy_input_mode = "interrupt"
    session_key = build_session_key(_make_event().source)
    entry = SimpleNamespace(session_key=session_key, session_id=session_id)
    coordination = MagicMock()
    coordination.get_compression_lock_holder.return_value = None
    session_store = SimpleNamespace(
        _lock=threading.Lock(),
        _entries={session_key: entry},
        switch_session=MagicMock(),
        persistence=SimpleNamespace(coordination=coordination),
    )
    session_store._ensure_loaded_locked = lambda: None
    runner.session_store = session_store
    return runner

def _make_adapter() -> MagicMock:
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = MagicMock(value="telegram")
    return adapter

def _make_parent_no_subagents() -> MagicMock:
    parent = MagicMock()
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent.get_activity_summary.return_value = {
        "api_call_count": 3,
        "max_iterations": 60,
        "current_tool": "terminal",
    }
    return parent

class TestBusyHandlerDemotesInterruptForCompression:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("timed_out", [False, True])
    async def test_does_not_interrupt_when_compression_in_flight(self, monkeypatch, timed_out) -> None:
        runner = _make_runner()
        adapter = _make_adapter()
        event = _make_event(text="follow up during compression")
        sk = build_session_key(event.source)
        parent = _make_parent_no_subagents()
        runner._running_agents[sk] = parent
        runner.adapters[event.source.platform] = adapter
        runner.session_store.persistence.coordination.get_compression_lock_holder.return_value = "compressing"

        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        runner._compose_busy_ack_message = MagicMock(return_value="queued")
        if timed_out:
            monkeypatch.setattr("gateway.run_compression_hold._DECISION_TIMEOUT_SECONDS", 0)

            async def stalled(_key):
                await asyncio.Event().wait()

            runner._session_has_compression_in_flight = stalled

        handled = await runner._handle_active_session_busy_message(event, sk)

        assert handled is True
        parent.interrupt.assert_not_called()
        assert adapter._pending_messages.get(sk) is event
        ack = runner._compose_busy_ack_message.call_args.kwargs
        assert ack["is_queue_mode"]
        assert ack["demoted_for_compression"] is (not timed_out)
