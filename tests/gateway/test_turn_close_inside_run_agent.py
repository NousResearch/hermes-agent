"""GC closing a turn suspended inside the real ``_run_agent`` is an abandonment, not a failed turn.

Its cleanup awaited background tasks, so the close became a RuntimeError (and a queued follow-up's
ContextVar reset a ValueError) that reached the failure hook and the warning-display lookup, which
can wait on plugin discovery from inside a registry lock.
"""

import asyncio
import threading

import pytest

from gateway.platforms.base import MessageEvent, MessageType
from tests.gateway.test_queued_followup_processing_hooks import (
    SESSION_KEY, HookRecordingAdapter, _install_fake_agent, _make_runner, _source)


async def _drive_until(coro, done) -> None:
    """Step *coro* like a Task would, without leaving a pending Task that owns it once closed."""
    while not done():
        future = coro.send(None)
        if future is not None:
            future._asyncio_future_blocking = False
            await asyncio.wait({future}, timeout=0.05)


@pytest.mark.parametrize("queued", [False, True])
def test_closing_turn_inside_run_agent_is_not_a_failure(monkeypatch, tmp_path, queued):
    entered, release, calls = threading.Event(), threading.Event(), []

    class _BlockingAgent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
            calls.append(message)
            if not (queued and len(calls) == 1):
                entered.set()
                release.wait(30)
            return {"final_response": message, "messages": [], "api_calls": 1}

    _install_fake_agent(monkeypatch, tmp_path, _BlockingAgent)
    adapter = HookRecordingAdapter()
    runner = _make_runner(adapter)
    notices = []

    async def _notice(event, exc):
        notices.append(repr(exc))

    adapter._notify_turn_error = _notice
    async def handle(event):
        return await runner._run_agent(
            message=event.text, context_prompt="", history=[], source=event.source,
            session_id="sid", session_key=SESSION_KEY)

    adapter._message_handler = runner._standalone_scoped(handle)
    if queued:
        runner._handle_message = handle
        adapter._message_handler = runner._make_default_profile_message_handler()
        adapter._pending_messages[SESSION_KEY] = MessageEvent(
            text="follow-up", message_type=MessageType.TEXT, source=_source(), message_id="queued")
    turn = adapter._process_message_in_task(
        MessageEvent(text="first", message_type=MessageType.TEXT, source=_source(), message_id="first"),
        SESSION_KEY)
    loop = asyncio.new_event_loop()
    loop.set_debug(True)
    try:
        loop.run_until_complete(asyncio.wait_for(_drive_until(turn, entered.is_set), 30))
        turn.close()  # what GC does to an abandoned turn: no running loop, no Task stepping it
        assert notices == []
        assert adapter.completed == []
        assert SESSION_KEY not in runner._running_agents
    finally:
        release.set()
        loop.run_until_complete(asyncio.sleep(0))  # run callbacks enqueued by the closing thread
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.wait(pending, timeout=5))
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
