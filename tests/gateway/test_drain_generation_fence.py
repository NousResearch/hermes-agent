"""A finishing turn that /stop or /new invalidated must not adopt queued work (#126167).

The post-turn drain runs after real suspension points (streaming-TTS finalisation, voice
transcription). A /stop or /new during those awaits bumps the session's run generation; from
then on the queue belongs to the successor generation, so the stale turn must neither dequeue
the successor's queued messages nor run its own leftover follow-up.
"""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from gateway.turn_context import TurnContext


class _Adapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, text, **kwargs):
        pass

    async def get_chat_info(self, chat_id):
        return {}


class _Barrier:
    """A suspension point the test controls: entered -> release."""

    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.done = False
        self.suppress_whole_file = False

    def finish(self):
        pass

    def abort(self, reason):
        self.done = True

    async def wait_complete(self, *, timeout):
        self.entered.set()
        await self.release.wait()
        self.done = True


def _setup():
    runner = object.__new__(GatewayRunner)
    runner._draining = False
    adapter = _Adapter(PlatformConfig(enabled=True), Platform.TELEGRAM)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", chat_type="dm")
    key = build_session_key(source)
    runner._delivery_adapter_for = lambda src: adapter
    return runner, adapter, source, key


def _stub_turn(runner, monkeypatch, ctx, result):
    """Keep the real _run_agent_inner orchestration, TTS finalisation and drain."""
    from gateway import run_turn

    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=object))
    monkeypatch.setattr(run_turn, "register_bubble_cleanup", lambda response, turn_ctx: None)
    disp = SimpleNamespace(needs_progress_queue=False, log_mode_enabled=False, _native_slack_task_cards=False)
    runner._get_proxy_url = lambda: None
    runner._run_agent_display_settings = lambda source: disp
    runner._run_agent_build_turn_context = MagicMock(return_value=(ctx, SimpleNamespace(run_sync=lambda: None), None))
    runner._run_agent_bind_turn_wiring = MagicMock()
    runner._run_agent_start_streaming_tts = MagicMock()
    for name in ("stream_consumer_task", "track_agent", "monitor_for_interrupt", "notify_long_running"):
        setattr(runner, f"_run_agent_{name}", AsyncMock())
    runner._run_agent_start_turn_worker = MagicMock(return_value=SimpleNamespace(executor_task=None))
    runner._run_agent_await_turn_worker = AsyncMock(return_value=result)
    runner._run_agent_evict_on_fallback = MagicMock()
    runner._run_agent_queued_followup = AsyncMock(return_value={"final_response": "stale follow-up"})
    runner._run_agent_cleanup_turn_tasks = AsyncMock()
    runner._run_agent_mark_streamed_delivery = AsyncMock()


@pytest.mark.asyncio
@pytest.mark.parametrize("followup", ["successor_queue", "leftover_steer"])
async def test_finishing_turn_does_not_adopt_work_after_generation_invalidated(monkeypatch, followup):
    runner, adapter, source, key = _setup()
    generation = runner._begin_session_run_generation(key)
    result = {"final_response": "old final", "messages": []}
    if followup == "leftover_steer":
        result["pending_steer"] = "old correction"
    barrier = _Barrier()
    ctx = TurnContext(source=source, session_key=key, session_id="sess-1", run_generation=generation,
                      result_holder=[result], streaming_tts_consumer_holder=[barrier])
    _stub_turn(runner, monkeypatch, ctx, result)
    task = asyncio.create_task(runner._run_agent_inner(
        "old input", "context", [], source, "sess-1", session_key=key, run_generation=generation,
    ))
    try:
        await asyncio.wait_for(barrier.entered.wait(), timeout=5)
        # /stop or /new lands while the old turn finalises TTS: the generation moves on
        # (_interrupt_running_turn), and the successor turn's follow-ups queue normally.
        runner._begin_session_run_generation(key)
        successor = MessageEvent(text="successor", source=source, message_id="m-succ")
        later = MessageEvent(text="later", source=source, message_id="m-later")
        if followup == "successor_queue":
            runner._enqueue_fifo(key, successor, adapter)
            runner._enqueue_fifo(key, later, adapter)
        barrier.release.set()
        assert await asyncio.wait_for(task, timeout=5) is result
        runner._run_agent_queued_followup.assert_not_awaited()
        if followup == "successor_queue":
            assert adapter._pending_messages[key] is successor
            assert runner._overflow_queue(key) == [later]
        else:
            assert key not in adapter._pending_messages
            assert not runner._overflow_queue(key)
    finally:
        barrier.release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
async def test_drain_invalidated_during_voice_transcription_returns_nothing():
    runner, adapter, source, key = _setup()
    generation = runner._begin_session_run_generation(key)
    voice = MessageEvent(text="", source=source, message_id="m-voice")
    runner._enqueue_fifo(key, voice, adapter)
    barrier = _Barrier()

    async def _transcribe(event, adapter_, source_, text, *, log_context, metadata=None):
        await barrier.wait_complete(timeout=5)
        return ("stale transcript", [])

    runner._pending_event_audio_paths = lambda event: ["voice.ogg"]
    runner._transcribe_and_echo_pending_voice = _transcribe
    task = asyncio.create_task(runner._run_agent_drain_pending(
        {"final_response": "done", "messages": []}, adapter, source, key, run_generation=generation,
    ))
    try:
        await asyncio.wait_for(barrier.entered.wait(), timeout=5)
        runner._begin_session_run_generation(key)  # /new while the drain is suspended in STT
        barrier.release.set()
        assert await asyncio.wait_for(task, timeout=5) == (None, None)
    finally:
        barrier.release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
