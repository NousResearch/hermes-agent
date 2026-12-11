"""Cancellation preserves full-progress order and optional completion fallbacks."""

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway import run_turn_progress_lifecycle as lifecycle
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from tests.gateway import test_run_progress_topics as progress
from tests.gateway.test_consolidated_lifecycle_progress import Capture, rail


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True])
async def test_cancelled_blocked_overflow_cannot_ack_terminal_ahead_of_older_entry(recover):
    entered, release = asyncio.Event(), asyncio.Event()

    class BlockedOverflow(Capture):
        MAX_MESSAGE_LENGTH = 48

        async def edit_message(self, chat_id, message_id, content, *, finalize=False, metadata=None):
            self.edits.append(content)
            if len(self.edits) == 2:
                entered.set()
                await release.wait()
            if "done" in content or (recover and len(self.edits) > 2):
                self.visible[message_id] = content
                return SendResult(success=True, message_id=message_id)
            return SendResult(success=True, message_id=message_id, raw_response={"skipped": True})

    _, turn, ctx, adapter = rail(BlockedOverflow())
    entries = ["A" * 18, "B" * 18, "C" * 25]
    for entry in entries:
        ctx.progress_queue.put(("__full__", entry))
    sender = asyncio.create_task(turn.send_progress_messages())
    ack = asyncio.get_running_loop().create_future()
    try:
        await asyncio.wait_for(entered.wait(), 2)
        ctx.progress_queue.put(("__terminal__", "done", ack))
        sender.cancel()
        await asyncio.sleep(0)
        sender.cancel()
        release.set()
        await asyncio.wait_for(sender, 2)
        assert ack.done()
        visible = "\n".join(adapter.visible.values())
        for entry in entries:
            assert visible.count(entry) == 1
        assert [visible.index(entry) for entry in entries] == sorted(visible.index(entry) for entry in entries)
        if ack.result() is True:
            assert visible.index("done") > visible.index(entries[-1])
        else:
            assert ack.result() is False
            assert "done" not in visible
            assert not ctx._terminal_progress_msg_ids
        assert ack.result() is recover
        assert ctx.progress_queue.empty()
    finally:
        release.set()
        sender.cancel()
        with suppress(asyncio.CancelledError):
            await sender


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_failed_retained_completion_preserves_ordinary_final_reply(terminal):
    owner, turn, ctx, _ = rail()

    async def failed_sender():
        raise RuntimeError("progress sender failed")

    async def reset(*_args, **_kwargs):
        return "ordinary final reply", None

    owner._hmwa_apply_compression_exhaustion_reset = reset
    turn.lifecycle.task = asyncio.create_task(failed_sender())
    result = {"compression_exhausted": terminal, "_complete_lifecycle_progress": turn.lifecycle.complete}
    response, session_entry = await owner._hmwa_compression_exhaustion_reset(
        result, "original", None, "agent:slot", ctx.source,
    )
    assert response == "ordinary final reply"
    assert session_entry is None
    assert "_complete_lifecycle_progress" not in result
    assert turn.lifecycle.close_task.done()
    assert isinstance(turn.lifecycle.close_task.exception(), RuntimeError)
    assert turn.lifecycle.task.done()


@pytest.mark.asyncio
async def test_outer_handler_typing_cancellation_survives_failed_progress_close(monkeypatch):
    typing_entered, sender_entered = asyncio.Event(), asyncio.Event()
    cancellations = []

    class BlockedTyping(Capture):
        async def stop_typing(self, chat_id):
            typing_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                cancellations.append(exc)
                raise

    owner, turn, ctx, _ = rail(BlockedTyping())
    event = MessageEvent(text="request", source=ctx.source, message_id="inbound")
    tokens = []
    prepared = owner._PreparedTurn([], "", event.text, event.text, None, None)
    setup = (ctx.source, SimpleNamespace(session_id="typing-cancel"), "agent:slot",
             prepared, tokens, object(), ("", ctx.source))
    monkeypatch.setattr("gateway.run_turn_setup_guard.run_preagent_setup", AsyncMock(return_value=(setup, None)))
    owner._run_agent = AsyncMock(return_value={"_complete_lifecycle_progress": turn.lifecycle.complete})
    owner._clear_session_env = Mock()
    owner._hmwa_agent_error_reply = AsyncMock()

    async def failed_drain():
        sender_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("progress drain failed") from None

    sender = asyncio.create_task(failed_drain())
    turn.lifecycle.task = sender
    turn.lifecycle.started.set()
    task = asyncio.create_task(owner._handle_message_with_agent(event, ctx.source, "agent:slot", 1))
    try:
        await asyncio.wait_for(sender_entered.wait(), 2)
        await asyncio.wait_for(typing_entered.wait(), 2)
        task.cancel("typing cancelled")
        with pytest.raises(asyncio.CancelledError, match="typing cancelled") as raised:
            await asyncio.wait_for(task, 2)
        assert len(cancellations) == 1
        assert raised.value is cancellations[0]
        assert sender.done()
        assert turn.lifecycle.close_task is not None
        assert turn.lifecycle.close_task.done()
        assert str(turn.lifecycle.close_task.exception()) == "progress drain failed"
        owner._clear_session_env.assert_called_once_with(tokens)
        owner._hmwa_agent_error_reply.assert_not_awaited()
    finally:
        task.cancel()
        sender.cancel()
        await asyncio.gather(task, sender, return_exceptions=True)


@pytest.mark.asyncio
async def test_persistence_cancellation_survives_failed_completion_settlement():
    owner, turn, ctx, _ = rail()
    entered = asyncio.Event()

    async def failed_sender():
        raise RuntimeError("progress sender failed")

    async def reset(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()

    owner._hmwa_apply_compression_exhaustion_reset = reset
    turn.lifecycle.task = asyncio.create_task(failed_sender())
    task = asyncio.create_task(owner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True, "_complete_lifecycle_progress": turn.lifecycle.complete},
        "original", None, "agent:slot", ctx.source,
    ))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert turn.lifecycle.close_task is not None
        assert turn.lifecycle.close_task.done()
        assert isinstance(turn.lifecycle.close_task.exception(), RuntimeError)
        assert turn.lifecycle.task.done()
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError, RuntimeError):
            await task


@pytest.mark.asyncio
async def test_cleanup_cancellation_survives_failed_retained_completion():
    owner, turn, ctx, _ = rail()
    entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    owner._draining = False
    ctx._complete_lifecycle_progress = turn.lifecycle.complete
    turn.lifecycle.started.set()

    async def failed_drain():
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            closing.set()
            await release.wait()
            raise RuntimeError("progress drain failed") from None

    sender = asyncio.create_task(failed_drain())
    turn.lifecycle.task = sender
    tracking = asyncio.create_task(asyncio.Event().wait())
    await asyncio.wait_for(entered.wait(), 2)
    task = asyncio.create_task(owner._run_agent_cleanup_turn_tasks(
        ctx, progress_task=sender, log_task=None, interrupt_monitor=None,
        _notify_task=None, tracking_task=tracking, stream_task=None,
    ))
    try:
        await asyncio.wait_for(closing.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert sender.done() and tracking.done()
        assert isinstance(turn.lifecycle.close_task.exception(), RuntimeError)
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, sender, tracking, return_exceptions=True)


@pytest.mark.asyncio
async def test_handoff_cancellation_survives_failed_completion_settlement():
    owner, turn, _, _ = rail()
    entered = asyncio.Event()

    async def failed_sender():
        raise RuntimeError("progress sender failed")

    async def mark_streamed_delivery(_response, _ctx):
        entered.set()
        await asyncio.Event().wait()

    owner._run_agent_mark_streamed_delivery = mark_streamed_delivery
    turn.lifecycle.started.set()
    turn.lifecycle.task = asyncio.create_task(failed_sender())
    await asyncio.sleep(0)

    task = asyncio.create_task(lifecycle.handoff({}, turn))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert turn.lifecycle.close_task is not None
        assert turn.lifecycle.close_task.done()
        assert isinstance(turn.lifecycle.close_task.exception(), RuntimeError)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_optional_completion_failure_preserves_successful_native_turn(monkeypatch, tmp_path, cancelled):
    native_make = progress._make_runner
    captured = {}

    def make(adapter):
        owner = native_make(adapter)
        native_build = owner._run_agent_build_turn_context

        def build(*args, **kwargs):
            ctx, turn, cleanup_adapter = native_build(*args, **kwargs)
            native_complete = ctx._complete_lifecycle_progress
            captured["turn"] = turn

            async def fail_completion():
                await native_complete()
                if cancelled:
                    raise asyncio.CancelledError
                raise RuntimeError("optional completion failed")

            ctx._complete_lifecycle_progress = fail_completion
            return ctx, turn, cleanup_adapter

        owner._run_agent_build_turn_context = build
        return owner

    class Agent(progress.FakeAgent):
        def run_conversation(self, *args, **kwargs):
            return {"final_response": "successful result", "messages": [], "api_calls": 1}

    monkeypatch.setattr(progress, "_make_runner", make)
    run = progress._run_with_agent(
        monkeypatch, tmp_path, Agent, session_id="optional-completion", adapter_cls=Capture,
        config_data={"display": {"tool_progress": "full", "long_running_notifications": False}},
    )
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await run
    else:
        _, result = await run
        assert result["final_response"] == "successful result"
    assert captured["turn"].lifecycle.task.done()
    assert captured["turn"].lifecycle.close_task.done()
