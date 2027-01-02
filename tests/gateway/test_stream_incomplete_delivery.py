"""Explicit incomplete-stream finalization (PR #119042 rewrite after review).

The wall-clock text-silence watchdog was rejected: production turns finish through
the turn's finally, and text silence is not a dead stream (the agent has its own
provider-level deadlines). The real hole is the worker-exception path:
``worker.executor_task.result()`` raises past ``TurnRunner._finish_stream_consumer``,
so ``_run_agent_cleanup_turn_tasks`` cancels a stream that never received finish().
Cancellation only best-effort edits the preview on edit transports (no notice, no
fallback send when the edit fails) and leaves native/draft bubbles open.

Contract pinned here:
- finish(incomplete=True) seals accumulated partial content with STREAM_INCOMPLETE_NOTICE
  through the normal finalize path (final edit; fallback send when the edit fails).
- An authoritative finish(final_text) never carries the notice.
- finish() is idempotent: the first call wins, one finalize.
- No accumulated content: no empty message, no crash.
- The turn cleanup issues finish(incomplete=True) only for a consumer the worker left
  unfinished, and leaves a finished one alone.
- A still-running worker (timeout path) gets a grace window first: its own authoritative
  final wins, and only then is the partial sealed incomplete.
- Cumulative native (prefix-stable) transports close the bubble with partial+notice;
  every frame still extends the previous one.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.stream_consumer import (
    STREAM_INCOMPLETE_NOTICE,
    GatewayStreamConsumer,
    StreamConsumerConfig,
)
from gateway.turn_context import TurnContext
from tests.waiting import async_wait_until

PARTIAL = "Partial answer"
SEALED = PARTIAL + "\n\n" + STREAM_INCOMPLETE_NOTICE


def _edit_adapter(*, edit_ok=True):
    """Recording edit-transport adapter; ``preview_sent`` fires on the first send."""
    adapter = MagicMock()
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.REQUIRES_EDIT_FINALIZE = False
    sends, edits = [], []
    preview_sent = asyncio.Event()

    async def fake_send(**kw):
        sends.append(kw.get("content", ""))
        preview_sent.set()
        return SimpleNamespace(success=True, message_id=f"m{len(sends)}")

    async def fake_edit(**kw):
        edits.append((kw.get("content", ""), kw.get("finalize", False)))
        if not edit_ok:
            return SimpleNamespace(success=False, error="Bad Request: message can't be edited")
        return SimpleNamespace(success=True, message_id=kw.get("message_id", "m1"))

    adapter.send = AsyncMock(side_effect=fake_send)
    adapter.edit_message = AsyncMock(side_effect=fake_edit)
    return adapter, sends, edits, preview_sent


def _consumer(adapter):
    return GatewayStreamConsumer(
        adapter, "chat-1",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1, cursor=" ▉"))


async def _streaming(consumer):
    """Start the consumer and wait until the partial preview is on screen (event, not clock)."""
    task = asyncio.create_task(consumer.run())
    consumer.on_delta(PARTIAL)
    return task


@pytest.mark.asyncio
async def test_incomplete_finish_seals_partial_with_notice_via_final_edit():
    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    task = await _streaming(consumer)
    await asyncio.wait_for(preview_sent.wait(), 5)
    consumer.finish(incomplete=True)
    await asyncio.wait_for(task, 5)

    assert consumer.finished is True
    assert edits, "no finalize edit happened"
    content, finalize = edits[-1]
    assert finalize is True
    assert content == SEALED
    # The notice rides the existing message, not a separate send.
    assert sends == [PARTIAL + " ▉"]
    # The recorded payload includes the notice: the bare partial must not read as
    # authoritatively delivered, so a corrective gateway send stays unsuppressed.
    assert consumer.delivered_final_matches(PARTIAL) is False


@pytest.mark.asyncio
async def test_authoritative_final_never_carries_the_notice():
    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    task = await _streaming(consumer)
    await asyncio.wait_for(preview_sent.wait(), 5)
    final = "The complete authoritative answer"
    consumer.finish(final)
    await asyncio.wait_for(task, 5)

    content, finalize = edits[-1]
    assert finalize is True
    assert content == final
    assert all(STREAM_INCOMPLETE_NOTICE not in t for t in sends + [c for c, _ in edits])
    assert consumer.delivered_final_matches(final) is True


@pytest.mark.asyncio
async def test_failed_finalize_edit_still_delivers_the_notice_via_fallback_send():
    adapter, sends, _edits, preview_sent = _edit_adapter(edit_ok=False)
    consumer = _consumer(adapter)
    task = await _streaming(consumer)
    await asyncio.wait_for(preview_sent.wait(), 5)
    consumer.finish(incomplete=True)
    await asyncio.wait_for(task, 5)

    # The edit failed, so the unseen tail (the notice) goes out as a fallback send.
    assert any(STREAM_INCOMPLETE_NOTICE in t for t in sends[1:]), sends
    assert consumer.final_content_delivered is True


@pytest.mark.asyncio
async def test_finish_is_idempotent_first_call_wins():
    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    task = await _streaming(consumer)
    await asyncio.wait_for(preview_sent.wait(), 5)
    consumer.finish(incomplete=True)
    consumer.finish(incomplete=True)  # a cleanup retry
    consumer.finish("A late authoritative final")  # must not reopen the sealed stream
    await asyncio.wait_for(task, 5)

    final_edits = [(c, f) for c, f in edits if f]
    assert len(final_edits) == 1
    assert final_edits[0][0] == SEALED
    assert all("A late authoritative final" not in t for t in sends + [c for c, _ in edits])


@pytest.mark.asyncio
async def test_incomplete_finish_without_content_sends_nothing():
    adapter, sends, edits, _preview = _edit_adapter()
    consumer = _consumer(adapter)
    consumer.finish(incomplete=True)
    await asyncio.wait_for(consumer.run(), 5)

    assert sends == [] and edits == []
    assert consumer.final_response_sent is False
    assert consumer.finished is True


# ── turn-cleanup lifecycle (the worker-exception hole) ─────────────────────


def _cleanup_runner():
    # The mixin owns _run_agent_cleanup_turn_tasks; a bare instance exercises it without
    # the gateway.run facade (pattern: test_hygiene_no_commit_reason.py).
    from gateway.run_turn import GatewayTurnMixin

    runner = GatewayTurnMixin.__new__(GatewayTurnMixin)
    runner._draining = False
    return runner


async def _settled():
    return None


async def _cleanup(runner, ctx, stream_task, *, turn_worker_alive=False):
    tracking = asyncio.create_task(_settled())
    await tracking
    await runner._run_agent_cleanup_turn_tasks(
        ctx, progress_task=None, log_task=None, interrupt_monitor=None,
        _notify_task=None, tracking_task=tracking, stream_task=stream_task,
        turn_worker_alive=turn_worker_alive)


@pytest.mark.asyncio
async def test_cleanup_finishes_an_unfinished_consumer_incomplete():
    from gateway.run_turn_runner import run_turn_stream_consumer

    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    ctx = TurnContext(stream_consumer_holder=[consumer])
    stream_task = asyncio.create_task(run_turn_stream_consumer(ctx.stream_consumer_holder, "s1"))
    consumer.on_delta(PARTIAL)
    await asyncio.wait_for(preview_sent.wait(), 5)
    assert consumer.finished is False

    await _cleanup(_cleanup_runner(), ctx, stream_task)

    assert stream_task.done()
    assert consumer.finished is True
    content, finalize = edits[-1]
    assert finalize is True
    assert content == SEALED
    assert len(sends) == 1  # the notice rode the finalize edit, not a new message


@pytest.mark.asyncio
async def test_cleanup_leaves_a_finished_consumer_alone():
    from gateway.run_turn_runner import run_turn_stream_consumer

    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    ctx = TurnContext(stream_consumer_holder=[consumer])
    stream_task = asyncio.create_task(run_turn_stream_consumer(ctx.stream_consumer_holder, "s1"))
    consumer.on_delta(PARTIAL)
    await asyncio.wait_for(preview_sent.wait(), 5)
    final = "The complete answer"
    consumer.finish(final)  # the runner's _finish_stream_consumer already ran
    await asyncio.wait_for(stream_task, 5)

    await _cleanup(_cleanup_runner(), ctx, stream_task)

    assert edits[-1] == (final, True)
    assert all(STREAM_INCOMPLETE_NOTICE not in t for t in sends + [c for c, _ in edits])


@pytest.mark.asyncio
async def test_cleanup_waits_for_a_still_running_workers_authoritative_final():
    from gateway.run_turn_runner import run_turn_stream_consumer

    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    ctx = TurnContext(stream_consumer_holder=[consumer])
    stream_task = asyncio.create_task(run_turn_stream_consumer(ctx.stream_consumer_holder, "s1"))
    consumer.on_delta(PARTIAL)
    await asyncio.wait_for(preview_sent.wait(), 5)

    # The worker outlived the turn (inactivity timeout): its own finish(final) lands on
    # the next loop turn, inside cleanup's grace window, and must win over the seal.
    final = "The complete authoritative answer"
    asyncio.get_running_loop().call_soon(consumer.finish, final)
    await _cleanup(_cleanup_runner(), ctx, stream_task, turn_worker_alive=True)

    assert edits[-1] == (final, True)
    assert all(STREAM_INCOMPLETE_NOTICE not in t for t in sends + [c for c, _ in edits])
    assert consumer.delivered_final_matches(final) is True


@pytest.mark.asyncio
async def test_cleanup_seals_incomplete_after_the_grace_when_the_worker_stays_silent(monkeypatch):
    from gateway.run_turn_runner import run_turn_stream_consumer

    monkeypatch.setattr("gateway.stream_cleanup.STREAM_CLEANUP_GRACE_S", 0.05)
    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    ctx = TurnContext(stream_consumer_holder=[consumer])
    stream_task = asyncio.create_task(run_turn_stream_consumer(ctx.stream_consumer_holder, "s1"))
    consumer.on_delta(PARTIAL)
    await asyncio.wait_for(preview_sent.wait(), 5)

    await _cleanup(_cleanup_runner(), ctx, stream_task, turn_worker_alive=True)

    assert consumer.finished is True
    assert edits[-1] == (SEALED, True)
    assert len(sends) == 1


# ── cumulative native transport: the notice closes the bubble in place ─────


class _NativePrefixStable(BasePlatformAdapter):
    SUPPORTS_NATIVE_STREAMING = NATIVE_STREAM_PREFIX_STABLE = True
    SUPPORTS_MESSAGE_EDITING = False

    def __init__(self):
        self.frames = []  # (text, finalize)
        self.sends = []

    connect = disconnect = get_chat_info = None

    def supports_native_streaming(self, chat_type=None, metadata=None):
        return True

    async def send_stream_frame(self, text, *, finalize=False, **_):
        if text:
            assert not self.frames or text.startswith(self.frames[-1][0]), (self.frames[-1], text)
            self.frames.append((text, finalize))
        return True

    async def send(self, chat_id, content, **_):
        self.sends.append(content)
        return SendResult(success=True, message_id="1")


@pytest.mark.asyncio
async def test_native_prefix_stable_bubble_closes_with_the_notice():
    adapter = _NativePrefixStable()
    consumer = GatewayStreamConsumer(
        adapter, "u1",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1, cursor=" ▉", chat_type="dm"))
    task = asyncio.create_task(consumer.run())
    consumer.on_delta(PARTIAL)
    await async_wait_until(lambda: bool(adapter.frames), timeout=5, what="first native frame")
    consumer.finish(incomplete=True)
    await asyncio.wait_for(task, 5)

    # One cumulative stream: the finalize frame carries partial+notice and closes the
    # bubble; nothing is sent beside it, and every frame extended the previous one.
    assert [t for t, f in adapter.frames if f] == [SEALED]
    assert adapter.sends == []
    assert consumer.final_content_delivered is True