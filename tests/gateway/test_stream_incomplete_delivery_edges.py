"""Edge paths of the explicit incomplete finish (PR #119042 rewrite, review gaps A–C).

A. Worker-exception end-to-end: the REAL ``_run_agent_inner`` try/finally — the executor
   task raises past ``TurnRunner._finish_stream_consumer``, ``_run_agent_await_turn_worker``
   bubbles it via ``executor_task.result()``, and the turn's finally seals the unfinished
   consumer with the notice (``turn_worker_alive=False``: a dead worker seals immediately).
B. Draft transport (``_use_draft_streaming``): the incomplete seal rides the real final
   send (drafts have no message_id, so finalize falls through to sendMessage); an
   authoritative final never carries the notice.
C. Notice × long-reply ceiling / overflow split — pinned ACTUAL behavior:
   - Handoff began MID-STREAM: ``_begin_handoff`` already cleared ``_accumulated``, so
     ``_append_incomplete_notice`` is a no-op and the file carries the bare partial with
     NO notice (known shortfall, reported upstream — deliberately not "fixed" here).
   - Handoff begins AT the final (split-first send): the notice is appended first and
     rides into the file.
   - Plain overflow split (no message cap): the notice rides the tail chunk and the ledger.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from gateway.stream_consumer import (
    STREAM_INCOMPLETE_NOTICE,
    GatewayStreamConsumer,
    StreamConsumerConfig,
)
from gateway.turn_context import TurnContext
from plugins.platforms.telegram import adapter as telegram_adapter
from tests.gateway.test_reply_file_handoff import _body, _telegram
from tests.gateway.test_stream_consumer_draft import _make_draft_capable_adapter
from tests.gateway.test_stream_incomplete_delivery import PARTIAL, SEALED, _consumer, _edit_adapter
from tests.waiting import async_wait_until


@pytest.fixture(autouse=True)
def _parse_mode(monkeypatch):
    monkeypatch.setattr(telegram_adapter, "ParseMode", SimpleNamespace(MARKDOWN_V2="MarkdownV2"))


# ── A. worker exception end-to-end through the real turn finally ─────────────


def _inner_runner(monkeypatch, ctx):
    """Bare GatewayRunner with the drain-fence stub set (test_drain_generation_fence.py),
    but the REAL await-worker and cleanup stay: the exception must travel the production
    try/finally path, including the ``turn_worker_alive`` computation."""
    runner = object.__new__(GatewayRunner)
    runner._draining = False
    runner._delivery_adapter_for = lambda src: None
    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=object))
    disp = SimpleNamespace(needs_progress_queue=False, log_mode_enabled=False, _native_slack_task_cards=False)
    runner._get_proxy_url = lambda: None
    runner._run_agent_display_settings = lambda source: disp
    runner._run_agent_build_turn_context = MagicMock(
        return_value=(ctx, SimpleNamespace(run_sync=lambda: None), None))
    runner._run_agent_bind_turn_wiring = MagicMock()
    runner._run_agent_start_streaming_tts = MagicMock()
    for name in ("track_agent", "monitor_for_interrupt", "notify_long_running"):
        setattr(runner, f"_run_agent_{name}", AsyncMock())
    runner._run_agent_backup_interrupt_check = AsyncMock()
    runner._persist_active_agents = lambda: None  # status publication is out of scope here
    return runner


@pytest.mark.asyncio
async def test_worker_exception_end_to_end_seals_the_stream_incomplete(monkeypatch):
    from gateway.run_turn import GatewayTurnMixin

    adapter, sends, edits, preview_sent = _edit_adapter()
    consumer = _consumer(adapter)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", chat_type="dm")
    sk = build_session_key(source)
    ctx = TurnContext(source=source, session_id="sess-1", stream_consumer_holder=[consumer])
    ctx.session_key = sk
    runner = _inner_runner(monkeypatch, ctx)
    ctx.run_generation = runner._begin_session_run_generation(sk)

    explode = asyncio.Event()

    async def _exploding_run_sync():
        await explode.wait()  # the test releases the worker only once the partial is on screen
        raise RuntimeError("worker exploded before _finish_stream_consumer")

    executor_task = asyncio.create_task(_exploding_run_sync())
    executor_task.add_done_callback(lambda t: t.cancelled() or t.exception())  # retrieve: no leaked warning
    runner._run_agent_start_turn_worker = MagicMock(
        return_value=SimpleNamespace(executor_task=executor_task, agent_timeout=None))

    seen = {}
    real_cleanup = GatewayTurnMixin._run_agent_cleanup_turn_tasks

    async def _spy_cleanup(self, turn_ctx, **kwargs):
        seen.update(kwargs)
        await real_cleanup(self, turn_ctx, **kwargs)

    monkeypatch.setattr(GatewayTurnMixin, "_run_agent_cleanup_turn_tasks", _spy_cleanup)

    consumer.on_delta(PARTIAL)
    task = asyncio.create_task(runner._run_agent_inner(
        "question", "context", [], source, "sess-1", sk, ctx.run_generation))
    try:
        await asyncio.wait_for(preview_sent.wait(), 5)
        assert consumer.finished is False
        explode.set()
        with pytest.raises(RuntimeError, match="worker exploded"):
            await asyncio.wait_for(task, 10)
    finally:
        explode.set()
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # The finally computed turn_worker_alive from the dead executor task, and the REAL
    # cleanup sealed the unfinished consumer: partial + notice through the finalize edit.
    assert seen["turn_worker_alive"] is False
    assert consumer.finished is True
    assert edits[-1] == (SEALED, True)
    assert sends == [PARTIAL + " ▉"]  # the notice rode the edit, not a new message


# ── B. draft transport: the seal rides the real final send ───────────────────


def _draft_consumer():
    adapter = _make_draft_capable_adapter()
    cfg = StreamConsumerConfig(
        transport="auto", chat_type="dm",
        edit_interval=0.01, buffer_threshold=1, cursor="",
    )
    return adapter, GatewayStreamConsumer(adapter, "12345", cfg)


def _sent_content(adapter) -> str:
    call = adapter.send.call_args
    return call.kwargs.get("content") if "content" in call.kwargs else call.args[1]


@pytest.mark.asyncio
async def test_draft_transport_incomplete_finish_seals_via_real_send():
    adapter, consumer = _draft_consumer()
    consumer.on_delta(PARTIAL)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: bool(adapter.draft_calls), timeout=5, what="first draft frame")
    assert consumer._use_draft_streaming is True
    consumer.finish(incomplete=True)
    await asyncio.wait_for(task, 5)

    # Draft frames animated the partial only; the seal rides the REAL final send
    # (drafts have no message_id, so the finalize falls through to sendMessage).
    assert adapter.draft_calls[-1]["content"] == PARTIAL
    assert all(STREAM_INCOMPLETE_NOTICE not in c["content"] for c in adapter.draft_calls)
    adapter.send.assert_awaited_once()
    assert _sent_content(adapter) == SEALED
    assert consumer.final_response_sent is True
    assert consumer.delivered_final_matches(PARTIAL) is False  # corrective send stays unsuppressed


@pytest.mark.asyncio
async def test_draft_transport_authoritative_final_carries_no_notice():
    adapter, consumer = _draft_consumer()
    consumer.on_delta(PARTIAL)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: bool(adapter.draft_calls), timeout=5, what="first draft frame")
    final = "The complete authoritative answer"
    consumer.finish(final)
    await asyncio.wait_for(task, 5)

    adapter.send.assert_awaited_once()
    assert _sent_content(adapter) == final
    assert all(STREAM_INCOMPLETE_NOTICE not in c["content"] for c in adapter.draft_calls)
    assert consumer.delivered_final_matches(final) is True


# ── C. notice × ceiling handoff / overflow split (pinned actual behavior) ────


@pytest.mark.asyncio
async def test_mid_stream_ceiling_handoff_file_carries_no_notice():
    """ACTUAL behavior (shortfall, reported): a handoff that began mid-stream cleared
    ``_accumulated``, so ``_append_incomplete_notice`` never fires — the file holds the
    bare partial, the ledger never sees the notice, and the delivery is recorded as
    complete (nothing downstream adds the notice either)."""
    adapter = _telegram()
    consumer = GatewayStreamConsumer(adapter, "4242", config=StreamConsumerConfig(
        cursor=" ▉", edit_interval=0.01, buffer_threshold=1))
    bot = adapter._bot
    text = _body(60_000)  # far past the 8-message cap: sealed heads trigger the handoff
    task = asyncio.create_task(consumer.run())
    consumer.on_delta(text[:2_000])
    await async_wait_until(lambda: bool(bot.calls), timeout=5, what="first preview")
    consumer.on_delta(text[2_000:])
    await async_wait_until(lambda: consumer._ceiling_hit, timeout=10, what="ceiling handoff")
    assert consumer._accumulated == ""  # the handoff cleared the live buffer

    consumer.finish(incomplete=True)
    await asyncio.wait_for(task, 30)

    assert len(bot.files) == 1
    file_text = bot.files[0].decode("utf-8")
    assert file_text == text  # the whole streamed partial, verbatim
    assert STREAM_INCOMPLETE_NOTICE not in file_text
    assert STREAM_INCOMPLETE_NOTICE not in consumer._stream_ledger
    assert bot.deleted  # confirmed file: the sealed heads were removed
    assert consumer.final_content_delivered is True
    assert consumer.delivered_final_matches(text) is True  # recorded as a complete delivery


@pytest.mark.asyncio
async def test_ceiling_handoff_at_final_carries_the_notice_into_the_file():
    """No preview was opened yet (huge buffer threshold): the handoff begins AT the
    final, after the notice was appended — so the notice rides into the file."""
    adapter = _telegram()
    consumer = GatewayStreamConsumer(adapter, "4242", config=StreamConsumerConfig(
        cursor=" ▉", edit_interval=0.01, buffer_threshold=10**9))
    text = _body(60_000)
    consumer.on_delta(text)
    consumer.finish(incomplete=True)
    await asyncio.wait_for(consumer.run(), 30)

    bot = adapter._bot
    assert bot.files == [(text + "\n\n" + STREAM_INCOMPLETE_NOTICE).encode("utf-8")]
    assert "send" not in [kind for kind, _ in bot.calls]  # the file is the only message
    assert consumer.final_content_delivered is True


@pytest.mark.asyncio
async def test_overflow_split_without_cap_keeps_the_notice_on_the_tail():
    """No MAX_SPLIT_MESSAGES cap: the reply splits into ordinary messages and the
    notice rides the tail chunk (and the un-truncated ledger) exactly once."""
    adapter, sends, _edits, _preview = _edit_adapter()
    adapter.MAX_MESSAGE_LENGTH = 1200  # safe budget ≈ 1098: the reply must split
    consumer = _consumer(adapter)
    text = "\n".join(f"line {i} " + "x" * 60 for i in range(40))
    consumer.on_delta(text)
    consumer.finish(incomplete=True)
    await asyncio.wait_for(consumer.run(), 5)

    assert len(sends) > 1, "expected an overflow split into several messages"
    assert consumer._stream_ledger == text + "\n\n" + STREAM_INCOMPLETE_NOTICE
    assert all(STREAM_INCOMPLETE_NOTICE not in s for s in sends[:-1])  # heads stay clean
    assert sends[-1].endswith(STREAM_INCOMPLETE_NOTICE)
    assert sum(s.count(STREAM_INCOMPLETE_NOTICE) for s in sends) == 1
    assert consumer.final_content_delivered is True
    assert consumer.delivered_final_matches(text) is False  # partial+notice ≠ the full answer