import asyncio
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.base import SendResult
from gateway import compact_tool_progress as progress
from gateway.run_turn_bubble_cleanup import settle_turn_senders
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_markdown import to_markdown_v2


def context():
    return SimpleNamespace(
        source=SimpleNamespace(chat_id="42"), _run_still_current=lambda: True,
        _progress_reply_to="19", _progress_metadata={"thread_id": "7"},
        progress_queue=queue.Queue(), compact_progress_outcome="stopped",
    )


@pytest.mark.asyncio
async def test_live_progress_settles_in_place_and_ignores_prose_resets(monkeypatch):
    monkeypatch.setattr(progress, "_EDIT_INTERVAL", 0)
    ctx = context()
    sent = asyncio.Event()
    updated = asyncio.Event()

    async def send(*args, **kwargs):
        sent.set()
        return SendResult(success=True, message_id="21")

    async def edit(chat, message, text, **kwargs):
        if not kwargs.get("finalize"):
            updated.set()
        return SendResult(success=True, message_id=message)

    adapter = SimpleNamespace(format_compact_progress_summary=TelegramAdapter.format_compact_progress_summary, send=AsyncMock(side_effect=send), edit_message=AsyncMock(side_effect=edit))
    ctx.progress_queue.put(("tool.started", "terminal", "pytest -q"))
    task = asyncio.create_task(progress.send_compact_progress(ctx, adapter, lambda: False))
    await asyncio.wait_for(sent.wait(), 2)
    ctx.progress_queue.put(("__reset__",))
    ctx.progress_queue.put(("tool.completed", "terminal", ""))
    ctx.progress_queue.put(("tool.started", "read_file", "README.md"))
    await asyncio.wait_for(updated.wait(), 2)
    ctx.compact_progress_outcome = "complete"
    task.cancel()
    await task

    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.kwargs == {"reply_to": "19", "metadata": {"thread_id": "7"}}
    assert "pytest" not in adapter.send.await_args.args[1]
    assert "README" not in adapter.edit_message.await_args_list[0].args[2]
    assert all(call.args[1] == "21" for call in adapter.edit_message.await_args_list)
    assert adapter.edit_message.await_args.kwargs["finalize"] is True
    final_text = adapter.edit_message.await_args.args[2]
    rendered = to_markdown_v2(final_text)
    assert "**> " in rendered and rendered.endswith("||")
    assert "pytest" in final_text and "README" in final_text and "2 tool calls" in final_text


@pytest.mark.asyncio
async def test_progress_finishes_the_first_bubble_even_if_canceled_mid_send():
    ctx = context()
    ctx.progress_queue.put(("tool.started", "terminal", "echo hello"))
    send_started = asyncio.Event()
    send_ack = asyncio.Event()

    async def send(*args, **kwargs):
        send_started.set()
        await send_ack.wait()
        return SendResult(success=True, message_id="21")

    adapter = SimpleNamespace(format_compact_progress_summary=TelegramAdapter.format_compact_progress_summary, send=AsyncMock(side_effect=send), edit_message=AsyncMock())
    task = asyncio.create_task(progress.send_compact_progress(ctx, adapter, lambda: False))
    await asyncio.wait_for(send_started.wait(), 2)
    task.cancel()
    send_ack.set()
    await task

    adapter.send.assert_awaited_once()
    adapter.edit_message.assert_awaited_once()
    assert adapter.edit_message.await_args.args[1] == "21"
    assert "Stopped" in adapter.edit_message.await_args.args[2]


@pytest.mark.asyncio
async def test_quick_turn_without_tools_has_no_progress_message():
    ctx = context()
    adapter = SimpleNamespace(format_compact_progress_summary=TelegramAdapter.format_compact_progress_summary, send=AsyncMock(), edit_message=AsyncMock())
    task = asyncio.create_task(progress.send_compact_progress(ctx, adapter, lambda: False))
    await asyncio.sleep(0)
    task.cancel()
    await task
    adapter.send.assert_not_awaited()
    adapter.edit_message.assert_not_awaited()


def test_tool_activity_keeps_only_recent_steps_and_marks_failures():
    ctx = context()
    for number in range(15):
        ctx.progress_queue.put(("tool.started", "terminal", f"run {number}"))
    activity = progress.ToolActivity()
    activity.drain(ctx.progress_queue)
    title, steps = activity.summary(progress.turn_outcome({"failed": True}), 62)
    text = TelegramAdapter.format_compact_progress_summary(title, steps)
    assert "Did not complete" in text and "1:02" in text and "15 tool calls" in text
    assert "5 earlier calls" in text and "run 0" not in text and "run 14" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("already_limited", [True, False])
async def test_flood_wait_does_not_block_turn_or_lose_terminal_status(monkeypatch, already_limited):
    monkeypatch.setattr(progress, "_EDIT_INTERVAL", 0)
    ctx = context()
    sent = asyncio.Event()
    limited = asyncio.Event()
    waiting = asyncio.Event()
    recovered = asyncio.Event()
    settled = asyncio.Event()
    background = []
    edits = []

    async def wait_for_retry(delay):
        assert 0 < delay <= 40
        waiting.set()
        await recovered.wait()

    monkeypatch.setattr(progress, "_wait_for_terminal_retry", wait_for_retry, raising=False)

    async def send(*args, **kwargs):
        sent.set()
        return SendResult(success=True, message_id="21")

    async def edit(chat, message, text, *, finalize=False, **kwargs):
        edits.append((message, text, finalize))
        if not recovered.is_set():
            limited.set()
            return SendResult(success=False, retry_after=40)
        assert finalize
        settled.set()
        return SendResult(success=True, message_id=message)

    adapter = SimpleNamespace(
        format_compact_progress_summary=TelegramAdapter.format_compact_progress_summary,
        send=AsyncMock(side_effect=send),
        edit_message=AsyncMock(side_effect=edit),
    )
    ctx.progress_queue.put(("tool.started", "terminal", "pytest -q"))
    task = asyncio.create_task(progress.send_compact_progress(
        ctx, adapter, lambda: False, retain_task=background.append,
    ))
    try:
        await asyncio.wait_for(sent.wait(), 2)
        if already_limited:
            ctx.progress_queue.put(("tool.started", "read_file", "README.md"))
            await asyncio.wait_for(limited.wait(), 2)
        ctx.compact_progress_outcome = "complete"
        await settle_turn_senders(task)

        # This is where gateway cleanup can hand control back to reply delivery.
        assert len(edits) == 1
        assert edits[0][2] is not already_limited
        assert len(background) == 1
        await asyncio.wait_for(waiting.wait(), 2)
        assert not settled.is_set()
        recovered.set()
        await asyncio.wait_for(background[0], 2)
        assert settled.is_set()
        adapter.send.assert_awaited_once()
        assert len(edits) == 2
        assert all(edit[0] == "21" for edit in edits)
        assert edits[-1][2] and "Completed" in edits[-1][1]
    finally:
        for pending in [task, *background]:
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, *background, return_exceptions=True)
