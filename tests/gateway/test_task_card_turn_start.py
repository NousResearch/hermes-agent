"""Slack task-card lifecycle through the real gateway sender and a fake Web API."""

import asyncio
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from plugins.platforms.slack.adapter import SlackAdapter


def make_turn(**extra):
    adapter = SlackAdapter(PlatformConfig(enabled=True, extra={"native_task_cards": True, **extra}))
    client = AsyncMock()
    adapter._app = SimpleNamespace(client=client)
    adapter._team_clients["T1"] = client
    ctx = TurnContext(
        source=SessionSource(platform=Platform.SLACK, chat_id="C1", thread_id="100.1"),
        _progress_metadata={"thread_id": "100.1", "slack_team_id": "T1",
                            "recipient_team_id": "T1", "recipient_user_id": "U1"},
        _native_slack_task_cards=adapter.native_task_cards_enabled(),
        progress_queue=queue.Queue(),
    )
    runner = TurnRunner(SimpleNamespace(_delivery_adapter_for=lambda source: adapter), ctx)
    return runner, ctx, client


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["reply", "tool", "interrupt", "fast"])
async def test_one_card_from_turn_start_through_cleanup(outcome):
    runner, ctx, client = make_turn(native_task_card_on_turn_start=True)
    started = asyncio.Event()
    release = asyncio.Event()
    frames = []

    async def api_call(method, *, json):
        if method == "chat.startStream":
            if outcome == "fast":
                started.set()
                await release.wait()
            return {"ts": "100.2"}
        if method == "chat.appendStream":
            frames.append([c for c in json["chunks"] if c["type"] == "task_update"])
            started.set()
        return {"ok": True}

    client.api_call.side_effect = api_call
    sender = asyncio.create_task(runner.send_progress_messages())
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        if outcome == "tool":
            for phase in ("tool.started", "tool.completed"):
                ctx.progress_queue.put({"type": phase, "tool_call_id": "call-1", "tool_name": "terminal"})
        ctx.result_holder[0] = {"completed": outcome != "interrupt", "interrupted": outcome == "interrupt"}
    finally:
        sender.cancel()
        release.set()
        await sender

    methods = [call.args[0] for call in client.api_call.await_args_list]
    assert methods[0] == "chat.startStream" and methods.count("chat.startStream") == 1
    assert methods[-1] == "chat.stopStream" and methods.count("chat.stopStream") == 1
    assert len(frames[0]) == 1 and frames[0][0]["status"] == "in_progress"
    assert frames[-1][0]["id"] == frames[0][0]["id"]
    assert frames[-1][0]["status"] == ("error" if outcome == "interrupt" else "complete")
    if outcome == "tool":
        assert frames[-1][1]["id"] == "call-1"
        assert frames[-1][1]["status"] == "complete"
    client.chat_postMessage.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["default", "muted", "unthreaded", "failed"])
async def test_no_synthetic_text_progress_or_unrequested_card(case):
    options = {} if case == "default" else {"native_task_card_on_turn_start": True}
    runner, ctx, client = make_turn(**options)
    ctx.mute_notification_reply = case == "muted"
    if case == "unthreaded":
        ctx._progress_metadata = {}
        ctx.tool_progress_enabled = True
    client.api_call.side_effect = TimeoutError()
    sender = asyncio.create_task(runner.send_progress_messages())
    await asyncio.sleep(0)
    sender.cancel()
    await sender

    if case == "failed":
        assert [c.args[0] for c in client.api_call.await_args_list] == ["chat.startStream"]
    else:
        client.api_call.assert_not_awaited()
    client.chat_postMessage.assert_not_awaited()
