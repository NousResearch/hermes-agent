"""Busy plain text waits out compression on both messaging queues (#169568)."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.waiting import async_wait_until


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["adapter", "priority", "durable"])
@pytest.mark.parametrize(
    "mode, locked, steered",
    [
        pytest.param("steer", True, False, id="steer-locked"),
        pytest.param("steer", False, True, id="steer-unlocked"),
        pytest.param("interrupt", True, False, id="interrupt-locked"),
        pytest.param("queue", False, False, id="queue-unlocked"),
    ],
)
async def test_busy_follow_up_during_compression(
    monkeypatch, request, path, mode, locked, steered
):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig())
    request.addfinalizer(runner.session_store.close_all_db_handles)
    runner._busy_input_mode = mode
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False)
    )
    monkeypatch.setattr(
        adapter,
        "send",
        AsyncMock(return_value=SendResult(success=True, message_id="sent")),
    )
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    authority = None
    if path == "durable":
        authority = await initialize_session_authority(
            runner, profile_id="default", instance_id="owner"
        )
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    key = runner._session_key_for_source(source)
    sid = runner.session_store.get_or_create_session(source).session_id
    coordination = runner.persistence.coordination
    started, finish = asyncio.Event(), asyncio.Event()
    agent = Mock(spec=["steer", "interrupt", "get_activity_summary"])
    agent.steer.return_value = True
    agent.get_activity_summary.return_value = {}
    turns = []

    async def turn(event, source, quick_key, run_generation):
        turns.append(event.text)
        if event.text == "first":
            running = runner._session_state(quick_key).turn
            running.agent, running.event = agent, event
            started.set()
            await finish.wait()
        captured = execution_result.get()
        if captured is not None:
            captured["result"] = {"final_response": "ok", "messages": []}
        return "ok"

    def follow_up_rows():
        if authority is None:
            return []
        rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
        return [(row.status, row.outcome) for row in rows if row.request_id == "b"]

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await adapter.handle_message(
        MessageEvent(text="first", source=source, message_id="a", reply_expected=False)
    )
    await asyncio.wait_for(started.wait(), 10)
    opener = runner._session_state(key).turn.event
    assert opener.reply_expected is False
    if locked:
        assert coordination.try_acquire_compression_lock(session_id=sid, holder="test")
    try:
        follow_up = MessageEvent(
            text="follow up", source=source, message_id="b", reply_expected=True
        )
        # The priority path reaches the runner without the adapter's busy guard.
        if path == "priority":
            await runner._handle_message(follow_up)
        else:
            await adapter.handle_message(follow_up)
        depth = runner._queue_depth(key, adapter=adapter)
        rows = follow_up_rows()
        assert turns == ["first"]
        agent.interrupt.assert_not_called()
        if steered:
            agent.steer.assert_called_once()
            assert agent.steer.call_args.args[0].endswith("follow up")
        else:
            assert not agent.steer.called, (
                agent.steer.call_args,
                opener.reply_expected,
                depth,
                rows,
            )
        assert opener.reply_expected is steered
        assert depth == (0 if authority or steered else 1)
        assert rows == ([("queued", None)] if authority and not steered else [])
    finally:
        if locked:
            coordination.release_compression_lock(session_id=sid, holder="test")
        finish.set()
        await async_wait_until(
            lambda: key not in adapter._active_sessions,
            timeout=15,
            what="adapter drain",
        )

    if authority and not steered:
        await async_wait_until(
            lambda: follow_up_rows() == [("terminal", "completed")],
            timeout=15,
            what="follow-up settlement",
        )
    assert turns == (["first"] if steered else ["first", "follow up"])
    assert runner._queue_depth(key, adapter=adapter) == 0
    if steered:
        assert not follow_up_rows()
