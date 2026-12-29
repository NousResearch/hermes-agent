"""A due ``schedule_wake`` is one turn of the chat that armed it, and none once that chat moved on (#122444).

Real GatewayRunner, DiscordAdapter, SessionAuthority and queue over SQLite; the turn is a stand-in."""
import asyncio
import time

import pytest

from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_a_due_wake_runs_once_in_its_own_chat_and_is_dropped_after_new(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from hermes_cli import wake
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))

    turns, sent = [], []

    async def send(chat_id, content, reply_to=None, metadata=None):
        sent.append(content)
        return SendResult(success=True, message_id="sent")
    monkeypatch.setattr(adapter, "send", send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    key = runner.session_store._generate_session_key(source)
    async def turn(event, source, quick_key, run_generation):
        turns.append(event.text)
        if (captured := execution_result.get()) is not None:
            captured["result"] = {"final_response": "reply", "messages": []}
        return "reply"
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)

    async def say(text):
        before = len(turns)
        await adapter.handle_message(MessageEvent(text=text, source=source, message_id=text))
        await async_wait_until(lambda: len(turns) > before and key not in runner._running_agents, timeout=15, what=text)
        return runner.session_store.peek_session_id(key)

    old = await say("hello")
    armed = wake.schedule_wake(old, "/exit", time.time() - 1, session_key=key)
    settle = wake.settle_wake
    monkeypatch.setattr(wake, "settle_wake", lambda *_a, **_k: None)  # the gateway dies before the row is marked
    await runner._wake_fire_one(old, armed)
    await async_wait_until(lambda: len(turns) == 2, timeout=15, what="the wake's turn")
    assert turns[1].startswith("[Wake") and "/exit" in turns[1]  # chat text, never the command
    monkeypatch.setattr(wake, "settle_wake", settle)
    await async_wait_until(lambda: key not in runner._running_agents, timeout=15, what="the wake's turn to end")
    await runner._wake_fire_one(old, armed)  # the restarted gateway finds the row still armed
    assert wake.load_wake(old).status == "done" and wake.load_wake(old).fire_count == 1
    await async_wait_until(lambda: sent == ["reply", "reply"], timeout=15, what="the wake's answer in the chat")

    armed = wake.schedule_wake(old, "check the deploy", time.time() - 1, session_key=key)
    await adapter.handle_message(MessageEvent(text="/new", source=source, message_id="new"))
    await async_wait_until(lambda: "Confirm /new" in sent[-1], timeout=15, what="the /new confirmation")
    await adapter.handle_message(MessageEvent(text="/approve", source=source, message_id="confirm-new"))
    await async_wait_until(lambda: runner.session_store.peek_session_id(key) != old, timeout=15, what="/new")
    assert wake.load_wake(old).status == "done"  # cancelled now: /resume before it is due must not revive it
    await runner._wake_fire_one(old, armed)
    await say("after")
    assert wake.load_wake(old).status == "done"
    assert [t for t in turns if t.startswith("[Wake")] == turns[1:2]  # neither replayed nor run in the new chat
