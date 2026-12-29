"""A due ``schedule_wake`` is one turn of the chat that armed it, and none once that chat moved on (#122444).

Real GatewayRunner, DiscordAdapter, SessionAuthority and queue over SQLite; the turn is a stand-in."""
import asyncio
import time

import pytest

from tests.waiting import async_wait_until


async def _idle(runner):
    """A reply is sent before its turn ends, and a wake due in between stays armed for the next scan."""
    await async_wait_until(lambda: not runner._running_agents, timeout=15, what="the chat to go idle")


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


@pytest.mark.asyncio
async def test_a_wake_armed_in_the_conversation_a_chat_moved_past_runs_there(monkeypatch):
    """The app still has the old conversation open: its wake is its own turn, never the chat's, restart included."""
    from gateway.session_mutations import retire_live_sessions
    from hermes_cli import wake
    from tests.gateway.test_authority_lane_moves_on import _app_turn
    from tests.gateway.test_detached_conversation_lifecycle import _moved_on

    runner, _adapter, authority, _source, sent, ran, _gates, _lane, old = await _moved_on(monkeypatch)
    sid, replies = old.session_id, len(sent)
    assert await _app_turn(authority, old, "from the app") == ("terminal", "completed")
    for restarted in (False, True):
        before = len(ran)
        armed = wake.schedule_wake(sid, "check", time.time() - 1, session_key=authority.sessions[sid].route)
        if restarted:
            retire_live_sessions(authority, [sid])  # what a restart leaves: not mounted
        await runner._wake_fire_one(sid, armed)
        assert wake.load_wake(sid).fire_count == 1 + restarted
        await async_wait_until(lambda: len(ran) > before, timeout=15, what="the wake's turn")
        assert ran[-1][1] == sid
        await _idle(runner)
    assert len(sent) == replies


@pytest.mark.asyncio
async def test_a_wake_never_runs_as_a_sender_removed_from_the_allowlist(monkeypatch):
    """A shared chat's wake runs as its last speaker, not as whoever opened the chat."""
    from hermes_cli import wake
    from tests.gateway.test_authority_lane_moves_on import _chat, _gateway

    runner, adapter, _authority, _source, sent, ran, _gates = await _gateway(monkeypatch)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42,99")
    runner.config.group_sessions_per_user = False
    opener, speaker = (adapter.build_source(chat_id="7", chat_type="group", user_id=user) for user in ("42", "99"))
    await _chat(adapter, opener, sent, "hello")
    await _chat(adapter, speaker, sent, "wake yourself later")
    key = runner.session_store._generate_session_key(speaker)
    sid, before = runner.session_store.peek_session_id(key), len(ran)
    await _idle(runner)
    armed = wake.schedule_wake(sid, "check", time.time() - 1, session_key=key)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    await runner._wake_fire_one(sid, armed)
    state = wake.load_wake(sid)
    assert (state.status, state.fire_count, len(ran)) == ("done", 0, before)  # settled: it must not hold idle exit


@pytest.mark.asyncio
async def test_a_due_wake_waits_for_an_active_goal(monkeypatch):
    from hermes_cli import wake
    from hermes_cli.goals import GoalManager
    from tests.gateway.test_authority_lane_moves_on import _chat, _gateway

    runner, adapter, _authority, source, sent, ran, _gates = await _gateway(monkeypatch)
    await _chat(adapter, source, sent, "hello")
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    await _idle(runner)
    goal = GoalManager(session_id=sid)
    goal.set("ship it")
    armed = wake.schedule_wake(sid, "check", time.time() - 1, session_key=key)
    await runner._wake_fire_one(sid, armed)
    assert wake.load_wake(sid).status == "active" and len(ran) == 1
    goal.pause()
    await runner._wake_fire_one(sid, armed)
    await async_wait_until(lambda: len(ran) == 2, timeout=15, what="the wake's turn")


@pytest.mark.asyncio
async def test_a_wake_in_a_chat_with_no_committed_message_still_runs(monkeypatch):
    """A chat that has only used commands has no sender to borrow, so the queue declines its wake."""
    from hermes_cli import wake
    from tests.gateway.test_authority_lane_moves_on import _gateway

    runner, _adapter, _authority, source, sent, ran, _gates = await _gateway(monkeypatch)
    entry = runner.session_store.get_or_create_session(source)
    armed = wake.schedule_wake(entry.session_id, "check", time.time() - 1, session_key=entry.session_key)
    await runner._wake_fire_one(entry.session_id, armed)
    await async_wait_until(lambda: sent, timeout=15, what="the wake's answer in the chat")
    assert len(ran) == 1 and wake.load_wake(entry.session_id).fire_count == 1


@pytest.mark.asyncio
async def test_one_failing_wake_does_not_stop_the_others(monkeypatch):
    from hermes_cli import wake
    from tests.gateway.test_authority_lane_moves_on import _gateway

    runner, *_ = await _gateway(monkeypatch)
    for sid in ("a", "b", "c"):
        wake.schedule_wake(sid, "check", time.time() - 1)
    tried = []

    async def fire(sid, _state, _profile):
        tried.append(sid)
        if sid == "a":
            raise RuntimeError("broken")
    monkeypatch.setattr(runner, "_wake_fire_one", fire)
    await runner._fire_due_wakes(time.time(), None)
    assert sorted(tried) == ["a", "b", "c"]
