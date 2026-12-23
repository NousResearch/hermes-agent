"""Invariant: messaging ``/stop`` kills the background processes THIS chat's session started (idle, or
mid-turn through the busy fast path) and never another chat's, so a forgotten server cannot outlive
the stop that should have ended it. Real ``GatewayRunner``, real process registry, real ``sleep``.
"""
import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tests.gateway.test_stop_ends_background_delegations import _Adapter
from terminal_backends.process_registry import process_registry

pytestmark = pytest.mark.platforms("posix")


def _status(key: str) -> list[str]:
    return [p["status"] for p in process_registry.list_sessions(session_key=key)]


@pytest.mark.asyncio
@pytest.mark.parametrize("session_state", ["idle", "busy"])
async def test_stop_kills_only_this_chats_background_processes(monkeypatch, session_state):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    adapter = _Adapter()
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    runner.adapters = {Platform.TELEGRAM: adapter}
    def chat(chat_id: str) -> MessageEvent:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm", user_id="u1",
                               user_name="tester")
        return MessageEvent(text="/stop", message_type=MessageType.TEXT, source=source)
    event = chat(f"mine-{session_state}")
    source, key = event.source, adapter._event_session_key(event)
    other_key = adapter._event_session_key(chat(f"other-{session_state}"))
    mine = process_registry.spawn_local("sleep 300", session_key=key)
    other = process_registry.spawn_local("sleep 300", session_key=other_key)
    try:
        if session_state == "busy":
            reply = await runner._busy_stop_command(event, key, source)
        else:
            reply = await runner._handle_stop_command(event)
        assert "background process" in str(reply), reply  # not "No active task to stop."
        assert _status(key) == ["exited"]
        assert _status(other_key) == ["running"]  # another chat's process is untouched
    finally:
        for proc in (mine, other):
            process_registry.kill_process(proc.id)


@pytest.mark.asyncio
async def test_stop_kills_a_process_a_subagent_handed_back_to_this_chat(monkeypatch):
    """``handoff_process`` re-keys a subagent's process to the parent agent's ``session_id`` (the
    conversation id), not the route key: an idle ``/stop`` still ends it, and never another chat's."""
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    adapter = _Adapter()
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    runner.adapters = {Platform.TELEGRAM: adapter}

    def chat(chat_id: str) -> MessageEvent:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm", user_id="u1",
                               user_name="tester")
        return MessageEvent(text="/stop", message_type=MessageType.TEXT, source=source)

    event, other_event = chat("handoff-mine"), chat("handoff-other")
    mine_sid = (await runner.async_session_store.get_or_create_session(event.source)).session_id
    other_sid = (await runner.async_session_store.get_or_create_session(other_event.source)).session_id
    mine = process_registry.spawn_local("sleep 300", session_key=mine_sid)
    other = process_registry.spawn_local("sleep 300", session_key=other_sid)
    try:
        reply = await runner._handle_stop_command(event)
        assert "background process" in str(reply), reply
        assert _status(mine_sid) == ["exited"]
        assert _status(other_sid) == ["running"]
    finally:
        for proc in (mine, other):
            process_registry.kill_process(proc.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
async def test_new_reaps_only_the_ending_chats_unpersisted_processes(monkeypatch, busy):
    """A reset can outlive the cached agent and its original task ID."""
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    adapter = _Adapter()
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id=f"reset-{busy}", chat_type="dm", user_id="u1")
    event = MessageEvent(text="/new", message_type=MessageType.TEXT, source=source)
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key

    jobs = []

    def spawn(route, **kwargs):
        job = process_registry.spawn_local("sleep 300", session_key=route, **kwargs)
        jobs.append(job)
        return job

    try:
        old = spawn(key, owner_task_id="before-compression")
        handoff = spawn(entry.session_id)
        persisted = spawn(key, persist_on_release=True)
        other = spawn(key + "-other")
        boundary = "_interrupt_and_clear_session" if busy else "_hm_stop_owner_turn"
        stop = getattr(runner, boundary)

        async def start_replacement(*args, **kwargs):
            await stop(*args, **kwargs)
            spawn(key)  # the route is already in use by a replacement turn

        monkeypatch.setattr(runner, boundary, start_replacement)
        if busy:
            await runner._busy_new_command(event, key, source)
        else:
            await runner._handle_reset_command(event)
        assert old.exited and handoff.exited
        assert not persisted.exited and not other.exited
        assert len(jobs) == 5 and not jobs[-1].exited
    finally:
        for job in jobs:
            process_registry.kill_process(job.id)
