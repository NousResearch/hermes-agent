"""Regression tests: messaging /stop revokes pending slash-command confirmations."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.i18n import t
from approval import slash_confirm
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_detached import detached_key


@pytest.fixture(autouse=True)
def _clean_slash_confirm():
    slash_confirm._pending.clear()
    yield
    slash_confirm._pending.clear()


def _runner() -> GatewayRunner:
    return GatewayRunner(
        config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")})
    )


def _stop_event(chat_id: str, *, user_id: str = "u1", chat_type: str = "dm", thread_id: str | None = None) -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_type=chat_type,
        user_id=user_id, user_name=user_id, thread_id=thread_id,
    )
    return MessageEvent(text="/stop", message_type=MessageType.TEXT, source=source)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["idle", "busy"])
async def test_stop_revokes_pending_slash_confirmation(path: str):
    runner = _runner()
    event = _stop_event(f"mine-{path}")
    other_event = _stop_event(f"other-{path}")
    session_key = runner._session_key_for_source(event.source)
    other_key = runner._session_key_for_source(other_event.source)
    calls: list[str] = []

    async def mine_handler(choice: str) -> str:
        calls.append(choice)
        return "executed"

    async def other_handler(choice: str) -> str:
        return f"other:{choice}"

    slash_confirm.register(session_key, "c1", "new", mine_handler)
    slash_confirm.register(other_key, "c2", "new", other_handler)

    if path == "busy":
        async def _assert_revoked_before_await(_quick_key: str, *, arrival=None) -> None:
            assert slash_confirm.get_pending(_quick_key) is None

        runner._hm_stop_owner_turn = _assert_revoked_before_await
        handled, reply = await runner._hm_busy_slash_or_photo(event, event.source, session_key)
        assert handled is True
    else:
        reply = await runner._handle_stop_command(event)

    assert str(reply) == t("gateway.stop.stopped")
    assert slash_confirm.get_pending(session_key) is None
    assert await slash_confirm.resolve(session_key, "c1", "once") is None
    assert calls == []
    assert await slash_confirm.resolve(other_key, "c2", "once") == "other:once"


@pytest.mark.asyncio
async def test_idle_stop_cleans_stale_slash_confirmation_with_no_active_reply():
    runner = _runner()
    event = _stop_event("stale-chat")
    session_key = runner._session_key_for_source(event.source)

    async def handler(_choice: str) -> str:
        return "executed"

    slash_confirm.register(session_key, "c-stale", "new", handler)
    slash_confirm._pending[session_key]["created_at"] = time.time() - (slash_confirm.DEFAULT_TIMEOUT_SECONDS + 60)

    reply = await runner._handle_stop_command(event)

    assert reply == t("gateway.stop.no_active")
    assert slash_confirm.get_pending(session_key) is None


@pytest.mark.asyncio
async def test_direct_busy_stop_command_revokes_pending_slash_confirmation():
    runner = _runner()
    event = _stop_event("direct-busy")
    session_key = runner._session_key_for_source(event.source)

    async def handler(_choice: str) -> str:
        return "executed"

    slash_confirm.register(session_key, "c-direct", "new", handler)

    reply = await runner._busy_stop_command(event, session_key, event.source)

    assert str(reply) == t("gateway.stop.stopped")
    assert slash_confirm.get_pending(session_key) is None
    assert await slash_confirm.resolve(session_key, "c-direct", "once") is None


@pytest.mark.asyncio
async def test_shared_chat_stop_respects_slash_confirm_requester_authority():
    runner = _runner()
    alice_stop = _stop_event("-100group", user_id="alice", chat_type="group", thread_id="t1")
    bob_stop = _stop_event("-100group", user_id="bob", chat_type="group", thread_id="t1")
    session_key = runner._session_key_for_source(alice_stop.source)
    assert runner._session_key_for_source(bob_stop.source) == session_key

    async def handler(_choice: str) -> str:
        return "executed"

    slash_confirm.register(
        session_key, "c-group", "new", handler,
        authority={"requester_id": "alice", "requester_name": "Alice", "chat_type": "group", "approvers": []},
    )

    bob_reply = await runner._handle_stop_command(bob_stop)
    assert bob_reply == t("gateway.stop.no_active")
    assert (slash_confirm.get_pending(session_key) or {}).get("confirm_id") == "c-group"

    alice_reply = await runner._handle_stop_command(alice_stop)
    assert str(alice_reply) == t("gateway.stop.stopped")
    assert slash_confirm.get_pending(session_key) is None
    assert await slash_confirm.resolve(session_key, "c-group", "once") is None


@pytest.mark.asyncio
async def test_busy_stop_preserves_confirmation_registered_during_stop_await():
    runner = _runner()
    event = _stop_event("busy-overlap")
    session_key = runner._session_key_for_source(event.source)
    calls: list[str] = []

    async def original_handler(choice: str) -> str:
        calls.append(f"orig:{choice}")
        return "orig"

    async def replacement_handler(choice: str) -> str:
        calls.append(f"new:{choice}")
        return f"new:{choice}"

    slash_confirm.register(session_key, "c-orig", "new", original_handler)

    async def _register_replacement_at_fence(_quick_key: str, *, arrival=None) -> None:
        assert slash_confirm.get_pending(_quick_key) is None
        slash_confirm.register(_quick_key, "c-new", "reload", replacement_handler)

    runner._hm_stop_owner_turn = _register_replacement_at_fence
    handled, reply = await runner._hm_busy_slash_or_photo(event, event.source, session_key)

    assert handled is True
    assert str(reply) == t("gateway.stop.stopped")
    assert (slash_confirm.get_pending(session_key) or {}).get("confirm_id") == "c-new"
    assert await slash_confirm.resolve(session_key, "c-new", "once") == "new:once"
    assert calls == ["new:once"]


@pytest.mark.asyncio
async def test_fallback_stop_revokes_before_await_and_preserves_replacement(monkeypatch):
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "u1")
    runner = GatewayRunner(
        config=GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="x")})
    )
    channel_key = "agent:main:slack:channel:C1"
    stop_source = SessionSource(
        platform=Platform.SLACK, chat_id="C1", chat_type="thread",
        thread_id="1700.1", user_id="u1", user_name="u1",
    )
    event = MessageEvent(text="/stop", message_type=MessageType.TEXT, source=stop_source)
    assert runner._session_key_for_source(stop_source) != channel_key

    runner._running_agents[channel_key] = object()
    interrupted: list[tuple[str, str]] = []
    calls: list[str] = []

    async def original_handler(choice: str) -> str:
        calls.append(f"orig:{choice}")
        return "orig"

    async def replacement_handler(choice: str) -> str:
        calls.append(f"new:{choice}")
        return f"new:{choice}"

    async def _fake_interrupt(session_key: str, _source: SessionSource, *, interrupt_reason: str, invalidation_reason: str) -> None:
        interrupted.append((session_key, invalidation_reason))
        runner._running_agents.pop(session_key, None)

    monkeypatch.setattr(runner, "_interrupt_and_clear_session", _fake_interrupt)
    slash_confirm.register(channel_key, "c-orig", "new", original_handler)

    orig_get_or_create = runner.async_session_store.get_or_create_session

    async def _register_replacement_during_await(src: SessionSource):
        assert slash_confirm.get_pending(channel_key) is None
        slash_confirm.register(channel_key, "c-new", "reload", replacement_handler)
        return await orig_get_or_create(src)

    monkeypatch.setattr(runner.async_session_store, "get_or_create_session", _register_replacement_during_await)

    reply = await runner._handle_stop_command(event)

    assert str(reply) == t("gateway.stop.stopped")
    assert interrupted == [(channel_key, "stop_command_chat_scope")]
    assert await slash_confirm.resolve(channel_key, "c-orig", "once") is None
    assert (slash_confirm.get_pending(channel_key) or {}).get("confirm_id") == "c-new"
    assert await slash_confirm.resolve(channel_key, "c-new", "once") == "new:once"
    assert calls == ["new:once"]


@pytest.mark.asyncio
async def test_resumed_stop_keeps_new_detached_prompt_and_unstopped_channel_prompt(monkeypatch):
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "u1")
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="x")}))
    source = SessionSource(platform=Platform.SLACK, chat_type="thread", chat_id="C1", thread_id="1700.1", user_id="u1")
    event = MessageEvent(text="/stop", source=source)
    store = runner.async_session_store
    entry = await store.get_or_create_session(source)
    key = detached_key(entry.session_key, entry.session_id)
    channel = "agent:main:slack:channel:C1"
    monkeypatch.setattr(runner, "session_authorities", None, raising=False)
    monkeypatch.setattr(runner, "session_authority", SimpleNamespace(logical_owner=lambda sid: sid), raising=False)
    runner._running_agents.update({key: object(), channel: object()})
    runner._hm_stop_owner_turn = AsyncMock()
    runner._interrupt_and_clear_session = AsyncMock()
    handler = AsyncMock(return_value="ack")
    slash_confirm.register(key, "original", "new", handler)
    slash_confirm.register(channel, "unrelated", "new", handler)
    observed = []

    async def lookup(_source):
        observed.append((slash_confirm.get_pending(key) or {}).get("confirm_id"))
        slash_confirm.register(key, "replacement", "new", handler)
        return entry

    monkeypatch.setattr(store, "get_or_create_session", lookup)
    await runner._handle_stop_command(event)
    assert [call.args[0] for call in runner._interrupt_and_clear_session.await_args_list] == [key]
    assert (observed[0], (slash_confirm.get_pending(key) or {}).get("confirm_id"),
            (slash_confirm.get_pending(channel) or {}).get("confirm_id")) == (None, "replacement", "unrelated")


@pytest.mark.asyncio
@pytest.mark.parametrize("replaced_mid_await", [False, True])
async def test_resumed_stop_revokes_snapshotted_fallback_prompt_when_detached_finishes_mid_await(
    monkeypatch, replaced_mid_await: bool
):
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "u1")
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="x")}))
    source = SessionSource(platform=Platform.SLACK, chat_type="thread", chat_id="C1", thread_id="1700.1", user_id="u1")
    event = MessageEvent(text="/stop", source=source)
    store = runner.async_session_store
    entry = await store.get_or_create_session(source)
    key = detached_key(entry.session_key, entry.session_id)
    channel = "agent:main:slack:channel:C1"
    monkeypatch.setattr(runner, "session_authorities", None, raising=False)
    monkeypatch.setattr(runner, "session_authority", SimpleNamespace(logical_owner=lambda sid: sid), raising=False)
    runner._running_agents.update({key: object(), channel: object()})
    runner._hm_stop_owner_turn = AsyncMock()
    runner._interrupt_and_clear_session = AsyncMock()
    handler = AsyncMock(return_value="ack")
    slash_confirm.register(key, "orig-detached", "new", handler)
    slash_confirm.register(channel, "orig-channel", "new", handler)

    async def lookup(_source):
        # Detached turn finishes mid-await, shifting teardown onto the channel fallback run.
        runner._running_agents.pop(key, None)
        if replaced_mid_await:
            slash_confirm.register(channel, "replacement-channel", "reload", handler)
        return entry

    monkeypatch.setattr(store, "get_or_create_session", lookup)
    await runner._handle_stop_command(event)

    assert [call.args[0] for call in runner._interrupt_and_clear_session.await_args_list] == [channel]
    if replaced_mid_await:
        assert (slash_confirm.get_pending(channel) or {}).get("confirm_id") == "replacement-channel"
    else:
        assert slash_confirm.get_pending(channel) is None
        assert await slash_confirm.resolve(channel, "orig-channel", "once") is None
