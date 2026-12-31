"""Discord approval prompts can opt into owner mentions."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from plugins.platforms.discord.adapter import (
    DiscordAdapter,
    _apply_yaml_config,
)


class _FakeChannel:
    def __init__(self):
        self.sent_kwargs = None

    async def send(self, **kwargs):
        self.sent_kwargs = kwargs
        return SimpleNamespace(id=12345)


class _FakeClient:
    def __init__(self, channel):
        self.channel = channel

    def get_channel(self, channel_id):
        return self.channel


def _message(user_id, *, bot=False):
    return SimpleNamespace(author=SimpleNamespace(id=user_id, bot=bot))


def _thread(messages, starter_message=None):
    import discord

    class FakeThread(discord.Thread):
        id = 99
        parent = None

        def __init__(self):
            self._messages = messages
            self.sent_kwargs = None

        def history(self, *, limit=None):
            async def generate():
                for message in self._messages:
                    yield message
            return generate()

        async def send(self, **kwargs):
            self.sent_kwargs = kwargs
            return SimpleNamespace(id=12345)

    FakeThread.starter_message = starter_message
    return FakeThread()


@pytest.mark.asyncio
async def test_exec_approval_mentions_allowed_users_when_enabled(monkeypatch):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    channel = _FakeChannel()
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"222", "111", "alice"}
    adapter._allowed_role_ids = set()
    adapter.config = SimpleNamespace(extra=None)

    result = await adapter.send_exec_approval(
        chat_id="99",
        command="make check",
        session_key="session-1",
        description="dangerous command",
    )

    assert result.success is True
    # Mentions are prepended to the (always present) content mirror.
    assert channel.sent_kwargs["content"].startswith("<@111> <@222>\n")
    assert "make check" in channel.sent_kwargs["content"]
    assert "allowed_mentions" in channel.sent_kwargs


@pytest.mark.asyncio
async def test_exec_approval_participants_scope_mentions_thread_participants(monkeypatch):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS_SCOPE", "participants")
    channel = _thread([_message("999", bot=True), _message("111"), _message("333")])
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"222", "111"}
    adapter._allowed_role_ids = set()
    adapter.config = SimpleNamespace(extra=None)

    result = await adapter.send_exec_approval(
        chat_id="99", command="make check", session_key="session-1", description="dangerous command",
    )

    assert result.success is True
    assert channel.sent_kwargs["content"].startswith("<@111>\n")
    assert "<@222>" not in channel.sent_kwargs["content"]


@pytest.mark.asyncio
async def test_exec_approval_participants_scope_uses_thread_starter(monkeypatch):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS_SCOPE", "participants")
    channel = _thread([_message("999", bot=True)], starter_message=_message("222"))
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"222", "111"}
    adapter._allowed_role_ids = set()
    adapter.config = SimpleNamespace(extra=None)

    result = await adapter.send_exec_approval(
        chat_id="99", command="make check", session_key="session-1", description="dangerous command",
    )

    assert result.success is True
    assert channel.sent_kwargs["content"].startswith("<@222>\n")
    assert "<@111>" not in channel.sent_kwargs["content"]


@pytest.mark.asyncio
async def test_exec_approval_participants_scope_combines_history_and_thread_starter(monkeypatch):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS_SCOPE", "participants")
    channel = _thread([_message("111")], starter_message=_message("222"))
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"222", "111"}
    adapter._allowed_role_ids = set()
    adapter.config = SimpleNamespace(extra=None)

    result = await adapter.send_exec_approval(
        chat_id="99", command="make check", session_key="session-1", description="dangerous command",
    )

    assert result.success is True
    assert channel.sent_kwargs["content"].startswith("<@111> <@222>\n")


@pytest.mark.asyncio
async def test_exec_approval_participants_scope_falls_back_to_all_when_nobody_matches(monkeypatch):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS_SCOPE", "participants")
    channel = _thread([_message("999", bot=True), _message("888")])
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"222", "111"}
    adapter._allowed_role_ids = set()
    adapter.config = SimpleNamespace(extra=None)

    result = await adapter.send_exec_approval(
        chat_id="99", command="make check", session_key="session-1", description="dangerous command",
    )

    assert result.success is True
    assert channel.sent_kwargs["content"].startswith("<@111> <@222>\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["all", "participants"])
async def test_exec_approval_resolves_the_channel_once(monkeypatch, scope):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS_SCOPE", scope)
    channel = _thread([_message("111")])
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"111"}
    adapter._allowed_role_ids = set()
    adapter.config = SimpleNamespace(extra=None)
    lookups = []

    async def resolve(channel_id):
        lookups.append(channel_id)
        return channel

    monkeypatch.setattr(adapter, "_resolve_channel", resolve)

    result = await adapter.send_exec_approval(
        chat_id="99", command="make check", session_key="session-1", description="dangerous command",
    )

    assert result.success is True
    assert len(lookups) == 1


async def _participant_prompt(monkeypatch, channel, **extra):
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS", "true")
    monkeypatch.setenv("DISCORD_APPROVAL_MENTIONS_SCOPE", "participants")
    adapter = object.__new__(DiscordAdapter)
    adapter._client = _FakeClient(channel)
    adapter._allowed_user_ids = {"111", "222"}
    adapter._allowed_role_ids = set()
    adapter.platform = Platform.DISCORD
    adapter.config = SimpleNamespace(extra=extra)
    result = await adapter.send_exec_approval(
        chat_id="99", command="make check", session_key="session-1", description="dangerous command",
    )
    assert result.success, result.error
    return channel.sent_kwargs["content"].splitlines()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("admin_present, expected", [(False, "<@111> <@222>"), (True, "<@222>")])
async def test_participants_only_narrow_for_eligible_admins(monkeypatch, admin_present, expected):
    channel = _thread([_message("111")], starter_message=_message("222") if admin_present else None)
    assert await _participant_prompt(
        monkeypatch, channel, require_admin_for_exec_approval=True, allow_admin_from=["222"],
    ) == expected


@pytest.mark.asyncio
async def test_participants_fetch_uncached_starter(monkeypatch):
    channel = _thread([])
    channel.parent = SimpleNamespace(fetch_message=AsyncMock(return_value=_message("222")))
    assert await _participant_prompt(monkeypatch, channel) == "<@222>"
    channel.parent.fetch_message.assert_awaited_once_with(channel.id)


@pytest.mark.asyncio
async def test_participants_denied_history_preserves_broadcast(monkeypatch):
    channel = _thread([], starter_message=_message("111"))

    def denied(*, limit):
        raise PermissionError

    channel.history = denied
    assert await _participant_prompt(monkeypatch, channel) == "<@111> <@222>"


@pytest.mark.asyncio
async def test_participants_non_thread_preserves_broadcast(monkeypatch):
    assert await _participant_prompt(monkeypatch, _FakeChannel()) == "<@111> <@222>"


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", ["history", "starter"])
async def test_participants_timeout_discards_partial_matches(monkeypatch, stall):
    monkeypatch.setattr(DiscordAdapter, "_PARTICIPANT_LOOKUP_TIMEOUT", 0.01)
    channel = _thread([_message("111")])

    async def slow_history(*, limit):
        yield _message("111")
        await asyncio.Event().wait()

    async def slow_fetch(message_id):
        await asyncio.Event().wait()

    if stall == "history":
        channel.history = slow_history
    else:
        channel.parent = SimpleNamespace(fetch_message=slow_fetch)
    assert await asyncio.wait_for(_participant_prompt(monkeypatch, channel), 1) == "<@111> <@222>"


def test_yaml_config_seeds_approval_mentions_scope(monkeypatch):
    monkeypatch.delenv("DISCORD_APPROVAL_MENTIONS_SCOPE", raising=False)

    seeded = _apply_yaml_config({}, {"approval_mentions_scope": "Participants"})

    assert os.environ["DISCORD_APPROVAL_MENTIONS_SCOPE"] == "participants"
    assert seeded["approval_mentions_scope"] == "participants"


def test_yaml_config_seeds_websocket_health_with_primary_precedence(monkeypatch):
    for key in (
        "HERMES_DISCORD_LIVENESS_INTERVAL_SECONDS",
        "HERMES_DISCORD_LIVENESS_FAILURE_THRESHOLD",
    ):
        monkeypatch.delenv(key, raising=False)

    seeded = _apply_yaml_config(
        {},
        {
            "websocket_liveness_interval_seconds": 11,
            "liveness_interval_seconds": 99,
            "websocket_liveness_failure_threshold": 2,
            "websocket_heartbeat_ack_max_age_seconds": 75,
            "websocket_max_latency_seconds": 30,
        },
    )

    assert os.environ["HERMES_DISCORD_LIVENESS_INTERVAL_SECONDS"] == "11"
    assert os.environ["HERMES_DISCORD_LIVENESS_FAILURE_THRESHOLD"] == "2"
    assert seeded == {
        "websocket_liveness_interval_seconds": 11,
        "websocket_liveness_failure_threshold": 2,
        "websocket_heartbeat_ack_max_age_seconds": 75,
        "websocket_max_latency_seconds": 30,
    }


