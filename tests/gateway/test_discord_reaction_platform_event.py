"""Discord ``reaction`` fire-site for ``gateway_platform_event`` (Telegram parity)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_discord_platform_events import (  # discord shim + helpers
    _DiscordThread,
    _adapter,
    _capture,
)


@pytest.fixture(autouse=True)
def _observer_available(monkeypatch):
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _name: True)


def _payload(*, user_id=777, channel_id=555, message_id=456, emoji_name="👍",
             emoji_id=None, guild_id=999, author_id=1, member_bot=False):
    return SimpleNamespace(
        user_id=user_id, channel_id=channel_id, message_id=message_id,
        emoji=SimpleNamespace(name=emoji_name, id=emoji_id), guild_id=guild_id,
        message_author_id=author_id,
        member=SimpleNamespace(bot=member_bot, display_name="alice"),
    )


def _with_client(a, *, bot_id=1, channel=None):
    a._client = SimpleNamespace(user=SimpleNamespace(id=bot_id),
                                get_channel=lambda _cid: channel)
    return a


def test_reaction_normalized_and_fired():
    a = _with_client(_adapter(), channel=SimpleNamespace(id=555))
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload()))
    assert len(seen) == 1
    event, source = seen[0]
    assert event == {
        "platform": "discord", "event_type": "reaction",
        "payload": {"emojis": ["👍"], "custom_emoji_ids": [], "chat_id": "555",
                    "message_id": "456", "thread_id": None, "message_author_id": "1"},
    }
    json.dumps(event)
    assert source.user_id == "777" and source.chat_id == "555"


def test_custom_emoji_goes_to_ids():
    a = _with_client(_adapter())
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload(emoji_name="party", emoji_id=4242)))
    p = seen[0][0]["payload"]
    assert p["emojis"] == [] and p["custom_emoji_ids"] == ["4242"]


def test_uncached_channel_falls_back_to_payload_channel():
    a = _with_client(_adapter(), channel=None)
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload(channel_id=321)))
    assert seen[0][0]["payload"]["chat_id"] == "321"


def test_reaction_in_thread_carries_thread_id():
    t = _DiscordThread()
    t.id = 888
    a = _with_client(_adapter(), channel=t)
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload(channel_id=888)))
    event, source = seen[0]
    assert event["payload"]["thread_id"] == "888" and source.thread_id == "888"


def test_own_bot_reaction_dropped():
    a = _with_client(_adapter(), bot_id=777)
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload(user_id=777)))
    assert seen == []


def test_other_bot_reaction_dropped():
    a = _with_client(_adapter())
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload(member_bot=True)))
    assert seen == []


@pytest.mark.parametrize("missing", ["user_id", "channel_id", "message_id"])
def test_missing_ids_drop(missing):
    a = _with_client(_adapter(), channel=SimpleNamespace(id=555))
    seen = _capture(a)
    asyncio.run(a._on_platform_reaction_add(_payload(**{missing: None})))
    assert seen == []


def test_no_subscriber_skips(monkeypatch):
    a = _with_client(_adapter())
    handler = AsyncMock()
    a.set_platform_event_handler(handler)
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _n: False)
    asyncio.run(a._on_platform_reaction_add(_payload()))
    handler.assert_not_awaited()


def test_no_gateway_callback_fails_closed():
    a = _with_client(_adapter())
    asyncio.run(a._on_platform_reaction_add(_payload()))  # no raise


def _gateway_observer(a, monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from unittest.mock import MagicMock

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True)})
    runner.adapters = {Platform.DISCORD: a}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    invoke = MagicMock()
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", invoke)
    a.set_platform_event_handler(runner._handle_gateway_platform_event)
    return runner, invoke


@pytest.mark.parametrize("cached", [False, True])
def test_dm_reaction_without_member_uses_dm_authorization(cached, monkeypatch):
    # Group-only permission must not let this actor's private reaction through.
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "123")
    monkeypatch.setenv("DISCORD_GROUP_ALLOWED_USERS", "777")
    a = _with_client(_adapter(), channel=SimpleNamespace(id=555) if cached else None)
    runner, invoke = _gateway_observer(a, monkeypatch)
    payload = _payload(guild_id=None)
    payload.member = None
    asyncio.run(a._on_platform_reaction_add(payload))
    invoke.assert_not_called()
    # An explicit DM grant does admit it, with an unambiguously DM source.
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "777")
    parts = a._reaction_event_parts(payload)
    source = a._source_for_platform_event(**parts[1])
    assert source.chat_type == "dm", "DM reaction must use the DM authorization axis"
    assert source.role_authorized is False
    assert runner._is_user_authorized(source)
    asyncio.run(a._on_platform_reaction_add(payload))
    invoke.assert_called_once()


@pytest.mark.parametrize("thread", [False, True])
@pytest.mark.parametrize("allowed_role", [False, True])
def test_guild_reaction_role_grant_reaches_gateway(thread, allowed_role, monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "123")
    monkeypatch.setenv("DISCORD_GROUP_ALLOWED_USERS", "")
    channel = _DiscordThread() if thread else SimpleNamespace()
    channel.id = 555
    guild = SimpleNamespace(id=999, get_member=lambda _uid: None)
    channel.guild = guild
    a = _with_client(_adapter(), channel=channel)
    a._client.get_guild = lambda _gid: guild
    a._allowed_role_ids = {42}
    a._refresh_live_gates = lambda: None  # policy snapshot is synthetic; role logic stays real
    runner, invoke = _gateway_observer(a, monkeypatch)
    payload = _payload()
    payload.member = SimpleNamespace(
        bot=False, display_name="member", guild=guild,
        roles=[SimpleNamespace(id=42 if allowed_role else 43)],
    )
    asyncio.run(a._on_platform_reaction_add(payload))
    assert invoke.call_count == int(allowed_role), "gateway must admit only a verified role grant"
    parts = a._reaction_event_parts(payload)
    source = a._source_for_platform_event(**parts[1])
    assert source.chat_type == ("thread" if thread else "group")
    assert source.role_authorized is allowed_role
    assert runner._is_user_authorized(source) is allowed_role


def test_dm_reaction_does_not_mint_role_grant(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "123")
    a = _with_client(_adapter())
    # Even a member-shaped stand-in in a DM must not introduce a role grant.
    a._role_grants = lambda *args, **kwargs: True
    _, invoke = _gateway_observer(a, monkeypatch)
    payload = _payload(guild_id=None)
    parts = a._reaction_event_parts(payload)
    source = a._source_for_platform_event(**parts[1])
    assert source.role_authorized is False
    asyncio.run(a._on_platform_reaction_add(payload))
    invoke.assert_not_called()
