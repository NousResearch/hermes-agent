"""Threads Hermes opens keep the parent channel's auto-archive default unless the user picks a duration.

Regression for the hardcoded ``auto_archive_duration=1440`` on auto-threads, handoff threads and ``/thread``.
discord.py, not Discord's API, fills an omitted duration from its cached channel, so a real client
connected to the stand-in server is what proves the value on the wire.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

import plugins.platforms.discord.adapter as discord_platform
from gateway.config import PlatformConfig
from tests.fakes.platforms.discord_standin import DiscordStandin
from tests.waiting import async_wait_until

CHANNEL_ID = "1300000000000000001"
USER_ID = "200000000000000111"
TEXT, FORUM = 0, 15
REFUSED = {"message": "Missing Permissions", "code": 50013}


@pytest_asyncio.fixture
async def rig(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> AsyncIterator[SimpleNamespace]:
    """``(channel type, channel default or None)`` -> adapter on a real discord.py client, ready on the stand-in."""
    channel_type, channel_default = request.param
    standin = DiscordStandin()
    channel = standin.add_text_channel(CHANNEL_ID, "general")
    channel["type"] = channel_type
    if channel_default is not None:
        channel["default_auto_archive_duration"] = channel_default
    standin.start()
    # The parent E2E conftest installs SDK mocks. Require the real messaging
    # extra here: an absent dependency must fail the owning CI lane, never skip.
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "discord" or name.startswith("discord."):
                del sys.modules[name]
        discord: Any = importlib.import_module("discord")
        yarl = importlib.import_module("yarl")
        monkeypatch.setattr(discord.http.Route, "BASE", standin.api_base)
        monkeypatch.setattr(discord.gateway.DiscordWebSocket, "DEFAULT_GATEWAY", yarl.URL(standin.gateway_url))
        monkeypatch.setattr(discord_platform, "discord", discord)
        monkeypatch.setattr(discord_platform, "DISCORD_AVAILABLE", True)
        client = discord.Client(intents=discord.Intents.default())
        messages: asyncio.Queue[Any] = asyncio.Queue()

        @client.event
        async def on_message(message: Any) -> None:
            messages.put_nowait(message)

        adapter = discord_platform.DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
        adapter._client = client
        await client.login(standin.token)
        running = asyncio.create_task(client.connect())
        try:
            # Not wait_until_ready(): it idles 2 s for further guilds after the only one is cached.
            await async_wait_until(lambda: client.get_channel(int(CHANNEL_ID)) is not None, timeout=30)
            yield SimpleNamespace(standin=standin, adapter=adapter, messages=messages, discord=discord)
        finally:
            await client.close()
            await asyncio.gather(running, return_exceptions=True)
            standin.stop()


def _requested_durations(standin: DiscordStandin) -> list[Any]:
    """Duration in each accepted create-thread request, as sent (the stand-in fills in nothing here)."""
    return [call.params.get("auto_archive_duration")
            for call in standin.calls_of("start_thread_from_message", "start_thread") if not call.faulted]


@pytest.mark.asyncio
@pytest.mark.parametrize("direct_refused", [False, True], ids=["direct", "seed-message"])
@pytest.mark.parametrize(("rig", "expected"), [((TEXT, 10080), 10080), ((TEXT, None), 1440)],
                         ids=["channel-7d", "channel-unset"], indirect=["rig"])
async def test_auto_thread_follows_channel_default(rig: SimpleNamespace, expected: int, direct_refused: bool) -> None:
    if direct_refused:
        rig.standin.fail("start_thread_from_message", REFUSED, status=403)
    await asyncio.to_thread(rig.standin.inbound_message, CHANNEL_ID, USER_ID, "deploy the fix")
    message = await asyncio.wait_for(rig.messages.get(), 30)

    assert await rig.adapter._auto_create_thread(message) is not None
    assert _requested_durations(rig.standin) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize(("rig", "direct_refused", "expected"), [
    ((TEXT, 10080), False, 10080), ((TEXT, 10080), True, 10080), ((TEXT, None), False, 1440),
], ids=["channel-7d-direct", "channel-7d-seed-message", "channel-unset"], indirect=["rig"])
async def test_handoff_thread_follows_channel_default(
    rig: SimpleNamespace, direct_refused: bool, expected: int,
) -> None:
    if direct_refused:
        rig.standin.fail("start_thread", REFUSED, status=403)

    assert await rig.adapter.create_handoff_thread(CHANNEL_ID, "nightly brief") is not None
    assert _requested_durations(rig.standin) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("direct_refused", [False, True], ids=["direct", "seed-message"])
@pytest.mark.parametrize(("rig", "chosen", "expected"), [
    ((TEXT, 10080), {}, 10080), ((TEXT, None), {}, 1440), ((TEXT, 10080), {"auto_archive_duration": 60}, 60),
], ids=["omitted-channel-7d", "omitted-channel-unset", "chosen-60"], indirect=["rig"])
async def test_thread_command_follows_channel_default_unless_chosen(
    rig: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, chosen: dict[str, int], expected: int, direct_refused: bool,
) -> None:
    if direct_refused:
        rig.standin.fail("start_thread", REFUSED, status=403)
    monkeypatch.setattr(rig.adapter, "_check_slash_authorization", AsyncMock(return_value=True))
    client = rig.adapter._client
    tree = rig.discord.app_commands.CommandTree(client)
    rig.adapter._register_thread_slash(tree, "thread", "Create a thread")
    interaction = SimpleNamespace(
        channel=client.get_channel(int(CHANNEL_ID)), channel_id=int(CHANNEL_ID),
        user=SimpleNamespace(display_name="Alice", id=int(USER_ID)),
        response=SimpleNamespace(defer=AsyncMock()), followup=SimpleNamespace(send=AsyncMock()),
    )

    await tree.get_command("thread").callback(interaction, name="Planning", **chosen)

    assert _requested_durations(rig.standin) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("rig", [(FORUM, 10080)], ids=["forum-7d"], indirect=True)
async def test_forum_handoff_request_carries_channel_default(rig: SimpleNamespace) -> None:
    """Request only: a handoff into a forum has no starter message, so the post itself is out of scope here."""
    await rig.adapter.create_handoff_thread(CHANNEL_ID, "nightly brief")
    assert _requested_durations(rig.standin) == [10080]
