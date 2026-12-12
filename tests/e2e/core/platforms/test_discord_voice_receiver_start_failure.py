"""A Discord voice join whose speech receiver cannot start must not report success (#144130).

``join_voice_channel`` swallowed the receiver's start error and returned True, so ``/voice join``
said "Joined, listening" while nothing could hear the channel. A real discord.py ``VoiceClient``
whose voice session was never described (no transport key yet) makes the real ``VoiceReceiver``
fail to start; the join must leave and raise so the user sees why. ``tests/gateway`` cannot run
this (the Discord extra is outside the unit lane).
"""

from __future__ import annotations

import importlib
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import plugins.platforms.discord.adapter as discord_platform
from gateway.config import PlatformConfig


@pytest.mark.asyncio
async def test_join_whose_receiver_cannot_start_raises_and_leaves(monkeypatch: pytest.MonkeyPatch) -> None:
    # The parent E2E conftest installs SDK mocks: use the real messaging extra.
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "discord" or name.startswith("discord."):
                del sys.modules[name]
        discord = importlib.import_module("discord")
        monkeypatch.setattr(discord_platform, "discord", discord)
        monkeypatch.setattr(discord_platform, "DISCORD_AVAILABLE", True)
        channel = MagicMock(id=7)
        channel.guild.id = 42
        channel._get_voice_client_key.return_value = (42, "guild_id")
        vc = discord.VoiceClient(discord.Client(intents=discord.Intents.none()), channel)
        vc._connection.timeout = 0.1  # no Discord gateway here to confirm the leave; don't wait 30 s
        channel.connect = AsyncMock(return_value=vc)
        adapter = discord_platform.DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
        adapter._client = MagicMock()

        with pytest.raises(TypeError):
            await adapter.join_voice_channel(channel, text_channel_id=99)

        # Nothing of the failed join stays behind for a later join or status read to trust.
        assert 42 not in adapter._voice_clients and 42 not in adapter._voice_receivers
        assert 42 not in adapter._voice_text_channels and 42 not in adapter._voice_timeout_tasks
