"""Joining a Discord voice channel warms the local STT model, so the first utterance starts hot.

Before this, nothing loaded the model until the first utterance needed transcribing, so the user's
first turn after ``/voice join`` waited on a cold load (and, on a fresh install, a download).
"""
from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice import stt_warmup


@pytest.mark.asyncio
async def test_warmup_runs_off_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    ran_on: list[int] = []

    def fake_warm() -> dict[str, object]:
        ran_on.append(threading.get_ident())
        return {"provider": "local", "warmed": True, "action": "loaded"}

    with patch.object(stt_warmup, "warm_stt_provider", side_effect=fake_warm):
        task = stt_warmup.start_stt_warmup()
        assert task in stt_warmup._pending
        assert await task == {"provider": "local", "warmed": True, "action": "loaded"}

    assert ran_on and ran_on[0] != loop_thread
    await asyncio.sleep(0)  # let the done callback run
    assert task not in stt_warmup._pending


@pytest.mark.asyncio
async def test_join_starts_the_warmup() -> None:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._client = MagicMock()
    channel = MagicMock(id=7)
    channel.guild.id = 42
    vc = MagicMock()
    vc.is_connected.return_value = True
    channel.connect = AsyncMock(return_value=vc)

    with patch("plugins.platforms.discord.adapter.DISCORD_AVAILABLE", True), \
         patch("plugins.platforms.discord.adapter.VoiceReceiver"), \
         patch.object(DiscordAdapter, "_voice_listen_loop", new=AsyncMock()), \
         patch("plugins.platforms.discord.adapter.start_stt_warmup") as warm:
        try:
            await adapter.join_voice_channel(channel, text_channel_id=99)
        finally:
            for task in adapter._voice_listen_tasks.values():
                task.cancel()
            adapter._cancel_voice_timeout(42)

    warm.assert_called_once_with()
