"""Talking for minutes without a pause does not count as an inactive Discord call.

Only a finished utterance restarted the inactivity timer, and 1.5 s of silence finishes one, so the
bot left in the middle of a speech longer than the timeout.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.receiver import VoiceReceiver

_GUILD, _SSRC, _ALLOWED, _STRANGER, _MUSIC_BOT, _WAIT = 1, 7, 42, 43, 44, 20


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker,stays", [(_ALLOWED, True), (_STRANGER, False), (_MUSIC_BOT, False), (None, False)],
                         ids=["allowed", "not-allowed", "allowed-bot", "unknown-noise"])
async def test_unfinished_speech_of_an_allowed_user_restarts_the_inactivity_timer(
    speaker: int | None, stays: bool,
) -> None:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._is_allowed_user = MagicMock(side_effect=lambda user_id, **_kw: user_id in {str(_ALLOWED), str(_MUSIC_BOT)})
    guild = MagicMock()
    guild.get_member = lambda uid: MagicMock(bot=True) if uid == _MUSIC_BOT else None  # a person may be uncached
    adapter._client = MagicMock()
    adapter._client.get_guild.return_value = guild
    receiver = adapter._voice_receivers[_GUILD] = VoiceReceiver(MagicMock())
    receiver._running = True
    if speaker:
        receiver._ssrc_to_user[_SSRC] = speaker
    polled = asyncio.Event()
    adapter._KEEPALIVE_INTERVAL = 0  # one keepalive per round of the loop
    adapter._voice_clients[_GUILD] = MagicMock()
    adapter._voice_clients[_GUILD]._connection.send_packet = lambda _packet: polled.set()
    adapter._reset_voice_timeout(_GUILD)
    timer = adapter._voice_timeout_tasks[_GUILD]
    # Speech that never pauses: the newest packet is always from just now.
    receiver._buffers[_SSRC].extend(b"\x01\x00" * 48000 * 2)
    receiver._last_packet_time[_SSRC] = time.monotonic() + 3600

    loop = asyncio.ensure_future(adapter._voice_listen_loop(_GUILD))
    try:
        for _ in range(3):
            polled.clear()
            await asyncio.wait_for(polled.wait(), _WAIT)
        assert (adapter._voice_timeout_tasks[_GUILD] is not timer) == stays
    finally:
        loop.cancel()
        adapter._cancel_voice_timeout(_GUILD)
        await loop
