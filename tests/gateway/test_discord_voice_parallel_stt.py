"""People talking at once in a Discord call do not wait for each other's transcription.

The listen loop awaited each utterance's speech-to-text inline: everybody else waited in line, and
while it waited no silence was noticed, so one person's next sentences ran together.
"""
from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.receiver import VoiceReceiver

_GUILD, _WAIT = 1, 20


class _Receiver:
    """Completes one utterance per poll, from users 1, 2, 3, ...; keeps listening afterwards."""

    def __init__(self, utterances: int) -> None:
        self._running, self._left = True, list(range(1, utterances + 1))
        self.all_heard = asyncio.Event()

    def check_silence(self) -> list[tuple[int, bytes]]:
        if not self._left:
            self.all_heard.set()
            return []
        user = self._left.pop(0)
        return [(user, str(user).encode())]

    def flush_pending(self) -> list[tuple[int, bytes]]:
        return []

    def stop(self) -> None:
        self._running = False


class _Engine:
    """Speech-to-text that answers a user's clip only once that user is released."""

    def __init__(self, users: int) -> None:
        self.started: list[int] = []
        self.release = {user: threading.Event() for user in range(1, users + 1)}

    def transcribe(self, path: str, **_kw: object) -> dict[str, object]:
        user = int(Path(path).read_bytes())
        self.started.append(user)
        assert self.release[user].wait(_WAIT)
        return {"success": True, "transcript": f"what broke on machine {user}"}


def _listening(utterances: int) -> tuple[DiscordAdapter, _Receiver, _Engine]:
    adapter, receiver = DiscordAdapter(PlatformConfig(enabled=True, token="fake")), _Receiver(utterances)
    adapter._voice_receivers[_GUILD] = cast(VoiceReceiver, receiver)
    adapter._voice_text_channels[_GUILD] = 700
    adapter._is_allowed_user = MagicMock(return_value=True)
    adapter._reset_voice_timeout = MagicMock()
    return adapter, receiver, _Engine(utterances)


def _speech_to_text(engine: _Engine):
    return (patch.object(VoiceReceiver, "pcm_to_wav", side_effect=lambda pcm, path: Path(path).write_bytes(pcm)),
            patch("speech.transcription.transcriber.transcribe_audio", side_effect=engine.transcribe))


@pytest.mark.asyncio
async def test_speakers_are_transcribed_together_and_answered_in_spoken_order() -> None:
    adapter, receiver, engine = _listening(3)
    delivered: list[int] = []
    everyone = asyncio.Event()

    async def callback(*, guild_id: int, user_id: int, transcript: str) -> None:
        delivered.append(user_id)
        if len(delivered) == 3:
            everyone.set()

    adapter._voice_input_callback = callback
    to_wav, transcribe = _speech_to_text(engine)
    with to_wav, transcribe:
        loop = asyncio.ensure_future(adapter._voice_listen_loop(_GUILD))
        try:
            # The first speaker's clip is still being transcribed; the others are heard and transcribed anyway.
            await asyncio.wait_for(receiver.all_heard.wait(), _WAIT)
            engine.release[3].set()
            engine.release[2].set()
            for _ in range(5):  # further polls: time for an answer to overtake the first speaker's
                receiver.all_heard.clear()
                await asyncio.wait_for(receiver.all_heard.wait(), _WAIT)
            engine.release[1].set()
            await asyncio.wait_for(everyone.wait(), _WAIT)
        finally:
            for event in engine.release.values():
                event.set()
            loop.cancel()
            await loop
    assert delivered == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_stuck_engine_holds_little_audio_and_leaving_drops_it() -> None:
    adapter, receiver, engine = _listening(20)
    adapter._voice_input_callback = callback = AsyncMock()
    before = asyncio.all_tasks()
    to_wav, transcribe = _speech_to_text(engine)
    with to_wav, transcribe:
        loop = adapter._voice_listen_tasks[_GUILD] = asyncio.ensure_future(adapter._voice_listen_loop(_GUILD))
        try:
            await asyncio.wait_for(receiver.all_heard.wait(), _WAIT)
            held = asyncio.all_tasks() - before - {loop}
            await adapter.leave_voice_channel(_GUILD)
            await asyncio.wait({loop, *held}, timeout=_WAIT)
        finally:
            for event in engine.release.values():
                event.set()
    assert len(engine.started) < len(held) < 20
    assert all(task.cancelled() for task in held)
    callback.assert_not_awaited()
