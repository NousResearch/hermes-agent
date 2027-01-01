"""People talking at once in a Discord call do not wait for each other's transcription.

The listen loop awaited each utterance's speech-to-text inline: everybody else waited in line, and
while it waited no silence was noticed, so one person's next sentences ran together.
"""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.receiver import VoiceReceiver

_GUILD, _WAIT = 1, 20


class _Receiver(VoiceReceiver):
    """Completes one utterance per poll, from users 1, 2, 3, ...; keeps listening afterwards."""

    def __init__(self, utterances: int) -> None:
        super().__init__(MagicMock())
        self._running, self._left = True, list(range(1, utterances + 1))
        self.all_heard = asyncio.Event()

    def check_silence(self) -> list[tuple[int, bytes]]:
        if not self._left:
            self.all_heard.set()
            return []
        user = self._left.pop(0)
        return [(user, str(user).encode())]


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
    adapter._voice_receivers[_GUILD] = receiver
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


_SENTENCE = 48000 * 2 * 2  # bytes: one second as Discord delivers it


@pytest.mark.asyncio
@pytest.mark.parametrize("leaves", [False, True])
async def test_speech_behind_a_stuck_engine_waits_in_the_receiver(leaves: bool) -> None:
    """At the limit no more speech is taken over; what is said meanwhile arrives later, in one piece."""
    limit = DiscordAdapter._VOICE_INPUT_MAX_PENDING
    talker = limit + 1
    adapter, engine, answer = _listening(0)[0], [], threading.Event()
    receiver = adapter._voice_receivers[_GUILD] = VoiceReceiver(MagicMock())
    receiver._running = True
    receiver._ssrc_to_user = {user: user for user in range(1, talker + 1)}
    polled, all_arrived, arrived = asyncio.Event(), asyncio.Event(), []
    adapter._KEEPALIVE_INTERVAL = 0  # one keepalive per round of the loop
    adapter._voice_clients[_GUILD] = MagicMock(disconnect=AsyncMock())
    adapter._voice_clients[_GUILD]._connection.send_packet = lambda _packet: polled.set()

    def say(user: int) -> None:
        with receiver._lock:
            receiver._buffers[user].extend(bytes([user]) * _SENTENCE)
            receiver._last_packet_time[user] = time.monotonic() - receiver.SILENCE_THRESHOLD

    async def rounds(count: int) -> None:
        for _ in range(count):
            polled.clear()
            await asyncio.wait_for(polled.wait(), _WAIT)

    def transcribe(path: str, **_kw: object) -> dict[str, object]:
        speech = Path(path).read_bytes()
        engine.append(speech[0])
        assert answer.wait(_WAIT)
        return {"success": True, "transcript": f"{len(speech) // _SENTENCE} sentences"}

    async def callback(*, guild_id: int, user_id: int, transcript: str) -> None:
        arrived.append((user_id, transcript))
        if user_id == talker:
            all_arrived.set()

    adapter._voice_input_callback = callback
    before = asyncio.all_tasks()
    with patch.object(VoiceReceiver, "pcm_to_wav", side_effect=lambda pcm, path: Path(path).write_bytes(pcm)), \
         patch("speech.transcription.transcriber.transcribe_audio", side_effect=transcribe):
        loop = adapter._voice_listen_tasks[_GUILD] = asyncio.ensure_future(adapter._voice_listen_loop(_GUILD))
        try:
            for user in range(1, limit + 1):
                say(user)
                await rounds(2)
            held = asyncio.all_tasks() - before - {loop}
            adapter._reset_voice_timeout.reset_mock()
            for _ in range(3):
                say(talker)
                await rounds(2)
            assert asyncio.all_tasks() - before - {loop} == held and len(held) == limit
            assert 1 < len(engine) < limit
            adapter._reset_voice_timeout.assert_called()  # a full queue is not an inactive channel
            if leaves:
                leaving = asyncio.ensure_future(adapter.leave_voice_channel(_GUILD))
                await asyncio.wait({loop, *held}, timeout=_WAIT)
                answer.set()
                await asyncio.wait_for(leaving, _WAIT)
                assert all(task.cancelled() for task in held)
            answer.set()
            await asyncio.wait_for(all_arrived.wait(), _WAIT)
        finally:
            answer.set()
            loop.cancel()
            await loop
    assert arrived == [(user, "1 sentences") for user in ([] if leaves else range(1, limit + 1))] + [(talker, "3 sentences")]
