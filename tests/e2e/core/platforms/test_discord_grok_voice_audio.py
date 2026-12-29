"""Grok Voice audio through a real Discord voice mixer: the voice's 24 kHz speech plays out of
``VoiceMixer.read()`` (what discord.py's sender pulls every 20 ms) and a barge-in clear silences
it at once; two people talking at once reach the voice as one 16 kHz stream. Real discord.py and
numpy; ``tests/gateway`` cannot run this (the Discord extra is outside the unit lane)."""

from __future__ import annotations

import math
import struct

import pytest

pytest.importorskip("discord")
np = pytest.importorskip("numpy")

from plugins.platforms.discord.voice.grok_audio import DiscordMicBridge, MixerPlayoutSink
from plugins.platforms.discord.voice.grok_voice import DiscordVoiceCallTransport
from plugins.platforms.discord.voice_mixer import SILENCE_FRAME, VoiceMixer


def _tone(rate: int, seconds: float, channels: int = 1, amp: int = 8000) -> bytes:
    samples = (int(amp * math.sin(2 * math.pi * 440 * i / rate)) for i in range(int(rate * seconds)))
    return b"".join(struct.pack("<" + "h" * channels, *([s] * channels)) for s in samples)


def test_voice_speech_plays_through_the_mixer_and_a_barge_in_silences_it():
    mixer = VoiceMixer()
    sink = MixerPlayoutSink(lambda: mixer)
    sink.write(_tone(24000, 0.2))
    assert sink.pending()
    frame = mixer.read()
    assert frame != SILENCE_FRAME and np.abs(np.frombuffer(frame, dtype=np.int16)).max() > 1000

    sink.clear()
    assert not sink.pending()
    assert mixer.read() == SILENCE_FRAME


@pytest.mark.parametrize("rate", [16000, 24000])
def test_two_speakers_reach_the_voice_as_one_mono_stream(rate):
    frames: list[bytes] = []
    bridge = DiscordMicBridge(frames.append, input_rate=rate)
    window = 0.1
    bridge.feed([_tone(48000, window, channels=2), _tone(48000, window, channels=2, amp=4000)])
    pcm = b"".join(frames)
    assert len(pcm) == int(rate * window) * 2
    assert np.abs(np.frombuffer(pcm, dtype=np.int16)).max() > 8000  # summed, not concatenated


class _Receiver:
    def __init__(self):
        self.pending: list[tuple[int, bytes]] = []

    def drain_pending(self):
        out, self.pending = self.pending, []
        return out


class _Adapter:
    _client = None
    _voice_sources = {7: {"user_id": "555"}}

    def _is_allowed_user(self, user_id, guild=None, is_dm=False):
        return True


def test_the_utterance_speaker_is_who_spoke_most_since_it_started():
    """Alice's long turn is over; in Bob's utterance Bob outweighs Alice's short overlap."""
    transport = DiscordVoiceCallTransport(_Adapter())
    transport.open_mic(7, lambda frame: None)
    receiver = _Receiver()
    alice, bob = _tone(48000, 0.5, channels=2), _tone(48000, 0.2, channels=2)
    receiver.pending = [(1001, alice)]
    transport.feed(7, receiver)
    assert transport.utterance_speaker(7) == 1001

    transport.utterance_started(7)  # Bob starts; Alice's earlier audio no longer counts
    for _ in range(3):
        receiver.pending = [(2002, bob)]
        transport.feed(7, receiver)
    receiver.pending = [(1001, _tone(48000, 0.1, channels=2))]
    transport.feed(7, receiver)
    assert transport.utterance_speaker(7) == 2002

    transport.forget(7)
    assert transport.utterance_speaker(7) == 555  # nothing heard: whoever ran /voice join
