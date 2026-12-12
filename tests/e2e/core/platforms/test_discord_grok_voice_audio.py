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


def test_two_speakers_reach_the_voice_as_one_16k_mono_stream():
    frames: list[bytes] = []
    bridge = DiscordMicBridge(frames.append)
    window = 0.1
    bridge.feed([_tone(48000, window, channels=2), _tone(48000, window, channels=2, amp=4000)])
    pcm = b"".join(frames)
    assert len(pcm) == int(16000 * window) * 2  # one window of 16 kHz mono int16, not two
    assert np.abs(np.frombuffer(pcm, dtype=np.int16)).max() > 8000  # summed, not concatenated
