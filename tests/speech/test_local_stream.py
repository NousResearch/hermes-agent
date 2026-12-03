"""Chunked local STT: pause cutting, incremental decode, and the streaming wiring."""

from __future__ import annotations

import math
import struct
import time

import pytest

from speech.transcription import local_stream, streaming as ts

RATE = 16000
FRAME_MS = local_stream.FRAME_MS


def tone(seconds: float, level: int = 3000, phase_hz: float = 180.0) -> bytes:
    """Deterministic 'speech': a sine at `level` peak amplitude."""
    count = int(seconds * RATE)
    out = bytearray()
    for index in range(count):
        value = int(level * math.sin(2 * math.pi * phase_hz * index / RATE))
        out += struct.pack("<h", value)
    return bytes(out)


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * RATE)


def frames(pcm: bytes, size: int = local_stream.FRAME_BYTES) -> list[bytes]:
    return [pcm[i : i + size] for i in range(0, len(pcm) - size + 1, size)]


class TestPauseCutter:
    def test_cuts_at_a_pause_once_the_chunk_is_long_enough(self):
        cutter = local_stream.PauseCutter(min_chunk_s=2.0, max_chunk_s=15.0, min_pause_s=0.3)
        audio = tone(3.0) + silence(0.5) + tone(1.0)

        completed = []
        for frame in frames(audio):
            completed.extend(cutter.feed(frame))

        assert len(completed) == 1
        assert abs(len(completed[0]) / 2 / RATE - 3.3) < 0.1  # speech plus the pause
        assert abs(len(cutter.flush()) / 2 / RATE - 1.2) < 0.1  # the rest of the pause, then speech

    def test_does_not_cut_before_the_floor(self):
        cutter = local_stream.PauseCutter(min_chunk_s=4.0, max_chunk_s=15.0, min_pause_s=0.3)
        audio = tone(1.0) + silence(0.5) + tone(0.5)

        completed = []
        for frame in frames(audio):
            completed.extend(cutter.feed(frame))

        assert completed == []
        assert abs(len(cutter.flush()) / 2 / RATE - 2.0) < 0.1

    def test_ceiling_cuts_continuous_speech_and_keeps_the_rest(self):
        cutter = local_stream.PauseCutter(min_chunk_s=4.0, max_chunk_s=5.0, min_pause_s=0.3)
        audio = tone(9.0)

        completed = []
        for frame in frames(audio):
            completed.extend(cutter.feed(frame))

        # A uniform tone has no quiet frame to prefer, so the cut lands somewhere in the
        # allowed tail window; what matters is the ceiling holds and no audio is lost.
        assert completed
        assert all(len(chunk) / 2 / RATE <= 5.05 for chunk in completed)
        total = sum(len(chunk) for chunk in completed) + len(cutter.flush())
        assert abs(total / 2 / RATE - 9.0) < 0.1

    def test_a_quiet_microphone_still_reads_its_own_pauses(self):
        # Peak-relative threshold: 400 RMS is quiet in absolute terms but it is this
        # take's speech, and its zeros are still its pauses.
        cutter = local_stream.PauseCutter(min_chunk_s=2.0, max_chunk_s=15.0, min_pause_s=0.3)
        audio = tone(3.0, level=400) + silence(0.5) + tone(1.0, level=400)

        completed = []
        for frame in frames(audio):
            completed.extend(cutter.feed(frame))

        assert len(completed) == 1

    def test_a_partial_frame_is_carried_until_it_can_be_measured(self):
        cutter = local_stream.PauseCutter(min_chunk_s=2.0, max_chunk_s=15.0, min_pause_s=0.3)
        audio = tone(3.0) + silence(0.5)

        completed = []
        for index in range(0, len(audio), 1000):  # deliberately not frame-aligned
            completed.extend(cutter.feed(audio[index : index + 1000]))

        assert len(completed) == 1


class TestLocalChunkedSession:
    def _session(self, decode, **kwargs):
        pieces: list[bytes] = []
        partials: list[str] = []

        def recording_decode(pcm: bytes, prompt):
            pieces.append(pcm)
            return decode(pcm, prompt)

        kwargs.setdefault("cutter", local_stream.PauseCutter(min_chunk_s=2.0))
        session = local_stream.LocalChunkedSession(
            on_partial=partials.append, decode=recording_decode, **kwargs
        )
        return session, pieces, partials

    def test_decodes_each_chunk_while_audio_arrives_and_only_the_tail_at_the_end(self):
        spoken: list[str] = []

        def decode(_pcm: bytes, _prompt):
            spoken.append(f"part{len(spoken) + 1}")
            return spoken[-1]

        session, pieces, partials = self._session(decode)
        session.start()

        # Two pauses: two chunks decode during the take, the tail at finalize.
        for frame in frames(tone(3.0) + silence(0.5) + tone(3.0) + silence(0.5) + tone(1.5)):
            session.push_audio(frame)

        # Not finalized yet: the completed chunks are already transcribed.
        for _ in range(200):
            if len(partials) >= 2:
                break
            time.sleep(0.01)
        assert len(partials) == 2
        assert partials[-1] == "part1 part2"

        result = session.finalize(timeout=5)

        assert result["success"] is True
        assert result["provider"] == "local"
        assert result["transcript"] == "part1 part2 part3"
        assert len(pieces) == 3

    def test_the_configured_prompt_reaches_every_chunk(self):
        prompts: list[str | None] = []

        def decode(_pcm: bytes, prompt):
            prompts.append(prompt)
            return f"words {len(prompts)}"

        session, _pieces, _partials = self._session(decode, prompt="Glossary: Tvinnereim, LaCanne")
        session.start()
        for frame in frames(tone(3.0) + silence(0.5) + tone(1.5)):
            session.push_audio(frame)
        session.finalize(timeout=5)

        assert len(prompts) == 2
        assert all(prompt == "Glossary: Tvinnereim, LaCanne" for prompt in prompts)

    def test_a_failed_chunk_does_not_lose_the_take(self):
        calls = {"n": 0}

        def decode(_pcm: bytes, _prompt):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return "kept"

        session, _pieces, _partials = self._session(decode)
        session.start()
        for frame in frames(tone(3.0) + silence(0.5) + tone(1.5)):
            session.push_audio(frame)

        result = session.finalize(timeout=5)

        assert result["success"] is True
        assert result["transcript"] == "kept"
        assert calls["n"] == 2

    def test_drops_a_silence_hallucination_at_a_chunk_boundary(self):
        texts = iter(["Thank you.", "the actual words"])

        session, _pieces, _partials = self._session(
            lambda _pcm, _prompt: next(texts),
            hallucination_filter=lambda text: text.strip().lower().rstrip(".") == "thank you",
        )
        session.start()
        for frame in frames(tone(3.0) + silence(0.5) + tone(1.5)):
            session.push_audio(frame)

        result = session.finalize(timeout=5)

        assert result["transcript"] == "the actual words"

    def test_cancel_ends_the_session_without_a_transcript(self):
        session, _pieces, _partials = self._session(lambda _pcm, _prompt: "words")
        session.start()
        session.push_audio(tone(1.0))
        session.cancel()

        assert session.finalize(timeout=2)["success"] is False


class TestStreamingWiring:
    def test_local_provider_advertises_streaming_only_with_faster_whisper(self, monkeypatch):
        cfg = {"streaming": True, "provider": "local", "local": {"model": "small"}}

        import speech.transcription.transcriber as tt

        # Pin the provider: without a real config.yaml, `stt.provider: local` counts as unset and
        # autodetect falls through to whatever cloud key this host happens to hold.
        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")
        monkeypatch.setattr(ts, "streaming_enabled", lambda *_args, **_kwargs: True)
        monkeypatch.setattr(local_stream, "local_streaming_available", lambda _cfg=None: True)
        assert ts.streaming_available(cfg) is True

        monkeypatch.setattr(local_stream, "local_streaming_available", lambda _cfg=None: False)
        assert ts.streaming_available(cfg) is False

    def test_local_streaming_needs_only_faster_whisper(self, monkeypatch):
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        # No stt.local section is the default install: the default model decodes the same way.
        assert local_stream.local_streaming_available({"provider": "local"}) is True
        assert local_stream.local_streaming_available({"provider": "local", "local": {"model": "small"}}) is True
        # A malformed section is the one shape that means "not usable".
        assert local_stream.local_streaming_available({"local": "small"}) is False

    def test_streaming_stays_opt_in_for_local(self, monkeypatch):
        opened: list = []
        monkeypatch.setattr(ts, "streaming_enabled", lambda *_args, **_kwargs: False)
        monkeypatch.setattr(local_stream, "open_local_session", lambda _cb=None: opened.append(1))

        import speech.transcription.transcriber as tt

        monkeypatch.setattr(tt, "_load_stt_config", lambda: {"provider": "local", "local": {"model": "small"}})
        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")

        assert ts.open_streaming_session() is None
        assert ts.open_streaming_session(purpose="conversation") is None
        assert opened == []

    def test_voice_chat_streams_local_without_the_dictation_flag(self, monkeypatch):
        opened: list = []
        monkeypatch.setattr(local_stream, "open_local_session", lambda _cb=None: opened.append(1) or "session")
        # The default voice.streaming_stt: auto streams conversation and leaves dictation alone.
        monkeypatch.setattr(ts, "_streaming_stt_mode", lambda _voice=None: "auto")

        import speech.transcription.transcriber as tt

        monkeypatch.setattr(tt, "_load_stt_config", lambda: {"provider": "local"})
        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")

        assert ts.open_streaming_session() is None
        assert opened == []
        assert ts.open_streaming_session(purpose="conversation") == "session"
