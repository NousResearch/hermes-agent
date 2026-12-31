"""Chunked local STT: pause cutting, incremental decode, live words, and the wiring."""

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


def wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition never held")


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

    def test_pending_audio_and_its_speech_flag_reset_at_a_chunk_boundary(self):
        cutter = local_stream.PauseCutter(min_chunk_s=2.0, max_chunk_s=15.0, min_pause_s=0.3)
        assert cutter.pending == b"" and cutter.pending_has_speech is False

        cutter.feed(tone(2.0))
        assert cutter.pending_has_speech is True
        assert len(cutter.pending) == len(tone(2.0))

        cutter.feed(silence(0.4))
        # The chunk closed at the 300 ms pause mark; the rest of the silence opens the next one.
        assert len(cutter.pending) == len(silence(0.1))
        assert cutter.pending_has_speech is False

    def test_pending_keeps_an_unaligned_tail_byte_for_the_next_preview(self):
        cutter = local_stream.PauseCutter()
        cutter.feed(b"\x01\x02\x03")
        assert cutter.pending == b"\x01\x02\x03"


class TestLocalChunkedSession:
    def _session(self, decode, **kwargs):
        pieces: list[bytes] = []
        partials: list[str] = []

        def recording_decode(pcm: bytes, prompt):
            pieces.append(pcm)
            return decode(pcm, prompt)

        kwargs.setdefault("cutter", local_stream.PauseCutter(min_chunk_s=2.0))
        kwargs.setdefault("preview_interval_s", None)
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
        wait_for(lambda: len(partials) >= 2)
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

    def test_live_words_come_from_the_open_chunk_before_it_commits(self):
        texts = iter(["partial words", "chunk one", "tail"])
        session, pieces, partials = self._session(
            lambda _pcm, _prompt: next(texts), preview_interval_s=10.0
        )
        session.start()

        # No pause yet: the pending chunk already produces live words.
        for frame in frames(tone(1.2)):
            session.push_audio(frame)
        wait_for(lambda: partials == ["partial words"])

        # A pause commits the chunk once, and the committed text replaces the preview.
        for frame in frames(tone(1.3) + silence(0.5)):
            session.push_audio(frame)
        wait_for(lambda: partials[-1] == "chunk one")

        for frame in frames(tone(1.5)):
            session.push_audio(frame)
        result = session.finalize(timeout=5)

        assert result["transcript"] == "chunk one tail"
        assert len(pieces) == 3  # one preview, one committed chunk, one tail

    def test_a_preview_never_becomes_part_of_the_final_transcript(self):
        texts = iter(["draft words", "real words"])
        session, _pieces, partials = self._session(
            lambda _pcm, _prompt: next(texts), preview_interval_s=10.0
        )
        session.start()
        for frame in frames(tone(1.2)):
            session.push_audio(frame)
        wait_for(lambda: partials == ["draft words"])

        result = session.finalize(timeout=5)

        assert result["transcript"] == "real words"
        assert "draft" not in result["transcript"]

    def test_silence_is_never_previewed_and_noise_tails_are_dropped(self):
        calls: list[bytes] = []
        partials: list[str] = []

        def decode(pcm: bytes, _prompt):
            calls.append(pcm)
            return "Hey there, the weather // //"

        session = local_stream.LocalChunkedSession(
            partials.append,
            decode=decode,
            cutter=local_stream.PauseCutter(min_chunk_s=2.0),
            preview_interval_s=10.0,
        ).start()
        for frame in frames(silence(1.5)):
            session.push_audio(frame)
        time.sleep(0.2)  # health: allow HX013 -- negative assertion: give the worker a beat to prove it does NOT decode silence
        assert calls == []  # Whisper turns silence into "You": nothing is decoded before speech

        for frame in frames(tone(1.2)):
            session.push_audio(frame)
        wait_for(lambda: partials == ["Hey there, the weather"])
        session.cancel()

    def test_a_failed_preview_keeps_the_committed_words(self):
        calls = {"n": 0}

        def decode(_pcm: bytes, _prompt):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return "kept words"

        session, _pieces, partials = self._session(decode, preview_interval_s=10.0)
        session.start()
        for frame in frames(tone(1.2)):
            session.push_audio(frame)
        wait_for(lambda: calls["n"] == 1)
        result = session.finalize(timeout=5)

        assert result["transcript"] == "kept words"
        assert partials[-1] == "kept words"


class TestStreamingWiring:
    def test_local_stream_is_on_by_default_when_faster_whisper_is_installed(self, monkeypatch):
        cfg = {"provider": "local", "local": {"model": "small"}}

        import speech.transcription.transcriber as tt

        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")
        monkeypatch.setattr(ts, "_streaming_stt_mode", lambda _voice=None: "auto")
        monkeypatch.setattr(local_stream, "local_streaming_available", lambda _cfg=None: True)

        assert ts.streaming_available(cfg) is True
        assert ts.streaming_available(cfg, purpose="conversation") is True

        monkeypatch.setattr(local_stream, "local_streaming_available", lambda _cfg=None: False)
        assert ts.streaming_available(cfg) is False

    def test_voice_streaming_stt_off_turns_local_stream_off(self, monkeypatch):
        import speech.transcription.transcriber as tt

        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")
        monkeypatch.setattr(ts, "_streaming_stt_mode", lambda _voice=None: "off")
        monkeypatch.setattr(local_stream, "local_streaming_available", lambda _cfg=None: True)

        assert ts.streaming_available({"provider": "local"}) is False

    def test_local_streaming_needs_only_faster_whisper(self, monkeypatch):
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        # No stt.local section is the default install: the default model decodes the same way.
        assert local_stream.local_streaming_available({"provider": "local"}) is True
        assert local_stream.local_streaming_available({"provider": "local", "local": {"model": "small"}}) is True
        # A malformed section is the one shape that means "not usable".
        assert local_stream.local_streaming_available({"local": "small"}) is False

    def test_open_streaming_session_opens_the_local_session(self, monkeypatch):
        opened: list = []
        monkeypatch.setattr(local_stream, "open_local_session", lambda _cb=None: opened.append(1) or "session")
        monkeypatch.setattr(ts, "_streaming_stt_mode", lambda _voice=None: "auto")

        import speech.transcription.transcriber as tt

        monkeypatch.setattr(tt, "_load_stt_config", lambda: {"provider": "local", "local": {"model": "small"}})
        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")

        assert ts.open_streaming_session(purpose="conversation") == "session"
        assert ts.open_streaming_session() == "session"
        assert opened == [1, 1]

    def test_off_refuses_to_open_the_local_session(self, monkeypatch):
        opened: list = []
        monkeypatch.setattr(local_stream, "open_local_session", lambda _cb=None: opened.append(1) or "session")
        monkeypatch.setattr(ts, "_streaming_stt_mode", lambda _voice=None: "off")

        import speech.transcription.transcriber as tt

        monkeypatch.setattr(tt, "_load_stt_config", lambda: {"provider": "local"})
        monkeypatch.setattr(tt, "_get_provider", lambda _cfg: "local")

        assert ts.open_streaming_session() is None
        assert opened == []
