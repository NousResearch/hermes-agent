"""Incremental (delta-level) streaming TTS for plugin providers (#174036).

A provider that sets ``supports_streaming = True`` is driven through
``open_session() -> feed(delta)* -> flush() -> close_session()`` instead of the
per-sentence ``stream(text)`` path, and its PCM is drained by a background
thread into the existing playback pipeline. No audio is played and no network is
touched: playback goes through a fake ``play_audio_file`` and the provider is a
fake registered through the real resolver seam.
"""

import queue
import threading
import wave
from unittest.mock import patch

import pytest

import speech.synthesis.streaming as ts


def _drain_queue(deltas):
    q = queue.Queue()
    for delta in deltas:
        q.put(delta)
    q.put(None)
    return q


class _FakeIncremental(ts.StreamingTTSProvider):
    """Minimal incremental provider: one 240-frame (10 ms) chunk per feed()."""

    sample_rate = 24000
    supports_streaming = True

    def __init__(self, *, flush_signals_done=True):
        super().__init__({}, {})
        self.calls = []
        self._audio = queue.Queue()
        self._flush_signals_done = flush_signals_done
        self.fed = threading.Event()
        self._chunk = b"\x01\x00" * 240

    @staticmethod
    def available():
        return True

    def stream(self, text):
        raise NotImplementedError("incremental-only streamer")

    def open_session(self):
        self.calls.append("open")
        self.session_done.clear()

    def feed(self, text_delta):
        self.calls.append(("feed", text_delta))
        self._audio.put(self._chunk)
        self.fed.set()

    def iter_audio(self, timeout=0.0):
        if timeout:
            try:
                yield self._audio.get(timeout=timeout)
            except queue.Empty:
                return
        while True:
            try:
                yield self._audio.get_nowait()
            except queue.Empty:
                return

    def flush(self):
        self.calls.append("flush")
        if self._flush_signals_done:
            self.session_done.set()

    def close_session(self):
        self.calls.append("close")


@pytest.fixture
def fake_tempfile_playback(monkeypatch):
    """Route playback through the tempfile/WAV path and record frames played."""
    from speech.synthesis import speaker as sp

    played_frames = []

    def _fake_play(path):
        with wave.open(path, "rb") as wf:
            played_frames.append(wf.getnframes())

    monkeypatch.setattr(sp._StreamerPlayback, "_device_usable", lambda self: False)
    monkeypatch.setattr("speech.voice.mode.play_audio_file", _fake_play)
    return played_frames


def test_incremental_streamer_drives_open_feed_flush_close_and_done_after_playback(
    fake_tempfile_playback, monkeypatch,
):
    from speech.synthesis import speaker as sp

    streamer = _FakeIncremental()
    play_started = threading.Event()
    release_play = threading.Event()
    played_frames = fake_tempfile_playback

    def _blocking_play(path):
        with wave.open(path, "rb") as wf:
            played_frames.append(wf.getnframes())
        play_started.set()
        assert release_play.wait(timeout=10.0)

    monkeypatch.setattr("speech.voice.mode.play_audio_file", _blocking_play)

    deltas = ["The compass ", "holds steady ", "when the ", "stars get loud."]
    q = _drain_queue(deltas)
    stop, done = threading.Event(), threading.Event()

    with patch("speech.synthesis.streaming.resolve_streaming_provider", return_value=streamer):
        worker = threading.Thread(
            target=sp.stream_tts_to_speaker, args=(q, stop, done), daemon=True)
        worker.start()
        assert play_started.wait(timeout=10.0), "PCM never reached playback"
        assert not done.is_set(), "tts_done_event fired before playback drained"
        release_play.set()
        worker.join(timeout=10.0)
    assert not worker.is_alive()

    kinds = [c[0] if isinstance(c, tuple) else c for c in streamer.calls]
    feeds = [c[1] for c in streamer.calls if isinstance(c, tuple)]
    assert kinds == ["open"] + ["feed"] * 5 + ["flush", "close"], kinds
    # The incremental projection keeps the delta boundaries intact: words that
    # were split across deltas are joined by the whitespace the old per-delta
    # normalizer stripped, and the held tail goes out before flush().
    assert "".join(feeds) == "The compass holds steady when the stars get loud.", feeds
    assert played_frames == [len(feeds) * 240], played_frames
    assert done.is_set()


def test_incremental_contract_lives_on_abc_and_resolution_keeps_the_opt_in_flag(monkeypatch):
    class _Incremental(ts.StreamingTTSProvider):
        supports_streaming = True

        @staticmethod
        def available():
            return True

        def stream(self, text):
            yield b"\x00\x00"

    class _SentenceOnly(ts.StreamingTTSProvider):
        @staticmethod
        def available():
            return True

        def stream(self, text):
            yield b"\x00\x00"

    monkeypatch.setitem(ts._REGISTRY, "fake-incremental", _Incremental)
    monkeypatch.setitem(ts._REGISTRY, "fake-sentence-only", _SentenceOnly)

    resolved = ts.resolve_streaming_provider({"provider": "fake-incremental"})
    assert isinstance(resolved, _Incremental)
    assert resolved.supports_streaming is True

    plain = ts.resolve_streaming_provider({"provider": "fake-sentence-only"})
    assert isinstance(plain, _SentenceOnly)
    assert plain.supports_streaming is False

    # A provider that opts in without implementing the session methods must
    # fail loudly on the ABC rather than spin a drain loop.
    bare = _SentenceOnly({}, {})
    for method, kwargs in (
        ("open_session", {}),
        ("feed", {"text_delta": "x"}),
        ("flush", {}),
        ("close_session", {}),
    ):
        with pytest.raises(NotImplementedError):
            getattr(bare, method)(**kwargs)
    with pytest.raises(NotImplementedError):
        list(bare.iter_audio(timeout=0.0))
    assert isinstance(bare.session_done, threading.Event)


@pytest.mark.parametrize("mode", ["open-fails", "not-opted-in"])
def test_sentence_path_runs_when_open_session_fails_or_provider_did_not_opt_in(
    mode, fake_tempfile_playback,
):
    from speech.synthesis import speaker as sp

    streamed = []
    open_attempts = []

    class _SentenceStreamer(ts.StreamingTTSProvider):
        sample_rate = 24000
        supports_streaming = mode == "open-fails"

        @staticmethod
        def available():
            return True

        def open_session(self):
            open_attempts.append(True)
            if mode == "open-fails":
                raise RuntimeError("provider handshake refused")
            raise AssertionError("open_session must not run for a non-incremental provider")

        def stream(self, text):
            streamed.append(text)
            yield b"\x02\x00" * 100

    streamer = _SentenceStreamer({}, {})
    q = _drain_queue(["A complete sentence long enough to be spoken. "])
    stop, done = threading.Event(), threading.Event()

    with patch("speech.synthesis.streaming.resolve_streaming_provider", return_value=streamer):
        sp.stream_tts_to_speaker(q, stop, done)

    assert open_attempts == ([True] if mode == "open-fails" else []), open_attempts
    assert streamed == ["A complete sentence long enough to be spoken."], streamed
    assert fake_tempfile_playback == [100]
    assert done.is_set()


def test_incremental_barge_in_aborts_without_waiting_for_provider_flush(
    fake_tempfile_playback,
):
    from speech.synthesis import speaker as sp

    # flush() never sets session_done: a barge-in must not sit in the 30 s wait.
    streamer = _FakeIncremental(flush_signals_done=False)
    text_q = queue.Queue()
    text_q.put("First delta that has not reached a sentence boundary ")
    stop, done = threading.Event(), threading.Event()

    with patch("speech.synthesis.streaming.resolve_streaming_provider", return_value=streamer):
        worker = threading.Thread(
            target=sp.stream_tts_to_speaker, args=(text_q, stop, done), daemon=True)
        worker.start()
        assert streamer.fed.wait(timeout=10.0)
        stop.set()
        worker.join(timeout=5.0)
    assert not worker.is_alive(), "barge-in did not abort the incremental pipeline"
    assert streamer.calls[0] == "open"
    assert streamer.calls[-1] == "close"
    assert done.is_set()


# The deltas a provider sees must concatenate to the complete-text projection.
# These are the boundary-fidelity controls from the review: a per-delta
# normalizer loses the joining whitespace, half-open Markdown and lookarounds.
_SPLIT_FIDELITY_CASES = [
    ["Good morning."],
    ["Good ", "morning."],
    ["Good", " morning."],
    ["Good", " ", "morning."],
    ["Act", "ive."],
    ["**Bright", " day**."],
    ["12", "% today."],
]


@pytest.mark.parametrize("chunks", _SPLIT_FIDELITY_CASES)
def test_incremental_projection_matches_complete_text_across_delta_splits(
    chunks, fake_tempfile_playback,
):
    from speech.synthesis import speaker as sp
    from speech.synthesis.text_normalize import prepare_spoken_text

    streamer = _FakeIncremental()
    q = _drain_queue(list(chunks))
    stop, done = threading.Event(), threading.Event()

    with patch("speech.synthesis.streaming.resolve_streaming_provider", return_value=streamer):
        worker = threading.Thread(
            target=sp.stream_tts_to_speaker, args=(q, stop, done), daemon=True)
        worker.start()
        worker.join(timeout=10.0)
    assert not worker.is_alive()
    feeds = [c[1] for c in streamer.calls if isinstance(c, tuple)]
    assert "".join(feeds) == prepare_spoken_text("".join(chunks)), feeds


def test_incremental_projection_emits_before_flush_and_carries_lookbehind_state():
    from speech.synthesis.text_normalize import IncrementalSpokenText

    p = IncrementalSpokenText()
    assert p.feed("The compass ") == "The "  # emitted before the utterance ends
    assert p.feed("holds steady ") == "compass holds "
    assert p.flush() == "steady"  # the held last token goes out at flush, stripped

    # A digit token held until the unit token arrives; the lookbehind (digit
    # before "mm") still resolves across the emitted boundary.
    unit = IncrementalSpokenText()
    assert unit.feed("10 ") == ""
    assert unit.feed("mm ") == "10 "
    assert unit.feed("wide.") == ""
    assert unit.flush() == "millimetres wide."

    # Whitespace before a punctuation token that has not arrived yet is held.
    glue = IncrementalSpokenText()
    assert glue.feed("Hello") == ""
    assert glue.feed(" , world") == "Hello"
    assert glue.flush() == ", world"
