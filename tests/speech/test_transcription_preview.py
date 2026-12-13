"""Live words for a provider with no live wire: re-transcribed partials, never the final text."""

from __future__ import annotations

import threading

import pytest

from speech.transcription import preview as tp
from speech.transcription import transcriber as tt

SECOND = (b"\xb8\x0b" + b"\x48\xf4") * (tp.INPUT_RATE // 2)  # 1 s of loud (+-3000) 16 kHz s16le
QUIET = b"\x05\x00" * tp.INPUT_RATE  # 1 s of room tone


def _push_seconds(session, seconds: int) -> None:
    for _ in range(seconds):
        session.push_audio(SECOND)


def test_partials_re_transcribe_the_growing_utterance_and_the_clip_stays_the_text(tmp_path):
    heard: list[float] = []
    partials: list[str] = []
    grew = threading.Event()

    def transcribe(path: str) -> dict:
        import wave
        with wave.open(path, "rb") as clip:
            seconds = clip.getnframes() / clip.getframerate()
        heard.append(seconds)
        return {"success": True, "transcript": f"{seconds:.0f} seconds of words"}

    def on_partial(text: str) -> None:
        partials.append(text)
        if len(partials) >= 2:
            grew.set()

    session = tp.RetranscribeSession("local", on_partial, transcribe=transcribe, interval_s=0.05).start()
    _push_seconds(session, 1)
    for _ in range(40):
        if partials:
            break
        threading.Event().wait(0.05)
    _push_seconds(session, 2)
    assert grew.wait(5), "a later partial must cover the audio heard since the first"
    result = session.finalize(timeout=5)

    assert heard[0] == 1.0 and heard[-1] == 3.0  # each run reads the whole utterance so far
    assert partials[-1] == "3 seconds of words"
    # The preview never supplies the transcript: the caller transcribes its recorded clip.
    assert result["success"] is False and result["error"] == tp.PREVIEW_ONLY
    assert session.stats["runs"] == len(heard)


def test_a_run_that_finishes_after_cancel_shows_nothing():
    release = threading.Event()
    started = threading.Event()
    partials: list[str] = []

    def slow(path: str) -> dict:
        started.set()
        release.wait(5)
        return {"success": True, "transcript": "too late"}

    session = tp.RetranscribeSession("local", partials.append, transcribe=slow, interval_s=0.0).start()
    _push_seconds(session, 1)
    assert started.wait(5)
    session.cancel()
    release.set()
    session._worker.join(5)

    assert partials == []


def test_silence_is_never_sent_and_noise_tails_are_dropped():
    calls: list[str] = []
    partials: list[str] = []

    def transcribe(path: str) -> dict:
        calls.append(path)
        return {"success": True, "transcript": "Hey there, the weather // // //"}

    quiet = tp.RetranscribeSession("local", partials.append, transcribe=transcribe, interval_s=0.0).start()
    for _ in range(3):
        quiet.push_audio(QUIET)
    quiet.finalize(timeout=5)
    assert calls == []  # Whisper turns silence into "You": nothing is sent before speech

    session = tp.RetranscribeSession("local", partials.append, transcribe=transcribe, interval_s=0.0).start()
    session.push_audio(QUIET)
    session.push_audio(SECOND)
    for _ in range(40):
        if partials:
            break
        threading.Event().wait(0.05)
    session.cancel()

    assert partials[0] == "Hey there, the weather"


def test_too_little_audio_is_never_sent():
    calls: list[str] = []
    session = tp.RetranscribeSession("local", None, transcribe=lambda p: calls.append(p) or {"success": True},
                                     interval_s=0.0).start()
    session.push_audio(SECOND[: int(tp.INPUT_RATE * 0.3) * 2])
    session.finalize(timeout=5)

    assert calls == []


def test_past_the_cap_no_audio_is_kept_or_sent(monkeypatch):
    monkeypatch.setattr(tp, "PREVIEW_MAX_AUDIO_S", 2.0)
    runs: list[float] = []

    def transcribe(path: str) -> dict:
        import wave
        with wave.open(path, "rb") as clip:
            runs.append(clip.getnframes() / clip.getframerate())
        return {"success": True, "transcript": "words"}

    session = tp.RetranscribeSession("local", None, transcribe=transcribe, interval_s=0.0).start()
    _push_seconds(session, 2)
    for _ in range(40):
        if runs and runs[-1] >= 2.0:
            break
        threading.Event().wait(0.05)
    retained: list[int] = []
    real_take = session._take_audio

    def spy(**kwargs):
        chunk = real_take(**kwargs)
        frame = __import__("sys")._getframe(1)
        retained.append(len(frame.f_locals["heard"]))
        return chunk

    monkeypatch.setattr(session, "_take_audio", spy)
    _push_seconds(session, 6)
    session.finalize(timeout=5)

    assert max(runs) <= 2.0  # nothing past the cap is ever transcribed
    assert retained and max(retained) <= 2 * tp.INPUT_RATE * 2  # and nothing past it is kept
    assert session.stats["spoken_s"] == 8.0


def test_a_provider_switch_mid_preview_ends_it_instead_of_billing_the_new_one():
    calls: list[str] = []
    allowed = {"now": True}
    session = tp.RetranscribeSession("local", None, transcribe=lambda p: calls.append(p) or {"success": True},
                                     interval_s=0.0, still_allowed=lambda: allowed["now"]).start()
    _push_seconds(session, 1)
    for _ in range(40):
        if calls:
            break
        threading.Event().wait(0.05)
    first = len(calls)
    allowed["now"] = False  # the profile now routes STT to a paid batch API
    _push_seconds(session, 3)
    session.finalize(timeout=5)

    assert first >= 1 and len(calls) == first


def test_open_preview_rechecks_the_gate_per_run(monkeypatch):
    cfg = {"enabled": True, "provider": "local"}
    monkeypatch.setattr(tt, "_load_stt_config", lambda: dict(cfg))
    monkeypatch.setattr(tt, "_get_provider", lambda c: c["provider"])
    monkeypatch.setattr(tp, "streaming_available", lambda c, purpose="dictation": False)
    monkeypatch.setattr(tp, "_streaming_stt_mode", lambda voice: "auto")
    session = tp.open_preview_session(None)
    try:
        assert session is not None and session._still_allowed() is True
        cfg["provider"] = "groq"
        assert session._still_allowed() is False
    finally:
        session.cancel()


@pytest.mark.parametrize(
    ("provider", "voice_mode", "stt_streaming", "purpose", "expected"),
    [
        # Local: costs host CPU only, so on by default for both surfaces; `off` means off.
        ("local", "auto", False, "conversation", True),
        ("local", "auto", False, "dictation", True),
        ("local_command", "auto", False, "dictation", True),
        ("local", "off", False, "conversation", False),
        # Batch cloud APIs bill every re-run: only once the user asked for streaming there.
        ("groq", "auto", False, "conversation", False),
        ("groq", "on", False, "conversation", True),
        ("groq", "auto", True, "dictation", True),
        ("groq", "auto", True, "conversation", False),
        ("none", "on", True, "dictation", False),
    ],
)
def test_who_gets_preview_words(monkeypatch, provider, voice_mode, stt_streaming, purpose, expected):
    monkeypatch.setattr(tt, "_get_provider", lambda cfg: cfg["provider"])
    monkeypatch.setattr(tp, "streaming_available", lambda cfg, purpose="dictation": False)
    cfg = {"enabled": True, "provider": provider, "streaming": stt_streaming}

    assert tp.preview_available(cfg, purpose, {"streaming_stt": voice_mode}) is expected


def test_a_real_wire_wins_over_the_preview(monkeypatch):
    monkeypatch.setattr(tt, "_get_provider", lambda cfg: cfg["provider"])
    monkeypatch.setattr(tp, "streaming_available", lambda cfg, purpose="dictation": True)

    assert tp.preview_available({"enabled": True, "provider": "local"}, "conversation", {}) is False
