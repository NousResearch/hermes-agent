"""Live words for a provider with no live wire: re-transcribed partials, never the final text."""

from __future__ import annotations

import threading

import pytest

from speech.transcription import preview as tp
from speech.transcription import transcriber as tt
from tests.waiting import wait_until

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
        if text == "3 seconds of words":
            grew.set()

    session = tp.RetranscribeSession("local", on_partial, transcribe=transcribe, interval_s=0.05).start()
    _push_seconds(session, 1)
    for _ in range(40):
        if partials:
            break
        threading.Event().wait(0.05)
    _push_seconds(session, 2)
    # A pass may run between the two pushes (2 s); the session keeps passing until one covers all 3 s.
    assert grew.wait(5), "a later partial must cover the audio heard since the first"
    result = session.finalize(timeout=5)

    assert heard[0] == 1.0 and heard[-1] == 3.0  # each run reads the whole utterance so far
    assert partials[-1] == "3 seconds of words"
    # The preview never supplies the transcript: the caller transcribes its recorded clip.
    assert result["success"] is False and result["error"] == tp.PREVIEW_ONLY
    assert session.stats["runs"] == len(heard)


def test_a_pass_reads_every_chunk_queued_behind_a_slow_run():
    release = threading.Event()
    started = threading.Event()
    heard: list[float] = []

    def slow(path: str) -> dict:
        import wave
        with wave.open(path, "rb") as clip:
            heard.append(clip.getnframes() / clip.getframerate())
        started.set()
        release.wait(5)
        return {"success": True, "transcript": "words"}

    session = tp.RetranscribeSession("local", None, transcribe=slow, interval_s=0.0).start()
    _push_seconds(session, 1)
    assert started.wait(5)
    _push_seconds(session, 3)  # queued while the first run is still transcribing
    release.set()
    for _ in range(100):
        if len(heard) >= 2:
            break
        threading.Event().wait(0.02)
    session.cancel()

    assert heard[:2] == [1.0, 4.0]  # the next pass takes the whole backlog, not one chunk of it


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


def test_past_the_cap_the_words_keep_coming_from_a_fresh_window(monkeypatch):
    monkeypatch.setattr(tp, "PREVIEW_MAX_AUDIO_S", 2.0)
    runs: list[float] = []
    partials: list[str] = []
    third = threading.Event()

    def transcribe(path: str) -> dict:
        import wave
        with wave.open(path, "rb") as clip:
            runs.append(clip.getnframes() / clip.getframerate())
        return {"success": True, "transcript": f"w{len(runs)}"}

    def on_partial(text: str) -> None:
        partials.append(text)
        if text.count(" ") >= 2:
            third.set()

    session = tp.RetranscribeSession("local", on_partial, transcribe=transcribe, interval_s=0.0).start()
    retained: list[int] = []
    real_take = session._take_audio

    def spy(**kwargs):
        chunk = real_take(**kwargs)
        frame = __import__("sys")._getframe(1)
        while "heard" not in frame.f_locals:
            frame = frame.f_back
        retained.append(len(frame.f_locals["heard"]))
        return chunk

    monkeypatch.setattr(session, "_take_audio", spy)
    for pushed in range(1, 8):  # a run reads each second before the next arrives, as when spoken
        _push_seconds(session, 1)
        wait_until(lambda n=pushed: len(runs) >= n, timeout=5, what=f"a run over second {pushed}")
    assert third.wait(5), "a take three windows long keeps showing words"
    session.finalize(timeout=5)

    assert max(runs) <= 2.0  # no run ever reads more than one window
    assert retained and max(retained) <= 2 * tp.INPUT_RATE * 2  # and no more than one window is kept
    # Each closed window's words stay in front of the current window's.
    words = partials[-1].split(" ")
    assert len(words) >= 3 and words == sorted(words, key=lambda w: int(w[1:]))
    assert session.stats["spoken_s"] == 7.0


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


def test_a_run_transcribes_with_the_provider_its_gate_check_admitted(monkeypatch):
    cfg = {"enabled": True, "provider": "local"}
    state = {"armed": False, "signed_in": False}  # autodetect reads login state as well as config
    gate = tp.preview_available

    def gate_then_switch(*args, **kwargs):
        admitted = gate(*args, **kwargs)
        if state["armed"]:
            # Right after a run's gate check, the profile moves to a paid API and a sign-in lands.
            cfg["provider"] = "groq"
            state["signed_in"] = True
        return admitted

    monkeypatch.setattr(tt, "_load_stt_config", lambda: dict(cfg))
    monkeypatch.setattr(tt, "_get_provider", lambda c: "openai" if state["signed_in"] else c["provider"])
    monkeypatch.setattr(tp, "streaming_available", lambda c, purpose="dictation": False)
    monkeypatch.setattr(tp, "_streaming_stt_mode", lambda voice: "auto")
    monkeypatch.setattr(tp, "preview_available", gate_then_switch)
    sent: list[tuple[str, str, str]] = []
    ran = threading.Event()

    def dispatch(path, provider, stt_config, model=None, source=None):
        sent.append((provider, stt_config["provider"], stt_config.get("prompt")))
        ran.set()
        return {"success": True, "transcript": "hello"}

    monkeypatch.setattr(tt, "_dispatch_stt_provider", dispatch)
    session = tp.open_preview_session(None)
    assert session is not None
    cfg["prompt"] = "edited after open"  # a same-provider edit the run's own gate read picks up
    state["armed"] = True
    try:
        _push_seconds(session, 1)
        assert ran.wait(5)
    finally:
        session.cancel()

    assert sent == [("local", "local", "edited after open")]


def _flickering_nous_preview(monkeypatch, *, ready_after_opt_out: list[bool]):
    """Autodetect (unset ``stt.provider``) on a machine whose local engine comes and goes: Nous serves
    it while there is none, ``ready_after_opt_out`` in turn once ``stt.streaming`` is switched off."""
    cfg = {"enabled": True, "streaming": True}
    answers: list[bool] = []
    gate_read = threading.Event()

    def nous_ready() -> bool:
        if cfg["streaming"]:
            return True
        return answers.pop(0) if answers else ready_after_opt_out[-1]

    def load() -> dict:
        if not cfg["streaming"]:
            gate_read.set()
        return dict(cfg)

    monkeypatch.setattr(tt, "_load_stt_config", load)
    monkeypatch.setattr(tt, "_HAS_OPENAI", True)
    monkeypatch.setattr(tt, "_nous_stt_ready", lambda: True)
    monkeypatch.setattr(tt, "_local_stt_installable", lambda _cfg: False)
    monkeypatch.setattr(tt, "_detect_local_backend", lambda _cfg=None: None if nous_ready() else "local")
    monkeypatch.setattr(tp, "streaming_available", lambda c, purpose="dictation": False)
    monkeypatch.setattr(tp, "_streaming_stt_mode", lambda voice: "auto")

    def opt_out() -> None:
        answers[:] = ready_after_opt_out
        cfg["streaming"] = False

    return opt_out, gate_read


def test_a_run_never_reaches_a_paid_provider_on_another_providers_opt_in_rules(monkeypatch):
    opt_out, gate_read = _flickering_nous_preview(monkeypatch, ready_after_opt_out=[True, False])
    sent: list[str] = []
    monkeypatch.setattr(tt, "_dispatch_stt_provider",
                        lambda path, provider, stt_config, model=None, source=None:
                        sent.append(provider) or {"success": True, "transcript": "hi"})
    session = tp.open_preview_session(None)
    assert session is not None and session.provider == "openai"  # opted in: the managed route
    opt_out()  # the user turns streaming off before the next pass
    _push_seconds(session, 1)
    assert gate_read.wait(5)  # the pass's gate check has begun; finalize lets that pass finish
    session.finalize(timeout=5)

    assert sent == []  # the managed route lost its opt-in, so the preview ends without sending


@pytest.mark.parametrize("answers", [[False, True], [True, False]])
def test_open_judges_opt_in_by_the_provider_it_pins(monkeypatch, answers):
    opt_out, _gate_read = _flickering_nous_preview(monkeypatch, ready_after_opt_out=answers)
    opt_out()  # not opted in: only the local model may preview
    session = tp.open_preview_session(None)
    provider = session.provider if session is not None else None
    if session is not None:
        session.cancel()

    assert provider in (None, "local")  # never the managed route, which has no opt-in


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
