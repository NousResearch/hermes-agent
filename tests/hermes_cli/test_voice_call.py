"""/call: one hands-free voice call at a time. The lock (two processes), the silence limit and the
extra hang-up words (call only; plain /voice unchanged), and the call flag on transcripts."""

import multiprocessing as mp
import os

import pytest

from hermes_cli import voice, voice_call


@pytest.fixture(autouse=True)
def call_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    voice_call.release()
    yield tmp_path
    voice_call.release()


# ── lock ──────────────────────────────────────────────────────────────────────────────────────


def test_acquire_writes_the_session_id_and_release_frees_it(call_home):
    assert voice_call.acquire("sess-a") == (True, "sess-a")
    assert (call_home / "runtime" / "voice-call.lock").read_text() == "sess-a"
    assert voice_call.is_active("sess-a") and not voice_call.is_active("sess-b")
    assert voice_call.release("sess-a") is True
    assert not voice_call.is_active()
    assert (call_home / "runtime" / "voice-call.lock").read_text() == ""


def test_same_session_reacquires_other_session_is_refused_in_process():
    assert voice_call.acquire("sess-a") == (True, "sess-a")
    assert voice_call.acquire("sess-a") == (True, "sess-a")
    assert voice_call.acquire("sess-b") == (False, "sess-a")
    assert voice_call.release("sess-b") is False  # not the holder: nothing released
    assert voice_call.is_active("sess-a")


def _hold_call(home, ready, stop):
    os.environ["HERMES_HOME"] = home
    from hermes_cli import voice_call as vc

    assert vc.acquire("other-process-session")[0]
    ready.set()
    stop.wait(30)  # exits without releasing: the kernel must drop the flock


def test_second_process_is_refused_and_a_dead_holder_frees_the_call(call_home):
    ctx = mp.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    child = ctx.Process(target=_hold_call, args=(str(call_home), ready, stop))
    child.start()
    try:
        assert ready.wait(30), "child never took the call"
        assert voice_call.acquire("mine") == (False, "other-process-session")
        assert not voice_call.is_active()
    finally:
        child.kill()
        child.join(10)
    # the holder died without releasing: flock goes with the process
    assert voice_call.acquire("mine") == (True, "mine")


def _hold_call_in_profile(home, ready, stop):
    os.environ["HERMES_HOME"] = home
    from hermes_cli import voice_call as vc

    assert vc.acquire("root-session")[0]
    ready.set()
    stop.wait(30)


def test_a_named_profile_shares_the_call_with_the_root_profile(call_home):
    """One microphone per machine: the lock lives in the root, not in each profile."""
    profile = call_home / "profiles" / "work"
    profile.mkdir(parents=True)
    (call_home / "config.yaml").write_text("")
    ctx = mp.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    child = ctx.Process(target=_hold_call_in_profile, args=(str(call_home), ready, stop))
    child.start()
    try:
        assert ready.wait(30), "root session never took the call"
        os.environ["HERMES_HOME"] = str(profile)
        assert voice_call.lock_path() == call_home / "runtime" / "voice-call.lock"
        assert voice_call.acquire("profile-session") == (False, "root-session")
    finally:
        os.environ["HERMES_HOME"] = str(call_home)
        child.kill()
        child.join(10)


def test_off_releases_so_another_session_can_call():
    voice_call.acquire("sess-a")
    voice_call.release("sess-a")
    assert voice_call.acquire("sess-b") == (True, "sess-b")


# ── silence limit / hang-up words (hermes_cli.voice) ──────────────────────────────────────────


@pytest.fixture
def loop(monkeypatch):
    class FakeRecorder:
        _silence_threshold = 200
        _silence_duration = 3.0
        is_recording = False

        def __init__(self):
            self.starts, self.callback = 0, None

        def start(self, on_silence_stop=None):
            self.starts += 1
            self.callback, self.is_recording = on_silence_stop, True

        def stop(self):
            self.is_recording = False
            return "/tmp/fake.wav"

        def cancel(self):
            self.is_recording = False

    rec = FakeRecorder()
    for name, value in (("_continuous_active", False), ("_continuous_recorder", None),
                        ("_continuous_no_speech_count", 0), ("_continuous_callbacks", voice._NO_CALLBACKS),
                        ("_voice_busy_probe", None), ("_continuous_no_speech_limit", 3),
                        ("_continuous_extra_stop_phrases", ()), ("_continuous_quiet", False)):
        monkeypatch.setattr(voice, name, value, raising=False)
    monkeypatch.setattr(voice, "create_audio_recorder", lambda: rec)
    monkeypatch.setattr(voice.os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(voice, "is_whisper_hallucination", lambda _t: False)
    monkeypatch.setattr(voice, "is_voice_stop_phrase",
                        lambda t, phrases=("stop",): t.strip().lower().strip(".!?") in phrases)
    monkeypatch.setattr(voice, "_tts_playing", voice.threading.Event())
    voice._tts_playing.set()
    sink = {"said": ["" ]}
    monkeypatch.setattr(voice, "transcribe_recording",
                        lambda _p: {"success": True, "transcript": sink["said"][0]})
    yield rec, sink
    voice.stop_continuous()


def _speak(rec, sink, text):
    sink["said"][0] = text
    rec.callback()


def test_default_loop_hangs_up_after_three_silent_captures(loop):
    rec, sink = loop
    fired = []
    voice.start_continuous(on_transcript=lambda t: None, on_silent_limit=lambda: fired.append(1),
                           auto_restart=True)
    for _ in range(3):
        _speak(rec, sink, "")
    assert fired == [1] and not voice.is_continuous_active()


def test_call_loop_never_hangs_up_on_silence(loop):
    rec, sink = loop
    fired = []
    voice.start_continuous(on_transcript=lambda t: None, on_silent_limit=lambda: fired.append(1),
                           auto_restart=True, no_speech_limit=0, quiet=True)
    for _ in range(12):
        _speak(rec, sink, "")
    assert fired == [] and voice.is_continuous_active()
    assert rec.starts == 13  # re-armed after every silent capture


def test_the_limit_is_back_to_three_on_the_next_plain_loop(loop):
    rec, sink = loop
    voice.start_continuous(on_transcript=lambda t: None, auto_restart=True, no_speech_limit=0, quiet=True)
    voice.stop_continuous()
    fired = []
    voice.start_continuous(on_transcript=lambda t: None, on_silent_limit=lambda: fired.append(1),
                           auto_restart=True)
    for _ in range(3):
        _speak(rec, sink, "")
    assert fired == [1]
    assert voice._continuous_quiet is False and voice._continuous_extra_stop_phrases == ()


def test_colgar_hangs_up_a_call_but_is_plain_speech_otherwise(loop):
    rec, sink = loop
    got, stops = [], []
    voice.start_continuous(on_transcript=got.append, on_stop_phrase=stops.append, auto_restart=True)
    _speak(rec, sink, "Colgar")
    assert got == ["Colgar"] and stops == [], "outside a call 'colgar' is just text for the agent"
    voice.stop_continuous()

    got.clear()
    voice.start_continuous(on_transcript=got.append, on_stop_phrase=stops.append, auto_restart=True,
                           no_speech_limit=0, extra_stop_phrases=voice_call.CALL_STOP_PHRASES)
    _speak(rec, sink, "Colgar.")
    assert stops == ["Colgar."] and got == [] and not voice.is_continuous_active()


def test_a_sentence_containing_colgar_still_reaches_the_agent_in_a_call(loop):
    rec, sink = loop
    got, stops = [], []
    voice.start_continuous(on_transcript=got.append, on_stop_phrase=stops.append, auto_restart=True,
                           no_speech_limit=0, extra_stop_phrases=voice_call.CALL_STOP_PHRASES)
    _speak(rec, sink, "no cuelgues todavía")
    assert got == ["no cuelgues todavía"] and stops == [] and voice.is_continuous_active()

