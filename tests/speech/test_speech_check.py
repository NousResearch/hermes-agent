"""Room noise from an open microphone never becomes a user turn; audio somebody chose to send is never dropped."""

import base64
import io
import json
import threading
import wave
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server
from speech.transcription import speech_check, tinyasr
from speech.transcription import transcriber as tr

INVENTED = "Subtitles by the example community"


@pytest.fixture
def client(_isolate_hermes_home):
    c = TestClient(web_server.app)
    c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return c


@pytest.fixture
def detector(tmp_path, monkeypatch):
    """A cloud engine that writes a sentence for any clip, and a voice detector that answers ``speech`` seconds."""
    state = {"speech": 0.0, "uploads": 0}
    released = threading.Event()

    def upload(*_a, **_kw):
        state["uploads"] += 1
        return {"success": True, "transcript": INVENTED, "provider": "groq"}

    def engine():
        found = state.get("engine", tmp_path / "hermes-asr")
        if isinstance(found, Exception):
            raise found
        return found

    def run(*_a, **_kw):
        if isinstance(state["speech"], Exception):
            raise state["speech"]
        if state["speech"] == "slow":
            released.wait(10)
            return {"speech": 0.0}
        return {"language": "en", "p": 1.0, "speech": state["speech"]}

    monkeypatch.setattr(tr, "_load_stt_config", lambda: {"provider": "groq"})
    monkeypatch.setattr(tr, "_action_provider", lambda _cfg: "groq")
    monkeypatch.setattr(tr, "_transcribe_groq", upload)
    monkeypatch.setattr(tinyasr, "engine_path", engine)
    monkeypatch.setattr(tinyasr, "installable", lambda: False)
    monkeypatch.setattr(tinyasr, "ensure_models", lambda *_names, download=True: True)
    monkeypatch.setattr(tinyasr, "_run", run)
    yield state
    released.set()


def _clip() -> dict:
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(b"\1\0" * 16000)
    return {"data_url": "data:audio/wav;base64," + base64.b64encode(out.getvalue()).decode(), "mime_type": "audio/wav"}


@pytest.mark.parametrize(("route", "speech", "heard"), [
    ("/api/audio/transcribe?purpose=conversation", 0.0, ""),
    ("/api/audio/transcribe?purpose=conversation", 0.6, INVENTED),
    ("/api/audio/transcribe?purpose=conversation", RuntimeError("the engine crashed"), INVENTED),
    ("/api/audio/transcribe?purpose=conversation", None, INVENTED),  # no detector on this machine
    ("/api/audio/transcribe?purpose=conversation", KeyError("unknown package"), INVENTED),  # looking for it fails
    ("/api/audio/transcribe", 0.0, INVENTED),  # dictation and voice notes
])
def test_only_a_hands_free_take_without_speech_is_dropped(client, detector, route, speech, heard):
    detector["speech"] = speech
    if speech is None or isinstance(speech, KeyError):
        detector["engine"] = speech
    answer = client.post(route, json=_clip())
    assert answer.status_code == 200
    assert answer.json()["transcript"] == heard
    assert detector["uploads"] == bool(heard)  # a dropped take is never sent to the provider


@pytest.mark.parametrize(("purpose", "speech", "end", "heard"), [
    ("conversation", 0.0, {}, ""), ("conversation", 0.6, {}, INVENTED), ("dictation", 0.0, {}, INVENTED),
    ("conversation", 0.0, {"sent": True}, INVENTED),  # the user ended the take by hand
    ("conversation", "slow", {}, INVENTED),  # finished words do not wait for a slow check
])
def test_a_live_voice_chat_take_without_speech_ends_empty(client, detector, monkeypatch, purpose, speech, end, heard):
    class _Session:
        set_input_rate = push_audio = cancel = lambda self, *_: None

        def finalize(self):
            return {"success": True, "transcript": INVENTED, "provider": "openai"}

    detector["speech"] = speech
    monkeypatch.setattr("speech.transcription.streaming.open_streaming_session", lambda **_kw: _Session())
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    query = urlencode({"token": web_server._SESSION_TOKEN, "purpose": purpose})
    with client.websocket_connect(f"/api/audio/transcribe-stream?{query}") as ws:
        ws.send_text(json.dumps({"sample_rate": 16000}))
        ws.send_bytes(b"\1\0" * 16000)
        ws.send_text(json.dumps({"eos": True, **end}))
        assert ws.receive_json()["transcript"] == heard


@pytest.mark.parametrize("by_hand", [True, False])
@pytest.mark.parametrize("surface", ["cli", "tui"])
def test_a_take_ended_by_hand_is_always_transcribed(detector, tmp_path, monkeypatch, surface, by_hand):
    from hermes_cli import voice

    class _Recorder:
        def start(self, on_silence_stop=None):
            self.on_silence = on_silence_stop

        def stop(self):
            clip = tmp_path / "take.wav"
            clip.write_bytes(base64.b64decode(_clip()["data_url"].split(",", 1)[1]))
            return str(clip)

        def cancel(self):
            pass

    recorder, said, ended = _Recorder(), [], threading.Event()
    if surface == "tui":
        monkeypatch.setattr(voice, "create_audio_recorder", lambda: recorder)
        monkeypatch.setattr(voice, "_continuous_recorder", None)
        monkeypatch.setattr(voice, "_play_beep", lambda **_kw: None)
        voice.start_continuous(said.append, lambda state: ended.set() if state == "idle" else None, auto_restart=False)
        if by_hand:
            voice.stop_continuous(force_transcribe=True)
        else:
            recorder.on_silence()
        assert ended.wait(10)
    else:
        from tests.tools.test_voice_cli_integration import _make_voice_cli

        ready = {"available": True, "audio_available": True, "stt_available": True, "details": "", "warnings": [], "missing_packages": []}
        monkeypatch.setattr("speech.voice.mode.check_voice_requirements", lambda *_a, **_kw: ready)
        cli = _make_voice_cli(_voice_recorder=recorder, _voice_mode=True)
        monkeypatch.setattr(cli, "_voice_beep", lambda **_kw: None)
        cli._voice_start_recording()
        cli._voice_stop_and_transcribe() if by_hand else recorder.on_silence()
        while not cli._pending_input.empty():
            said.append(cli._pending_input.get())
    assert len(said) == detector["uploads"] == int(by_hand)


@pytest.mark.parametrize("route", ["http", "live"])
def test_a_profile_that_forbids_installs_neither_fetches_nor_delays_the_others(client, detector, monkeypatch, route):
    from hermes_constants import get_hermes_home

    home = get_hermes_home() / "profiles" / "strict"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("security:\n  allow_lazy_installs: false\n", encoding="utf-8")
    fetched = threading.Event()
    detector["engine"] = None
    monkeypatch.setattr(tinyasr, "installable", lambda: get_hermes_home().name != "strict")
    monkeypatch.setattr(tinyasr, "ensure_engine", fetched.set)
    monkeypatch.setattr(speech_check, "_next_fetch", {})

    def take(profile):
        if route == "http":
            query = {"profile": profile} if profile else {}
            assert client.post(f"/api/audio/speech-check?{urlencode(query)}", json=_clip()).json()["speech"] is None
            return
        query = {"token": web_server._SESSION_TOKEN, "purpose": "conversation", "profile": profile}
        with client.websocket_connect(f"/api/audio/transcribe-stream?{urlencode(query)}") as ws:
            ws.send_text(json.dumps({"sample_rate": 16000}))
            ws.send_bytes(b"\1\0" * 16000)
            ws.send_text(json.dumps({"eos": True}))
            assert ws.receive_json()["transcript"] == INVENTED

    class _Session:
        set_input_rate = push_audio = cancel = lambda self, *_: None

        def finalize(self):
            return {"success": True, "transcript": INVENTED, "provider": "openai"}

    monkeypatch.setattr("speech.transcription.streaming.open_streaming_session", lambda **_kw: _Session())
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    take("strict")
    assert not fetched.wait(0.5)
    take("")
    assert fetched.wait(10)


def test_one_deadline_covers_the_whole_check(detector, tmp_path, monkeypatch):
    """The windows of a long take share the limit instead of getting it each."""
    now, limits = [0.0], []
    clip = tmp_path / "long.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes(2 * 16000 * 110))

    def slow(*_a, timeout, **_kw):
        limits.append(round(timeout, 1))
        now[0] += 0.9
        return {"speech": 0.0}

    monkeypatch.setattr(tinyasr, "_run", slow)
    monkeypatch.setattr(speech_check, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert speech_check.speech_in(str(clip)) is None  # four windows of 0.9 s do not fit in 2 s
    assert limits == [2.0, 1.1, 0.2]


@pytest.mark.parametrize(("model", "language", "heard"), [("base", None, ""), (None, "ca", ""), (None, None, INVENTED)])
def test_a_local_clip_is_checked_when_whisper_transcribes_it(detector, tmp_path, monkeypatch, model, language, heard):
    """``model`` from the caller, ``language`` from a hook. TinyASR has the detector built in."""
    clip = tmp_path / "take.wav"
    clip.write_bytes(base64.b64decode(_clip()["data_url"].split(",", 1)[1]))
    monkeypatch.setattr(tr, "_load_stt_config", lambda: {"language": "en"})
    monkeypatch.setattr(tr, "_action_provider", lambda _cfg: "local")
    monkeypatch.setattr(tr, "_transcribe_local", lambda *_a, **_kw: {"success": True, "transcript": INVENTED})
    monkeypatch.setattr(tr, "_apply_pre_transcription_hook",
                        lambda *, model, prompt, **_kw: (model, language, prompt))
    assert tr.transcribe_audio(str(clip), model, hands_free=True)["transcript"] == heard
