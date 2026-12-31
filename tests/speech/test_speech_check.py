"""Room noise from an open microphone never becomes a user turn; audio somebody chose to send is never dropped."""

import base64
import io
import json
import wave
from urllib.parse import urlencode

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server
from speech.transcription import tinyasr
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

    def upload(*_a, **_kw):
        state["uploads"] += 1
        return {"success": True, "transcript": INVENTED, "provider": "groq"}

    def run(*_a, **_kw):
        if isinstance(state["speech"], Exception):
            raise state["speech"]
        return {"language": "en", "p": 1.0, "speech": state["speech"]}

    monkeypatch.setattr(tr, "_load_stt_config", lambda: {"provider": "groq"})
    monkeypatch.setattr(tr, "_action_provider", lambda _cfg: "groq")
    monkeypatch.setattr(tr, "_transcribe_groq", upload)
    monkeypatch.setattr(tinyasr, "engine_path", lambda: state.get("engine", tmp_path / "hermes-asr"))
    monkeypatch.setattr(tinyasr, "installable", lambda: False)
    monkeypatch.setattr(tinyasr, "ensure_models", lambda *_names, download=True: True)
    monkeypatch.setattr(tinyasr, "_run", run)
    return state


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
    ("/api/audio/transcribe", 0.0, INVENTED),  # dictation and voice notes
])
def test_only_a_hands_free_take_without_speech_is_dropped(client, detector, route, speech, heard):
    detector["speech"] = speech
    if speech is None:
        detector["engine"] = None
    answer = client.post(route, json=_clip())
    assert answer.status_code == 200
    assert answer.json()["transcript"] == heard
    assert detector["uploads"] == bool(heard)  # a dropped take is never sent to the provider


@pytest.mark.parametrize(("purpose", "speech", "heard"), [
    ("conversation", 0.0, ""), ("conversation", 0.6, INVENTED), ("dictation", 0.0, INVENTED)])
def test_a_live_voice_chat_take_without_speech_ends_empty(client, detector, monkeypatch, purpose, speech, heard):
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
        ws.send_text(json.dumps({"eos": True}))
        assert ws.receive_json()["transcript"] == heard
