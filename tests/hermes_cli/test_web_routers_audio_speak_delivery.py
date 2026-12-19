"""/api/audio/speak returns one complete data URL and cleans up every produced file."""

from __future__ import annotations

import base64
import json

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server


@pytest.fixture
def client(_isolate_hermes_home):
    c = TestClient(web_server.app)
    c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return c


def _speak_result(**fields):
    return lambda _text: json.dumps({"success": True, "provider": "edge", **fields})


def test_speak_returns_one_data_url_and_unlinks_the_file(client, monkeypatch, tmp_path):
    audio = tmp_path / "reply.mp3"
    audio.write_bytes(b"audio-bytes")
    monkeypatch.setattr(
        "tools.tts_tool.text_to_speech_tool",
        _speak_result(file_path=str(audio), file_paths=[str(audio)]),
    )
    response = client.post("/api/audio/speak", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert response.json()["provider"] == "edge"
    assert response.json()["mime_type"] == "audio/mpeg"
    assert response.json()["data_url"] == "data:audio/mpeg;base64," + base64.b64encode(b"audio-bytes").decode()
    assert not audio.exists()


def test_speak_falls_back_to_the_legacy_file_path(client, monkeypatch, tmp_path):
    audio = tmp_path / "reply.ogg"
    audio.write_bytes(b"legacy-audio")
    monkeypatch.setattr(
        "tools.tts_tool.text_to_speech_tool",
        _speak_result(file_path=str(audio)),
    )
    response = client.post("/api/audio/speak", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json()["mime_type"] == "audio/ogg"
    assert response.json()["data_url"] == "data:audio/ogg;base64," + base64.b64encode(b"legacy-audio").decode()
    assert not audio.exists()


def test_speak_refuses_a_split_reply_without_leaving_files(client, monkeypatch, tmp_path):
    first, second = tmp_path / "one.mp3", tmp_path / "two.mp3"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    monkeypatch.setattr(
        "tools.tts_tool.text_to_speech_tool",
        _speak_result(file_path=str(first), file_paths=[str(first), str(second)]),
    )
    response = client.post("/api/audio/speak", json={"text": "too long for one data URL"})
    assert response.status_code == 413
    assert "Split the text into shorter readings" in response.json()["detail"]
    assert not first.exists() and not second.exists()


def test_speak_preserves_invalid_and_missing_audio_errors(client, monkeypatch, tmp_path):
    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", lambda _text: "not json")
    response = client.post("/api/audio/speak", json={"text": "hello"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Invalid TTS response"

    missing = tmp_path / "missing.mp3"
    monkeypatch.setattr(
        "tools.tts_tool.text_to_speech_tool",
        _speak_result(file_path=str(missing)),
    )
    response = client.post("/api/audio/speak", json={"text": "hello"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Audio file missing"
