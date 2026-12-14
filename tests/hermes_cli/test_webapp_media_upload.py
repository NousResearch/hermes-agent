"""POST /api/chat/media-upload: the Webapp stages an audio file or video for media.attach."""

from __future__ import annotations

import base64
import shutil
import subprocess
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from hermes_cli import web_server, web_upload_limit
from hermes_cli.web_routers import files

_SESSION_HEADER = "X-Hermes-Session-Token"


def _client(tmp_path: Path, monkeypatch) -> TestClient:
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "webapp-test-token")
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    return TestClient(web_server.app, base_url="http://127.0.0.1")


def _post(client: TestClient, data: bytes, filename: str, mime: str = "audio/wav"):
    body = {"data_url": f"data:{mime};base64,{base64.b64encode(data).decode()}", "filename": filename}
    return client.post("/api/chat/media-upload", json=body, headers={_SESSION_HEADER: "webapp-test-token"})


def test_media_upload_stores_a_clip_the_gateway_can_read(tmp_path: Path, monkeypatch):
    with _client(tmp_path, monkeypatch) as client:
        response = _post(client, b"RIFF....WAVEfmt ", "../my beeps.wav")

    assert response.status_code == 200, response.text
    stored = Path(response.json()["path"])
    assert stored.is_file() and stored.read_bytes() == b"RIFF....WAVEfmt "
    assert stored.suffix == ".wav" and stored.is_relative_to(tmp_path / "hermes-home")


def test_media_upload_refuses_a_file_that_is_not_a_clip(tmp_path: Path, monkeypatch):
    with _client(tmp_path, monkeypatch) as client:
        response = _post(client, b"hello", "notes.txt", "text/plain")

    assert response.status_code == 400


def test_media_upload_refuses_a_clip_over_its_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(files, "CHAT_MEDIA_MAX_BYTES", 8)
    with _client(tmp_path, monkeypatch) as client:
        response = _post(client, b"0123456789", "clip.mp4", "video/mp4")

    assert response.status_code == 413


def test_media_upload_body_is_bounded_above_the_image_cap():
    """A 64 MiB clip travels as ~86 MiB of base64 JSON: the route's own body cap must admit it,
    where the image route's 25 MiB cap would refuse it before the handler runs."""
    cap = web_upload_limit._BODY_MAX_BYTES["/api/chat/media-upload"]
    assert cap >= 4 * -(-web_upload_limit.CHAT_MEDIA_MAX_BYTES // 3)
    assert web_upload_limit.CHAT_MEDIA_MAX_BYTES == 64 * 1024 * 1024


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_media_upload_admits_an_audio_only_mp4_as_audio(tmp_path: Path, monkeypatch):
    """The streams decide, not the extension: an audio-only .mp4 must not be admitted as video
    (the gateway would send it to frame extraction and the model would get a path note)."""
    from agent import media_input

    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    clip = tmp_path / "voice.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=1", "-c:a", "aac", str(clip)],
                   check=True, stdin=subprocess.DEVNULL)
    with _client(tmp_path, monkeypatch) as client:
        response = _post(client, clip.read_bytes(), "voice.mp4", "video/mp4")

    assert response.status_code == 200, response.text
    assert response.json()["mime_type"] == "audio/mp4"
