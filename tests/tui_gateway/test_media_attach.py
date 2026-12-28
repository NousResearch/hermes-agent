"""``media.attach`` / ``media.attach_bytes`` queue audio and video for the next turn.

Clients (Ink TUI, Desktop) read ``kind`` to label the chip; anything that is neither audio nor
video is refused with 4016 so it can fall through to ``image.attach`` / ``file.attach``.
"""

import base64
import threading

import pytest

from tui_gateway import server


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    record = {
        "profile_home": str(tmp_path / "profile"), "cwd": str(workspace), "attached_images": [],
        "image_counter": 0, "running": False, "history_lock": threading.Lock(),
    }
    monkeypatch.setattr(server, "_sessions", {"s": record})
    return record


def _call(method, **params):
    return server._methods[method](1, {"session_id": "s", **params})


def test_attach_by_path_queues_audio_and_keeps_the_drop_remainder(session, tmp_path):
    clip = tmp_path / "beeps.wav"
    clip.write_bytes(b"RIFF0000WAVE" + b"\0" * 64)

    reply = _call("media.attach", path=f"{clip} how many beeps?")

    assert reply["result"] == {
        "attached": True, "kind": "audio", "path": str(clip), "name": "beeps.wav", "count": 1,
        "remainder": "how many beeps?", "text": "how many beeps?"}
    assert session["attached_media"] == [str(clip)]
    assert session["attached_images"] == []


def test_a_non_media_path_is_refused_4016(session, tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("hi")

    reply = _call("media.attach", path=str(doc))

    assert reply["error"]["code"] == 4016
    assert "attached_media" not in session


def test_bytes_upload_stages_under_session_media_dir(session, tmp_path):
    payload = base64.b64encode(b"ID3" + b"\0" * 64).decode("ascii")

    reply = _call("media.attach_bytes", content_base64=f"data:audio/mpeg;base64,{payload}", filename="memo.mp3")

    result = reply["result"]
    assert (result["kind"], result["bytes"], result["count"]) == ("audio", 67, 1)
    assert result["path"].startswith(str(tmp_path / "profile" / "media"))
    assert result["path"].endswith(".mp3")
    assert session["attached_media"] == [result["path"]]


def test_bytes_upload_without_a_media_extension_is_refused(session):
    reply = _call("media.attach_bytes", content_base64=base64.b64encode(b"x").decode(), filename="a.png")

    assert reply["error"]["code"] == 4016


def test_bytes_upload_over_the_cap_is_4018(session, monkeypatch):
    monkeypatch.setattr(server, "_MEDIA_ATTACH_BYTES_MAX_BYTES", 1024)
    payload = base64.b64encode(b"\0" * 2048).decode("ascii")

    reply = _call("media.attach_bytes", content_base64=payload, ext="wav")

    assert reply["error"]["code"] == 4018
