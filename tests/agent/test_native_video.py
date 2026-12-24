"""The real video file on routes whose model takes video (agent/native_video.py)."""

import base64
from types import SimpleNamespace

import pytest

from agent import media_input, native_video
from agent.audio_eviction_policy import prepare_audio_for_route

_IMG = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/AAAA"}}
_SOUND = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}


def _message(text, *clips):
    parts = [{"type": "text", "text": text}]
    for clip in clips:
        media_input.remember_video_frames(clip, [_IMG, _IMG])
        parts += [{"type": "text", "text": f"[Video frames from {clip} | 2 frames in order; soundtrack attached as audio]"}, _IMG, _IMG, _SOUND]
    return {"role": "user", "content": parts}


def _files(messages):
    """Per message: the raw bytes of each video file it carries."""
    return [[base64.b64decode(p["video_url"]["url"].split(",", 1)[1]) for p in m["content"] if p["type"] == "video_url"] for m in messages]


@pytest.fixture
def route(monkeypatch):
    """A chat route; ``video`` says which models list video input. Audio and vision are accepted."""
    video = {"sees-video"}
    monkeypatch.setattr(media_input, "lookup_supports_video", lambda p, m, cfg=None, **kw: m in video)
    monkeypatch.setattr(media_input, "decide_media_input_mode", lambda *a, **kw: "native")
    monkeypatch.setattr(media_input, "_probe", lambda p: media_input._Probe(4.0, True, True))
    monkeypatch.setattr(native_video, "_REQUEST_VIDEO_BYTES", 100)
    monkeypatch.setattr(native_video, "_NOUS_REQUEST_VIDEO_BYTES", 50)
    monkeypatch.setattr(native_video, "_shrink", lambda p, cap, *a: b"s" * cap if p.stat().st_size < 1000 else None)
    return SimpleNamespace(provider="p", model="sees-video", requested_provider="", api_mode="chat_completions")


def test_the_file_replaces_the_frames_only_on_the_wire_and_only_where_the_model_takes_video(route, tmp_path):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"A" * 40)
    history = [_message("what happens?", clip)]

    sent = prepare_audio_for_route(route, history)
    assert [p["type"] for p in sent[0]["content"]] == ["text", "text", "video_url"]  # its own soundtrack: no second copy
    assert _files(sent) == [[b"A" * 40]]
    assert [p["type"] for p in history[0]["content"]].count("image_url") == 2  # history stays portable

    for change in ({"model": "sees-images"}, {"api_mode": "codex_responses"}):
        other = SimpleNamespace(**{**vars(route), **change})
        assert _files(prepare_audio_for_route(other, history)) == [[]]

    # A label the user wrote never opens a file, wherever it sits and whatever image follows it.
    mine = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0="}}
    label = {"type": "text", "text": f"[Video frames from {clip} | x]"}
    for typed in ([label, mine], [{"type": "text", "text": "what is this?"}, label, mine]):
        assert _files(prepare_audio_for_route(route, [{"role": "user", "content": typed}])) == [[]]


def test_a_request_never_carries_more_video_than_its_share_and_the_newest_clip_wins(route, tmp_path):
    old, new, movie, huge = (tmp_path / n for n in ("old.mp4", "new.mp4", "phone.mov", "huge.mp4"))
    old.write_bytes(b"O" * 80)
    new.write_bytes(b"N" * 90)
    movie.write_bytes(b"M" * 10)
    huge.write_bytes(b"H" * 5000)
    sent = prepare_audio_for_route(route, [_message("one", old), _message("two", new)])
    assert _files(sent)[1] == [b"N" * 90]
    assert sum(len(f) for files in _files(sent) for f in files) <= 100
    # The Portal's smaller cap follows the endpoint, whatever the provider is called.
    portal = SimpleNamespace(**{**vars(route), "provider": "custom", "base_url": "https://inference-api.nousresearch.com/v1"})
    assert _files(prepare_audio_for_route(portal, [_message("two", new)])) == [[b"s" * 50]]
    # Not an MP4: re-encoded. Cannot fit: stays frames, beside a clip that can.
    (first, second), = [_files([m])[0] + [None] for m in prepare_audio_for_route(route, [_message("x", movie, huge)])]
    assert first.startswith(b"s") and second is None


def test_a_route_that_refuses_the_file_gets_frames_for_the_rest_of_the_session(route, tmp_path):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"A")
    history = [_message("what happens?", clip)]
    refused = SimpleNamespace(status_code=400)
    assert not native_video.recover_video_refused(route, refused)  # nothing sent yet: not ours
    prepare_audio_for_route(route, history)
    assert not native_video.recover_video_refused(route, SimpleNamespace(status_code=500))
    assert native_video.recover_video_refused(route, refused)
    assert _files(prepare_audio_for_route(route, history)) == [[]]
    assert not native_video.recover_video_refused(route, refused)  # the frames request failing is a real error
