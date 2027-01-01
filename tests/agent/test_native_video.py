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
    monkeypatch.setattr(native_video, "_LIMITS", (100, 9000))
    monkeypatch.setattr(native_video, "_NOUS_LIMITS", (50, 9000))
    monkeypatch.setattr(native_video, "_shrink", lambda p, cap, *a: b"s" * cap if p.stat().st_size < 1000 else None)
    return SimpleNamespace(provider="p", model="sees-video", requested_provider="", api_mode="chat_completions",
                           base_url="")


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


def _portal(route):
    fresh = {k: v for k, v in vars(route).items() if not k.startswith("_")}
    return SimpleNamespace(**{**fresh, "provider": "custom", "base_url": "https://inference-api.nousresearch.com/v1"})


def test_a_clip_is_fitted_to_the_request_or_stays_frames(route, tmp_path, monkeypatch):
    big, movie, huge = (tmp_path / n for n in ("big.mp4", "phone.mov", "huge.mp4"))
    big.write_bytes(b"N" * 90)
    movie.write_bytes(b"M" * 10)
    huge.write_bytes(b"H" * 5000)
    # The Portal's smaller cap follows the endpoint, whatever the provider is called.
    assert _files(prepare_audio_for_route(_portal(route), [_message("two", big)])) == [[b"s" * 50]]
    # Not an MP4: re-encoded. Cannot fit: stays frames, beside a clip that can.
    ((first,),) = _files(prepare_audio_for_route(route, [_message("x", movie, huge)]))
    assert first.startswith(b"s")
    # The rest of the request counts too: a long chat leaves less room for the clip.
    monkeypatch.setattr(native_video, "_NOUS_LIMITS", (50, 1100))
    chat = [{"role": "user", "content": "y" * 1000}]
    clip_room = [_files(prepare_audio_for_route(_portal(route), [*chat[:n], _message("x", big)])[n:]) for n in (0, 1)]
    assert clip_room == [[[b"s" * 50]], [[]]]


def test_history_already_sent_is_repeated_exactly_until_a_new_clip_needs_its_room(route, tmp_path, monkeypatch):
    monkeypatch.setattr(native_video, "_size_wanted", lambda path: len(open(path, "rb").read()))
    first, second, third = (tmp_path / n for n in ("1.mp4", "2.mp4", "3.mp4"))
    first.write_bytes(b"1" * 40)
    second.write_bytes(b"2" * 40)
    third.write_bytes(b"3" * 90)
    one, two, three = _message("one", first), _message("two", second), _message("three", third)
    alone = prepare_audio_for_route(route, [one])
    first.write_bytes(b"overwritten")
    assert prepare_audio_for_route(route, [one, two])[:1] == alone  # both fit: the first is untouched
    crowded = prepare_audio_for_route(route, [one, two, three])
    assert _files(crowded) == [[], [], [b"3" * 90]]  # the newest wins; the others go back to frames together
    assert prepare_audio_for_route(route, [one, two, three, {"role": "user", "content": "and?"}])[:3] == crowded

    fork = SimpleNamespace(**{k: v for k, v in vars(route).items() if not k.startswith("_")})
    native_video.inherit_videos(fork, route)
    third.unlink()
    assert prepare_audio_for_route(fork, [one, two, three]) == crowded


def _refusal(status, text="content part type \"video_url\" is not supported"):
    error = RuntimeError(text)
    error.status_code = status
    return error


def test_only_a_refusal_of_the_video_turns_it_off(route, tmp_path):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"A")
    history = [_message("what happens?", clip)]
    assert not native_video.recover_video_refused(route, _refusal(400))  # nothing sent yet: not ours
    prepare_audio_for_route(route, history)
    assert not native_video.recover_video_refused(route, _refusal(500))
    assert not native_video.recover_video_refused(route, _refusal(400, "maximum context length is 8192 tokens"))
    prepare_audio_for_route(route, [{"role": "user", "content": "no clip in this request"}])
    assert not native_video.recover_video_refused(route, _refusal(400))

    prepare_audio_for_route(route, history)
    assert native_video.recover_video_refused(route, _refusal(413, "too big"))  # this clip goes as frames
    later = tmp_path / "b.mp4"
    later.write_bytes(b"B")
    assert _files(prepare_audio_for_route(route, [*history, _message("and this?", later)])) == [[], [b"B"]]
    assert native_video.recover_video_refused(route, _refusal(400))
    assert _files(prepare_audio_for_route(route, history)) == [[]]
    assert not native_video.recover_video_refused(route, _refusal(400))  # the frames request failing is a real error
    elsewhere = SimpleNamespace(**{**vars(route), "base_url": "https://other.example/v1"})
    assert _files(prepare_audio_for_route(elsewhere, history)) == [[b"A"]]


def test_a_video_is_not_priced_by_its_base64():
    from agent.chat_completion_helpers import estimate_request_context_tokens

    def cost(size):
        return estimate_request_context_tokens([{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + "A" * size}}]}])

    assert 0 < cost(10) == cost(4_000_000)


def test_the_route_entry_at_the_agent_base_url_declares_audio_and_video(monkeypatch):
    """The endpoint the agent runs on supplies audio/video capability; saved ``model.base_url`` does not."""
    import copy

    from agent import audio_eviction_policy

    url = "http://fallback.example.test:8000/v1"
    cfg = {
        "model": {"provider": "custom", "base_url": "http://saved.example.test:8000/v1"},
        "custom_providers": [{
            "name": "fallback", "base_url": url,
            "models": {"sees-audio": {"supports_audio": True, "supports_video": True}},
        }],
    }
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    agent = SimpleNamespace(provider="custom", model="sees-audio", base_url=url,
                            requested_provider="", api_mode="chat_completions")
    assert native_video.route_takes_video(agent, cfg) is True

    messages = [{"role": "user", "content": [
        {"type": "text", "text": "listen"},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
    ]}]
    sent = audio_eviction_policy.prepare_audio_for_route(agent, copy.deepcopy(messages))
    assert any(part.get("type") == "input_audio" for part in sent[0]["content"])

    agent.base_url = "http://text-only.example.test:8000/v1"
    assert native_video.route_takes_video(agent, cfg) is False
