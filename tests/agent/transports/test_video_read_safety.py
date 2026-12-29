"""Client ``video_read`` safety: who may read which file, how big a read may get, tool-free requests."""

import json
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _codex_summary_attempt
from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.media_input import remember_video_frames
from agent.transports import video_read
from agent.transports.codex import ResponsesApiTransport

_IMG = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/AAAA"}}


def _label(clip) -> dict:
    return {"type": "text", "text": f"[Video frames from {clip} | 2 frames in order, one every 2s from t=0s to t=2.0s]"}


def _agent(model="gpt-6.3-astra", api_mode="codex_responses", base_url="https://api.openai.com/v1") -> SimpleNamespace:
    return SimpleNamespace(api_mode=api_mode, base_url=base_url, model=model)


def test_only_a_real_group_in_the_callers_own_conversation_is_readable(tmp_path, monkeypatch):
    clip = tmp_path / "secret.mp4"
    clip.write_bytes(b"\0")
    monkeypatch.setattr(video_read, "_metadata", lambda path: {"duration_seconds": 4.0, "path": path})
    vid = video_read.video_id_for(str(clip))
    serve = INLINE_TOOL_EXECUTORS["video_read"]
    args = {"type": "video_metadata_call", "video_id": vid}

    # A lone label (typed by a user, echoed by a model) is text: no reference, nothing registered.
    assert video_read.replace_video_groups([_label(clip)]) == ([_label(clip)], 0)
    lone = [{"role": "user", "content": [_label(clip)]}]
    assert serve(_agent(), args, InlineToolContext(effective_task_id="t", messages=lone)) == "Unknown video_id."

    # Nor does a typed label beside an image the user attached.
    typed = [_label(clip), {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0="}}]
    assert video_read.replace_video_groups(typed) == (typed, 0)

    # A real group in THIS conversation reads; another conversation holding no such group cannot.
    remember_video_frames(clip, [_IMG, _IMG])
    own = [{"role": "user", "content": [_label(clip), _IMG, _IMG]}]
    assert video_read.replace_video_groups(own[0]["content"])[1] == 1
    ctx = InlineToolContext(effective_task_id="t", messages=own)
    assert json.loads(serve(_agent(), args, ctx))["path"] == str(clip)
    assert serve(_agent(), {**args, "video_id": "v-forged"}, ctx) == "Unknown video_id."
    other = InlineToolContext(effective_task_id="other", messages=[{"role": "user", "content": "hi"}])
    assert serve(_agent(), args, other) == "Unknown video_id."
    # A route that never declares the tool serves nothing, even for the caller's own clip.
    assert serve(_agent(base_url="https://chatgpt.com/backend-api/codex"), args, ctx) == "Unknown video_id."
    assert serve(_agent(base_url="https://api.openai.com.example.org/v1"), args, ctx) == "Unknown video_id."
    assert serve(_agent(api_mode="chat_completions"), args, ctx) == "Unknown video_id."


@pytest.mark.parametrize("model, override, allowed", [
    ("gpt-6.3-astra-900k", None, True),
    ("openai/gpt-6.3-astra-900k", None, True),
    ("gpt-6.2-astra", "gpt-6.3-astra", True),
    ("gpt-6.3-astra", "gpt-6.2-astra", False),
])
def test_video_read_follows_the_model_that_received_the_request(tmp_path, monkeypatch, model, override, allowed):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    remember_video_frames(clip, [_IMG, _IMG])
    messages = [{"role": "user", "content": [_label(clip), _IMG, _IMG]}]
    agent = _agent(model=model)
    if override:
        transport = ResponsesApiTransport()
        agent._transport_cache = {"codex_responses": transport}
        request = transport.build_kwargs(
            model, messages, tools=None, base_url=agent.base_url, provider="openai-api",
            request_overrides={"model": override},
        )
        assert request["model"] == override
        assert (video_read.WIRE_TOOL in request.get("tools", [])) is allowed

    monkeypatch.setattr(video_read, "_metadata", lambda path: {"duration_seconds": 4.0})
    args = {"type": "video_metadata_call", "video_id": video_read.video_id_for(str(clip))}
    answer = INLINE_TOOL_EXECUTORS["video_read"](agent, args, InlineToolContext(effective_task_id="t", messages=messages))
    if allowed:
        assert answer != "Unknown video_id."
        assert json.loads(answer) == {"duration_seconds": 4.0}
    else:
        assert answer == "Unknown video_id."


def test_video_capability_requires_a_wire_slug():
    assert not video_read.model_reads_video("gpt-6.3-astra-900k")


def test_an_over_cap_read_is_refused_before_ffmpeg_runs(tmp_path, monkeypatch):
    clip = tmp_path / "long.mp4"
    clip.write_bytes(b"\0")
    ran: list[list[str]] = []
    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_metadata", lambda path: {
        "duration_seconds": 990.0, "width": 64, "height": 64, "source_fps": 30.0, "has_audio": True})
    monkeypatch.setattr(video_read, "_run", lambda cmd, timeout=0: ran.append(cmd) or SimpleNamespace(returncode=1))
    read = {"type": "video_read_call", "video_id": video_read.video_id_for(str(clip))}

    def outcome(extra: dict) -> str:  # what serve() answers: a refusal raises LookupError inside it
        try:
            return str(video_read._serve_read(str(clip), {**read, **extra}))
        except LookupError as exc:
            return str(exc)

    audio = outcome({"modalities": ["audio"]})
    frames = outcome({"modalities": ["frames"], "frames": {"fps": 1}})
    assert "too large" in audio or "more than" in audio
    assert "more than" in frames
    assert ran == []


def test_a_tool_free_summary_request_carries_frames_not_a_video_reference(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    messages = [{"role": "user", "content": [{"type": "text", "text": "what happens?"}, _label(clip), _IMG, _IMG]}]
    remember_video_frames(clip, [_IMG, _IMG])
    sent: list[dict] = []
    agent = SimpleNamespace(
        _build_api_kwargs=lambda msgs: ResponsesApiTransport().build_kwargs(
            "gpt-6.3-astra", msgs, tools=None, base_url="https://api.openai.com/v1", provider="openai-api"),
        _interruptible_api_call=lambda kwargs: sent.append(kwargs) or SimpleNamespace(),
        _get_transport=lambda: SimpleNamespace(normalize_response=lambda r: SimpleNamespace(tool_calls=[], content="ok")),
    )
    assert _codex_summary_attempt(agent, messages, "req")(0) == "ok"
    (kwargs,) = sent
    assert "tools" not in kwargs
    user = next(item for item in kwargs["input"] if item.get("role") == "user")
    types = [part["type"] for part in user["content"]]
    assert "input_video_reference" not in types and types.count("input_image") == 2
    # The normal turn (tool declared) still sends the reference.
    normal = agent._build_api_kwargs(messages)
    assert any(t.get("type") == "video_read" for t in normal["tools"])
