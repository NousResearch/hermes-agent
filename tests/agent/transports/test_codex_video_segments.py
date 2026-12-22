"""Targeted reads of a Codex attachment, without native video items (#169919)."""

import base64
import io
import json
import re
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agent import media_input
from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.transports import video_read
from agent.transports.codex import ResponsesApiTransport
from agent.turn_context import _reset_per_turn_agent_state

_ROUTE = dict(provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex", is_codex_backend=True)
_SESSION = "chat-a"
_MODEL = "gpt-6.3-astra"
_TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]


def _request(messages, *, model=_MODEL, tools=_TOOLS, session_id=_SESSION, **overrides):
    transport = ResponsesApiTransport()
    request = transport.build_kwargs(model, messages, tools=tools, session_id=session_id, **(_ROUTE | overrides))
    transport.preflight_kwargs(request)
    return request


def _agent(session_id=_SESSION):
    agent = SimpleNamespace(**_ROUTE, model=_MODEL, api_mode="codex_responses", tools=_TOOLS, session_id=session_id,
                            _tool_guardrails=SimpleNamespace(reset_for_turn=lambda: None), _memory_store=None,
                            _compression_warning=None, max_iterations=10, platform="cli")
    _reset_per_turn_agent_state(agent)
    return agent


def _read(agent, messages, args):
    ctx = InlineToolContext(effective_task_id="turn", messages=messages)
    return INLINE_TOOL_EXECUTORS["video_read"](agent, args, ctx)


def _brightness(part):
    image = part["image_url"]
    url = image["url"] if isinstance(image, dict) else image
    data = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as frame:
        return frame.convert("L").getpixel((0, 0))


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="needs ffmpeg and ffprobe")
def test_codex_can_revisit_a_flash_missed_by_the_overview(tmp_path, monkeypatch):
    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    monkeypatch.setattr(video_read, "_tool", shutil.which)
    clip = tmp_path / "flash.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=24:d=2",
        "-f", "lavfi", "-i", "sine=duration=2", "-c:a", "aac",
        "-vf", "negate=enable='between(n,35,37)'", "-c:v", "mpeg4", str(clip),
    ], check=True, stdin=subprocess.DEVNULL)
    parts, skipped = media_input.build_native_media_parts("When is the flash?", video_paths=[clip], session_id=_SESSION)
    assert not skipped
    messages = [{"role": "user", "content": parts}]
    request = _request(messages)
    overview = request["input"][-1]["content"]
    images = [p for p in overview if p["type"] == "input_image"]
    assert len(images) == 4 and all(_brightness(p) < 10 for p in images)
    assert overview[-1]["type"] == "input_audio"
    assert [t["name"] for t in request["tools"] if t["type"] == "function"].count("video_read") == 1
    (vid,) = re.findall(r"video_id=([\w-]+)", overview[1]["text"])
    args = dict(video_id=vid, start_seconds=1, end_seconds=2, fps=24)
    messages.append({"role": "assistant", "tool_calls": [{
        "id": "call_flash", "type": "function", "function": {"name": "video_read", "arguments": json.dumps(args)},
    }]})
    result = _read(_agent(), messages, args)
    assert result["_multimodal"]
    messages.append({"role": "tool", "tool_call_id": "call_flash", "content": result["content"]})
    replay = _request(messages)
    assert replay["input"][-3]["content"] == overview
    call, output = replay["input"][-2:]
    assert (call["type"], output["type"]) == ("function_call", "function_call_output")
    assert call["call_id"] == output["call_id"] == "call_flash"
    frames = output["output"]
    assert len(frames) == 48
    assert [label["text"] for label, frame in zip(frames[::2], frames[1::2]) if _brightness(frame) > 240] == [
        "1.458s", "1.500s", "1.542s",
    ]


@pytest.fixture
def cue(tmp_path, monkeypatch):
    if not all(map(shutil.which, ("ffmpeg", "ffprobe"))):
        pytest.skip("needs ffmpeg and ffprobe")
    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    monkeypatch.setattr(video_read, "_tool", shutil.which)
    clip = tmp_path / "cue.mp4"
    # A tone starts at 1s, halfway through the requested window, and continues beyond it.
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=24:d=2",
        "-f", "lavfi", "-i", "sine=duration=2:sample_rate=16000", "-af", "volume=0:enable='lt(t,1)'",
        "-c:a", "aac", "-c:v", "mpeg4", str(clip),
    ], check=True, stdin=subprocess.DEVNULL)
    return clip


def _attachment(clip, *, include_audio=True):
    parts = media_input.prepare_video(clip, include_audio=include_audio, session_id=_SESSION).parts
    (vid,) = re.findall(r"video_id=([\w-]+)", parts[0]["text"])
    return [{"role": "user", "content": parts}], vid


def test_segment_replays_only_the_requested_sound_alongside_frames(cue):
    messages, vid = _attachment(cue)
    args = dict(video_id=vid, start_seconds=0.5, end_seconds=1.5, fps=4, media="both")
    result = _read(_agent(), messages, args)
    assert isinstance(result, dict), result
    messages.append({"role": "assistant", "tool_calls": [{
        "id": "call_cue", "type": "function", "function": {"name": "video_read", "arguments": json.dumps(args)},
    }]})
    messages.append(make_tool_result_message("video_read", result["content"], "call_cue"))
    request = _request(messages)
    reader = next(t for t in request["tools"] if t.get("name") == "video_read")
    assert "both" in reader["parameters"]["properties"]["media"]["enum"]
    output = request["input"][-1]
    assert (output["type"], output["call_id"]) == ("function_call_output", "call_cue")
    *frames, label, audio = output["output"]
    assert [p["type"] for p in frames] == ["input_text", "input_image"] * 4
    assert label["type"] == "input_text" and "0.500s" in label["text"]
    assert audio["type"] == "input_audio"
    with wave.open(io.BytesIO(base64.b64decode(audio["audio_url"].split(",", 1)[1]))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (16000, 1, 2, 16000)
        pcm = memoryview(wav.readframes(16000)).cast("h")
        assert max(map(abs, pcm[:6000])) < 50 and max(map(abs, pcm[-5000:])) > 1000


def test_audio_only_skips_frame_decoding_and_respects_the_shared_budget(cue, monkeypatch):
    messages, vid = _attachment(cue)
    args = dict(video_id=vid, start_seconds=1, end_seconds=2, media="audio")
    agent = _agent()
    with monkeypatch.context() as m:
        m.setattr(video_read, "_frames", lambda *a, **k: pytest.fail("decoded frames for audio alone"))
        result = _read(agent, messages, args)
        assert isinstance(result, dict), result
        assert [p["type"] for p in result["content"]] == ["text", "input_audio"]
        audio_size = len(result["content"][1]["input_audio"]["data"])
        assert "unavailable" in _read(agent, messages, args | dict(start_seconds=3, end_seconds=4))
    monkeypatch.setattr(video_read, "_SEGMENT_BYTES", audio_size)
    assert "too large" in _read(agent, messages, args | dict(media="both", fps=1))
    monkeypatch.setattr(video_read, "_SEGMENT_BYTES", audio_size - 1)
    assert "too large" in _read(agent, messages, args)
    assert "limit" in _read(agent, messages, args)


def test_visual_only_attachment_cannot_be_upgraded_to_audio(cue, monkeypatch):
    messages, vid = _attachment(cue, include_audio=False)
    args = dict(video_id=vid, start_seconds=1, end_seconds=2, media="audio")
    result = _read(_agent(), messages, args | dict(media="both", fps=1))
    assert [p["type"] for p in result["content"]] == ["text", "image_url", "text"]
    monkeypatch.setattr(video_read, "_run", lambda *a, **k: pytest.fail("disabled audio reached decoder"))
    assert "unavailable" in _read(_agent(), messages, args)
    forged = vid.replace("v-", "v-a-", 1)
    label = messages[0]["content"][0]
    label["text"] = label["text"].replace(vid, forged)
    assert _read(_agent(), messages, args | {"video_id": forged}) == "Unknown video_id."


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="needs ffmpeg and ffprobe")
def test_seek_between_source_frames_preserves_output_timestamps(tmp_path, monkeypatch):
    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    monkeypatch.setattr(video_read, "_tool", shutil.which)
    clip = tmp_path / "slow.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=1:d=4",
        "-vf", "negate=enable='eq(n,2)'", "-c:v", "mpeg4", str(clip),
    ], check=True, stdin=subprocess.DEVNULL)
    content = media_input.prepare_video(clip, include_audio=False, session_id=_SESSION).parts
    messages = [{"role": "user", "content": content}]
    args = dict(video_id=video_read.segment_id(clip, _SESSION), start_seconds=0.5, end_seconds=2.5, fps=10)
    frames = _read(_agent(), messages, args)["content"]
    white = [label["text"] for label, frame in zip(frames[::2], frames[1::2]) if _brightness(frame) > 240]
    assert white == ["2.000s", "2.100s", "2.200s", "2.300s", "2.400s"]
    messages, vid = _attachment(clip)
    both = _read(_agent(), messages, args | dict(video_id=vid, media="both"))
    assert both["content"][:-1] == frames
    assert "audio unavailable" in both["content"][-1]["text"]


@pytest.fixture
def attachment(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    frame = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/AAAA"}}
    monkeypatch.setattr(media_input, "_require_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(media_input, "_probe", lambda path: SimpleNamespace(duration=6, has_audio=False))
    monkeypatch.setattr(media_input, "_extract_frames", lambda *a: ([frame], 1))
    messages, vid = _attachment(clip)
    return clip, messages, dict(video_id=vid, start_seconds=1, end_seconds=2, fps=24)


@pytest.mark.parametrize("other_session", ["chat-b", None, "", "  "])
def test_forwarded_label_and_unrelated_image_do_not_authorize_a_read(attachment, other_session, monkeypatch):
    _, messages, args = attachment
    forwarded = [{"role": "user", "content": [
        messages[0]["content"][0], {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]
    monkeypatch.setattr(video_read, "_tool", lambda name: pytest.fail("foreign attachment reached decoder"))
    assert any(t.get("name") == "video_read" for t in _request(messages)["tools"])
    request = _request(forwarded, session_id=other_session, cache_scope_id=_SESSION)
    assert not any(t.get("name") == "video_read" for t in request["tools"])
    assert _read(_agent(other_session), forwarded, args) == "Unknown video_id."


def test_untrusted_path_is_not_probed_before_authentication(attachment, monkeypatch):
    clip, messages, args = attachment
    other = clip.with_name("untrusted.mp4")
    label = messages[0]["content"][0]
    label["text"] = label["text"].replace(str(clip), str(other))
    original = Path.stat

    def checked_stat(path, *a, **kw):
        if path == other:
            pytest.fail("looked up an unauthenticated path")
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "stat", checked_stat)
    assert video_read.segment_tool(messages, _SESSION) is None
    assert video_read.serve_segment(args, messages, _SESSION) == "Unknown video_id."


def test_segment_reads_are_bound_to_the_route_and_attached_file(attachment):
    clip, messages, args = attachment

    def offered(history, **opts):
        return any(t.get("name") == "video_read" for t in _request(history, **opts).get("tools", []))

    assert offered(messages)
    assert not offered(messages, tools=[])
    assert not offered(messages, model="gpt-6.2-sol")
    assert not offered(messages, base_url="https://example.org/backend-api/codex")
    native = _request(messages, is_codex_backend=False, provider="openai-api", base_url="https://api.openai.com/v1")
    assert [t for t in native["tools"] if t.get("type") == "video_read"] == [video_read.WIRE_TOOL]
    assert not any(t.get("name") == "video_read" for t in native["tools"])
    assert native["input"][-1]["content"][-1]["type"] == "input_video_reference"
    assert not offered([{"role": "user", "content": messages[0]["content"][:1]}])
    agent = _agent()
    with video_read.frames_only():
        assert not offered(messages)
        assert _read(agent, messages, args) == "Unknown video_id."
    assert _read(agent, [], args) == "Unknown video_id."
    assert _read(agent, messages, args | {"video_id": str(clip)}) == "Unknown video_id."
    clip.write_bytes(b"another video")
    assert not offered(messages)
    assert _read(agent, messages, args) == "Unknown video_id."
    clip.unlink()
    assert not offered(messages)


def test_segment_refuses_a_swap_between_lookup_and_open(attachment, monkeypatch):
    clip, messages, args = attachment
    replacement = clip.with_name("other.mp4")
    replacement.write_bytes(b"other")
    monkeypatch.setattr("agent.file_safety.raise_if_read_blocked", lambda path: replacement.replace(path))
    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_run", lambda *a, **k: pytest.fail("decoder saw an unverified file"))
    assert isinstance(_read(_agent(), messages, args), str)
    assert clip.read_bytes() == b"other"


@pytest.mark.platforms("linux", "macos")  # atomic replacement of an open file
@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("media", ["frames", "audio"])
def test_segment_decoder_never_reopens_a_replaced_path(attachment, monkeypatch, snapshot, media):
    clip, messages, args = attachment
    if snapshot:
        monkeypatch.setattr(video_read, "_PROC_FD", clip.parent / "no-proc")
    replacement = clip.with_name("other.mp4")
    replacement.write_bytes(b"other")
    seen = []

    def decode(cmd, **kwargs):
        replacement.replace(clip)
        source = Path(cmd[cmd.index("-i") + 1])
        if source.parent == Path("/proc/self/fd"):
            assert kwargs["pass_fds"] == (int(source.name),)
        seen.append(source.read_bytes())
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_run", decode)
    _read(_agent(), messages, args | dict(media=media))
    assert seen == [b"video"]


def test_segment_fallback_refuses_oversized_snapshot(attachment, monkeypatch):
    clip, messages, args = attachment
    monkeypatch.setattr(video_read, "_PROC_FD", clip.parent / "no-proc")
    monkeypatch.setattr(video_read, "_SEGMENT_SNAPSHOT_BYTES", 4)
    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_run", lambda *a, **k: pytest.fail("over-budget snapshot"))
    assert isinstance(_read(_agent(), messages, args), str)


@pytest.mark.parametrize("media", ["frames", "audio"])
def test_segment_decoder_only_accepts_self_contained_media(attachment, monkeypatch, media):
    _, messages, args = attachment
    commands = []
    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_run", lambda cmd, **kw: commands.append(cmd) or SimpleNamespace(returncode=1))
    assert isinstance(_read(_agent(), messages, args | dict(media=media)), str)
    (cmd,) = commands
    options = cmd[:cmd.index("-i")]
    assert options[options.index("-protocol_whitelist") + 1] == "file"
    formats = set(options[options.index("-format_whitelist") + 1].split(","))
    assert {"mov", "matroska"} <= formats
    assert not formats.intersection({"hls", "concat", "dash", "image2", "*"})


@pytest.mark.platforms("linux")
def test_segment_rejects_mutation_during_descriptor_read(attachment, monkeypatch):
    clip, messages, args = attachment
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("needs procfs")

    def decode(*params, **kwargs):
        assert kwargs["pass_fds"]
        clip.write_bytes(b"new content")
        return [1.0], ["data:image/jpeg;base64,AAAA"], "one frame"

    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_frames", decode)
    assert isinstance(_read(_agent(), messages, args), str)


@pytest.mark.parametrize("start,end,fps", [(4.1, 5.7, 20), (1.4, 2.2, 40)])
def test_fractional_32_frame_ranges_keep_the_hard_ffmpeg_limit(attachment, monkeypatch, start, end, fps):
    _, messages, args = attachment
    calls = []
    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0))
    _read(_agent(), messages, args | dict(start_seconds=start, end_seconds=end, fps=fps))
    (cmd,) = calls
    assert cmd[cmd.index("-frames:v") + 1] == "32"


def test_audio_read_limits_before_decode(attachment, monkeypatch):
    _, messages, args = attachment
    audio = dict(video_id=args["video_id"], start_seconds=32.4, end_seconds=64.4, media="audio")
    calls = []
    monkeypatch.setattr(video_read, "_tool", lambda name: name)
    monkeypatch.setattr(video_read, "_run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=1))
    for bad in [dict(end_seconds=64.4001), dict(fps=False), dict(media="both"), dict(path="other.mp4")]:
        assert "Specify" in _read(_agent(), messages, audio | bad)
    assert _read(_agent("chat-b"), messages, audio) == "Unknown video_id."
    assert not calls
    assert "unavailable" in _read(_agent(), messages, audio)
    (cmd,) = calls
    assert cmd[cmd.index("-t") + 1] == "32.000000"


def test_invalid_or_excessive_reads_never_start_a_decoder(attachment, monkeypatch):
    _, messages, args = attachment
    agent = _agent()
    calls = []
    monkeypatch.setattr(video_read, "_tool", lambda name: name)

    def decode(*params, **kwargs):
        calls.append(params)
        raise LookupError("decode failed")

    monkeypatch.setattr(video_read, "_frames", decode)
    for bad in [{"media": None}, {"media": True}, {"media": []}, {"media": "other"},
                {"fps": 0}, {"fps": True}, {"fps": float("nan")}, {"fps": 61}, {"start_seconds": -1},
                {"end_seconds": 1}, {"end_seconds": float("inf")}, {"end_seconds": 3}, {"path": "other.mp4"},
                {"start_seconds": 1.4, "end_seconds": 2.2001, "fps": 40},
                {"start_seconds": 4.1, "end_seconds": 5.7001, "fps": 20},
                {"end_seconds": 10**500}, {"fps": "24"}, {"video_id": []}, {"session_id": _SESSION}]:
        assert isinstance(_read(_agent(), messages, args | bad), str)
    for malformed in (None, [], "invalid", {}, 1):
        assert isinstance(_read(_agent(), messages, malformed), str)
    assert not calls
    for _ in range(4):
        assert _read(agent, messages, args) == "decode failed"
    assert "limit" in _read(agent, messages, args)
    assert len(calls) == 4
    _reset_per_turn_agent_state(agent)
    assert _read(agent, messages, args) == "decode failed"
