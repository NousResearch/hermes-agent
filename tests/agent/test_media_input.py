"""Native audio/video user-turn parts (agent/media_input.py): wire shape and context pricing."""

import asyncio
import shutil
import subprocess
from unittest.mock import AsyncMock, patch

import pytest

from agent import media_input as mi
from agent import secret_scope
from agent.model_metadata import estimate_messages_tokens_rough
from agent.runtime_scope import bind_state, scope_for_profile
from agent.transports import video_read
from terminal_backends import env_passthrough
from tools.vision_tools_video_prep import _run_cancellable_subprocess

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, stdin=subprocess.DEVNULL)


@pytest.fixture
def clips(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", shutil.which)
    audio, video = tmp_path / "note.ogg", tmp_path / "clip.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=f=440:d=3", "-c:a", "libvorbis", str(audio))
    _ffmpeg("-f", "lavfi", "-i", "color=c=blue:s=160x90:d=4:r=10", "-f", "lavfi", "-i", "sine=f=660:d=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video))
    return audio, video


@needs_ffmpeg
def test_turn_carries_audio_and_a_labelled_video_group(clips):
    audio, video = clips
    parts, skipped = mi.build_native_media_parts("what is this?", audio_paths=[str(audio)], video_paths=[str(video)])

    assert skipped == []
    head, clip, label, *rest = parts
    # The typed text keeps one hint line per clip, so the saved row and tools still see the paths.
    assert head["text"].startswith("what is this?\n\n")
    assert f"[Audio attached at: {audio} | 3.0s]" in head["text"]
    assert f"[Video attached at: {video} | 4.0s]" in head["text"]
    # Audio rides as a Chat Completions input_audio part; OGG is converted to a format every route takes.
    assert clip["type"] == "input_audio" and clip["input_audio"]["format"] in {"mp3", "wav"}
    # The video is a labelled group: label, frames in order, then its soundtrack.
    assert label["text"].startswith(f"{mi.VIDEO_GROUP_LABEL_PREFIX}{video} | 8 frames")
    assert [p["type"] for p in rest] == ["image_url"] * 8 + ["input_audio"]


@needs_ffmpeg
def test_audio_is_priced_by_duration_not_base64(clips):
    audio, _ = clips
    parts, _ = mi.build_native_media_parts("", audio_paths=[str(audio)])
    payload = len(parts[1]["input_audio"]["data"])

    estimate = estimate_messages_tokens_rough([{"role": "user", "content": parts}])

    # A 3 s clip is ~30 context tokens; counting its base64 as text would be payload/4.
    assert estimate < 200 < payload // 4


@needs_ffmpeg
def test_audio_file_with_cover_art_is_audio_not_video(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", shutil.which)
    song, cover, tagged = tmp_path / "song.m4a", tmp_path / "cover.png", tmp_path / "tagged.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=f=440:d=2", "-c:a", "aac", str(song))
    _ffmpeg("-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", "-frames:v", "1", str(cover))
    _ffmpeg("-i", str(song), "-i", str(cover), "-map", "0", "-map", "1", "-c", "copy",
            "-disposition:v:0", "attached_pic", str(tagged))

    # Embedded cover art is a one-frame "video" stream flagged attached_pic: still an audio file.
    assert mi.media_kind(tagged) == "audio"


def test_main_model_supports_audio_override_stays_on_the_main_model(monkeypatch):
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *a, **k: None)
    cfg = {"model": {"default": "gpt-6.3-astra", "provider": "openai-codex", "supports_audio": True}}

    # The ``model:`` block describes the main model; a fallback or switched route keeps its own verdict.
    assert mi.decide_media_input_mode("audio", "openrouter", "anthropic/claude-sonnet-4", cfg) == "text"
    assert mi.decide_media_input_mode("audio", "openai-codex", "gpt-6.3-astra", cfg) == "native"


def _wav(path, seconds: float, rate: int = 8000) -> None:
    import wave

    with wave.open(str(path), "wb") as w:  # 8 kHz 8-bit mono: 25 minutes is only 12 MB
        w.setnchannels(1), w.setsampwidth(1), w.setframerate(rate)
        w.writeframes(b"\x80" * int(seconds * rate))


def test_clip_length_is_checked_without_ffprobe(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", lambda name: None)
    long_wav, short_wav, ogg = tmp_path / "long.wav", tmp_path / "short.wav", tmp_path / "note.ogg"
    _wav(long_wav, 25 * 60)
    _wav(short_wav, 3)
    ogg.write_bytes(b"OggS" + b"\0" * 4096)

    parts, skipped = mi.build_native_media_parts("", audio_paths=[str(long_wav), str(short_wav), str(ogg)])

    # A low-rate WAV under the byte cap is still timed from its header; anything else is refused, never cut.
    assert skipped == [(str(long_wav), "the clip is 25m00s, over the model's 20-minute limit"),
                       (str(ogg), "could not check the clip length")]
    assert f"[Audio attached at: {short_wav} | 3.0s]" in parts[0]["text"]
    assert [p["type"] for p in parts] == ["text", "input_audio"]


def test_an_unreadable_clip_is_skipped_not_fatal(tmp_path, monkeypatch):
    import pathlib

    monkeypatch.setattr(mi, "_probe", lambda p: mi._Probe(3.0, False, True))
    locked, ok = tmp_path / "locked.wav", tmp_path / "ok.wav"
    _wav(locked, 3)
    _wav(ok, 3)
    real_read = pathlib.Path.read_bytes

    def read_bytes(self):
        if self.name == "locked.wav":
            raise PermissionError(13, "Permission denied", str(self))
        return real_read(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)
    parts, skipped = mi.build_native_media_parts("", audio_paths=[str(locked), str(ok)])

    assert skipped == [(str(locked), "the file could not be read")]
    assert [p["type"] for p in parts] == ["text", "input_audio"]


def _wav_b64(seconds: int, byte_rate: int = 32_000) -> str:
    import base64
    import struct

    data = b"\1" * (seconds * byte_rate)
    head = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, byte_rate // 2, byte_rate, 2, 16) + b"data" + struct.pack("<I", len(data))
    return base64.b64encode(head + data).decode("ascii")


def test_tool_result_audio_is_counted_in_responses_output_and_tool_envelopes():
    from agent.model_metadata import estimate_messages_tokens_rough

    clip = {"type": "input_audio", "audio_url": "data:audio/wav;base64," + _wav_b64(60)}
    output_item = {"type": "function_call_output", "call_id": "c1", "output": [clip]}
    envelope = {"role": "tool", "tool_call_id": "c1", "content": {
        "_multimodal": True, "text_summary": "[video_read 0-60s]", "content": [{"type": "text", "text": "x"}, clip]}}

    # A minute of audio is ~600 context tokens wherever the clip rides, never 0.
    assert mi.audio_context_tokens(output_item) == mi.audio_context_tokens(envelope) == 600
    assert estimate_messages_tokens_rough([output_item]) >= 600


def test_context_estimate_and_audio_budget_share_one_duration():
    import base64

    from agent.audio_eviction_policy import _clips

    # No recorded probe (another process), no readable MP3 frame header: the size alone says 2 minutes.
    raw = b"\1" * (2 * 60 * 8_000)
    msg = {"role": "user", "content": [
        {"type": "text", "text": "listen\n\n[Audio attached at: /c/talk.mp3 | 8m00s]"},
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": "mp3"}}]}

    (clip,) = _clips([msg])
    # The turn's hint states the probed 8 minutes; the budget and the token estimate both use it.
    assert clip.known and clip.seconds == 480
    assert mi.audio_context_tokens(msg) == 480 * 10


def test_main_audio_override_survives_the_runtime_model_name_cleanup():
    """``model.default: custom/x`` runs as ``x``; its supports_audio still applies to it."""
    from agent.media_input import decide_media_input_mode

    cfg = {"model": {"provider": "custom", "default": "custom/audio-model", "supports_audio": True,
                     "base_url": "http://127.0.0.1:9/v1"}}
    assert decide_media_input_mode("audio", "custom", "audio-model", cfg, api_mode="chat_completions") == "native"


def test_video_goes_to_a_seeing_main_model_even_with_an_auxiliary_vision_backend(monkeypatch):
    """auxiliary.vision describes images; it never decides where a video goes."""
    from agent import image_routing
    from agent.media_input import decide_media_input_mode

    monkeypatch.setattr(image_routing, "_lookup_supports_vision", lambda *a, **k: True)
    cfg = {"auxiliary": {"vision": {"provider": "nous", "model": "google/gemini-3.8-flash"}}}
    assert image_routing.decide_image_input_mode("openai-api", "gpt-6.3-astra", cfg) == "text"
    assert decide_media_input_mode("video", "openai-api", "gpt-6.3-astra", cfg, api_mode="codex_responses") == "native"


@pytest.fixture(params=["unscoped", "scoped"])
def multiplex_media_scope(request, monkeypatch, tmp_path):
    secrets = {"CUSTOM_PASSTHROUGH_KEY": "routed", "SCOPED_ONLY_KEY": "scoped"}
    monkeypatch.setattr(env_passthrough, "_allowed_env_vars", set())
    assert not env_passthrough.register_env_passthrough(secrets)
    monkeypatch.setenv("CUSTOM_PASSTHROUGH_KEY", "launch")
    monkeypatch.setenv("OPENAI_API_KEY", "provider")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot")
    monkeypatch.setenv("BUZZ_MANAGED_AGENT", "1")
    monkeypatch.setenv("BUZZ_PRIVATE_KEY", "private")

    secret_scope.set_multiplex_active(True)
    request.addfinalizer(lambda: secret_scope.set_multiplex_active(False))
    if request.param == "scoped":
        with bind_state(scope_for_profile(tmp_path), secrets=secrets):
            yield str(tmp_path)
    else:
        assert secret_scope.current_secret_scope() is None
        yield None


def _capture_runner_env(runner) -> dict[str, str]:
    cmd = ["ffprobe", "-version"]
    if runner is _run_cancellable_subprocess:
        with patch("asyncio.create_subprocess_exec") as spawn:
            spawn.return_value.communicate = AsyncMock(return_value=(b"", b""))
            asyncio.run(runner(cmd, timeout=5))
    else:
        with patch("subprocess.run") as spawn:
            runner(cmd)
    return spawn.call_args.kwargs["env"]


@pytest.mark.parametrize("runner", [mi._run, video_read._run, _run_cancellable_subprocess],
                         ids=["media_input", "video_read", "video_prep"])
def test_media_runners_isolate_subprocess_env_under_multiplex(multiplex_media_scope, runner):
    env = _capture_runner_env(runner)
    assert "PATH" in env
    if multiplex_media_scope:
        assert env["HERMES_HOME"] == multiplex_media_scope
    assert env.keys().isdisjoint({
        "CUSTOM_PASSTHROUGH_KEY", "SCOPED_ONLY_KEY", "OPENAI_API_KEY",
        "TELEGRAM_BOT_TOKEN", "BUZZ_MANAGED_AGENT", "BUZZ_PRIVATE_KEY",
    })
