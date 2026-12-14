"""Native audio/video user-turn parts (agent/media_input.py): wire shape and context pricing."""

import shutil
import subprocess

import pytest

from agent import media_input as mi
from agent.model_metadata import estimate_messages_tokens_rough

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

