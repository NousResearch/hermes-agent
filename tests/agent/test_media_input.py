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


def _ogg_page(payload: bytes, *, header_type: int = 0, granule: int = 0, serial: int = 1, seq: int = 0) -> bytes:
    import struct

    segs = [255] * (len(payload) // 255) + ([len(payload) % 255] if len(payload) % 255 or not payload else [])
    return (
        b"OggS"
        + struct.pack("<BBqIIIB", 0, header_type, granule, serial, seq, 0, len(segs))
        + bytes(segs)
        + payload
    )


def _ogg_opus(path, seconds: float, *, pre_skip: int = 312, serial: int = 42) -> bytes:
    import struct

    opus_head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, pre_skip, 48_000, 0, 0)
    opus_tags = b"OpusTags" + struct.pack("<I", 4) + b"test" + struct.pack("<I", 0)
    granule = pre_skip + round(seconds * 48_000)
    raw = (
        _ogg_page(opus_head, header_type=0x02, granule=0, serial=serial, seq=0)
        + _ogg_page(opus_tags, header_type=0x00, granule=0, serial=serial, seq=1)
        + _ogg_page(b"\xf8\xff\xfe" * 32, header_type=0x04, granule=granule, serial=serial, seq=2)
    )
    path.write_bytes(raw)
    return raw


def test_google_ai_ultra_resolves_native_audio_and_video_from_models_dev(monkeypatch):
    registry = {
        "google": {
            "id": "google",
            "models": {
                "gemini-helium": {
                    "id": "gemini-helium",
                    "name": "Gemini Helium",
                    "attachment": True,
                    "modalities": {"input": ["text", "image", "audio", "video"], "output": ["text"]},
                    "limit": {"context": 1_048_576, "output": 65_536},
                },
            },
        },
    }
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda allow_network=True: registry)
    assert mi.lookup_supports_audio("google-ai-ultra", "gemini-helium") is True
    assert mi.decide_media_input_mode("audio", "google-ai-ultra", "gemini-helium", {}, api_mode="chat_completions") == "native"
    assert mi.decide_media_input_mode("video", "google-ai-ultra", "gemini-helium", {}, api_mode="chat_completions") == "native"


def test_audio_passthrough_formats_enables_ogg_only_on_native_gemini_routes():
    assert mi.audio_passthrough_formats("google-ai-ultra")[".ogg"] == "ogg"
    assert mi.audio_passthrough_formats("google-ai-ultra")[".oga"] == "ogg"
    assert mi.audio_passthrough_formats("gemini")[".ogg"] == "ogg"
    assert mi.audio_passthrough_formats("gemini", base_url="https://generativelanguage.googleapis.com/v1beta")[".ogg"] == "ogg"
    assert mi.audio_passthrough_formats("gemini", base_url="https://aiplatform.googleapis.com/v1beta1")[".ogg"] == "ogg"
    # OpenAI-compat subpath, third-party proxies, and non-Gemini routes stay wav/mp3 only.
    assert ".ogg" not in mi.audio_passthrough_formats("gemini", base_url="https://generativelanguage.googleapis.com/v1beta/openai")
    assert ".ogg" not in mi.audio_passthrough_formats("gemini", base_url="https://proxy.example.com/v1")
    for other in ("", "openai-codex", "openai", "openrouter", "nous", "vertex", "custom"):
        assert mi.audio_passthrough_formats(other) == {".wav": "wav", ".mp3": "mp3"}


def test_ogg_opus_passthrough_on_gemini_without_ffmpeg_or_ffprobe(tmp_path, monkeypatch):
    import base64

    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", lambda name: None)
    short_ogg = tmp_path / "voice.ogg"
    long_ogg = tmp_path / "too_long.ogg"
    raw = _ogg_opus(short_ogg, 3.25)
    _ogg_opus(long_ogg, 25 * 60)

    parts, skipped = mi.build_native_media_parts(
        "transcribe", audio_paths=[str(short_ogg), str(long_ogg)], provider="google-ai-ultra",
    )

    assert skipped == [(str(long_ogg), "the clip is 25m00s, over the model's 20-minute limit")]
    assert f"[Audio attached at: {short_ogg} | 3.2s]" in parts[0]["text"]
    assert parts[1]["type"] == "input_audio"
    assert parts[1]["input_audio"]["format"] == "ogg"
    assert base64.b64decode(parts[1]["input_audio"]["data"]) == raw

    # Same clip on a non-Gemini route refuses cleanly when ffmpeg is missing instead of sending ogg.
    non_gemini_parts, non_gemini_skipped = mi.build_native_media_parts(
        "transcribe", audio_paths=[str(short_ogg)], provider="openai-codex",
    )
    assert len(non_gemini_skipped) == 1 and "ffmpeg" in non_gemini_skipped[0][1]
    assert all(p.get("type") != "input_audio" for p in non_gemini_parts)


def test_ogg_seconds_rejects_multiplexed_chained_negative_and_non_ogg_payloads(tmp_path, monkeypatch):
    import struct

    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", lambda name: None)
    # Multiplexed Ogg (two BOS pages, e.g. Theora + Vorbis) must not be timed or passed through as audio/ogg.
    opus_head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, 312, 48_000, 0, 0)
    muxed = tmp_path / "muxed.ogg"
    muxed.write_bytes(
        _ogg_page(opus_head, header_type=0x02, granule=0, serial=1, seq=0)
        + _ogg_page(b"\x80theora" + b"\0" * 35, header_type=0x02, granule=0, serial=2, seq=0)
        + _ogg_page(b"\x00" * 32, header_type=0x04, granule=96_000, serial=1, seq=1)
    )
    assert mi._ogg_seconds(muxed) is None
    monkeypatch.setattr(mi, "_probe", lambda _p: mi._Probe(5.0, True, True))
    with pytest.raises(mi.MediaUnavailable, match="ffmpeg"):
        mi.prepare_audio(muxed, provider="google-ai-ultra")

    # Chained Ogg streams (different serials or reused serial) must return None so link 2 cannot bypass the 20m cap.
    chained = tmp_path / "chained.ogg"
    chained.write_bytes(_ogg_opus(tmp_path / "l1.ogg", 10.0, serial=1) + _ogg_opus(tmp_path / "l2.ogg", 25 * 60, serial=2))
    assert mi._ogg_seconds(chained) is None
    chained_same_serial = tmp_path / "chained_same.ogg"
    chained_same_serial.write_bytes(
        _ogg_opus(tmp_path / "s1.ogg", 5.0, serial=7) + _ogg_opus(tmp_path / "s2.ogg", 25 * 60, serial=7)
    )
    assert mi._ogg_seconds(chained_same_serial) is None

    # Negative signed 64-bit granule (e.g. -2) must not decode as a huge unsigned duration.
    neg_gran = tmp_path / "neg.ogg"
    neg_gran.write_bytes(
        _ogg_page(opus_head, header_type=0x02, granule=0, serial=9, seq=0)
        + _ogg_page(b"\x00" * 32, header_type=0x04, granule=-2, serial=9, seq=1)
    )
    assert mi._ogg_seconds(neg_gran) is None

    # A misnamed non-Ogg file with .ogg extension must not bypass ffmpeg as format="ogg".
    fake_ogg = tmp_path / "misnamed.ogg"
    fake_ogg.write_bytes(b"RIFF" + b"\0" * 128)
    monkeypatch.setattr(mi, "_probe", lambda _p: mi._Probe(2.0, False, True))
    with pytest.raises(mi.MediaUnavailable, match="ffmpeg"):
        mi.prepare_audio(fake_ogg, provider="google-ai-ultra")


def test_ogg_seconds_handles_vorbis_and_two_page_granule_minus_one_tail(tmp_path):
    import struct

    # Ogg/Vorbis pure-Python duration without ffprobe.
    vorbis_head = b"\x01vorbis" + struct.pack("<IBIiiiBB", 0, 1, 44_100, 0, 64_000, 0, 0xB8, 1)
    vorbis = tmp_path / "tone.ogg"
    vorbis.write_bytes(
        _ogg_page(vorbis_head, header_type=0x02, granule=0, serial=3, seq=0)
        + _ogg_page(b"\x00" * 32, header_type=0x04, granule=44_100 * 4, serial=3, seq=1)
    )
    assert mi._ogg_seconds(vorbis) == pytest.approx(4.0)

    # Large penultimate page + large granule=-1 EOS page (>64 KiB combined) still resolves duration.
    opus_head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, 312, 48_000, 0, 0)
    big_eos = tmp_path / "big_eos.ogg"
    big_eos.write_bytes(
        _ogg_page(opus_head, header_type=0x02, granule=0, serial=5, seq=0)
        + _ogg_page(b"\xaa" * 35_000, header_type=0x00, granule=312 + 5 * 48_000, serial=5, seq=1)
        + _ogg_page(b"\xbb" * 35_000, header_type=0x04, granule=-1, serial=5, seq=2)
    )
    assert mi._ogg_seconds(big_eos) == pytest.approx(5.0)


def test_ogg_duration_estimate_ignores_mp3_sync_bytes():
    import base64

    # 40 KB of Ogg payload containing MP3 sync bytes (0xFF 0xFB 0xE0 = 320 kbps MPEG-1 Layer III).
    raw = b"OggS" + (b"\xff\xfb\xe0\x00" * 10_000)
    part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": "ogg"}}
    assert 9.0 <= mi.audio_part_seconds_estimate(part) <= 11.0


@needs_ffmpeg
def test_real_ogg_clip_passes_through_on_gemini_without_running_ffmpeg(tmp_path, monkeypatch):
    import base64

    audio = tmp_path / "note.ogg"
    for codec in ("libopus", "libvorbis"):
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=3", "-c:a", codec, str(audio)],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
        if res.returncode == 0 and audio.is_file() and audio.stat().st_size > 0:
            break
    else:
        _ogg_opus(audio, 3.0)

    real_which = shutil.which
    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", lambda name: None if name == "ffmpeg" else real_which(name))

    parts, skipped = mi.build_native_media_parts("listen", audio_paths=[str(audio)], provider="google-ai-ultra")

    assert skipped == []
    assert parts[1]["type"] == "input_audio"
    assert parts[1]["input_audio"]["format"] == "ogg"
    assert base64.b64decode(parts[1]["input_audio"]["data"]) == audio.read_bytes()
