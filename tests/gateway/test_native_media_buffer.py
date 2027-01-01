"""Inbound audio files and videos ride the turn natively when the model takes them (per-session buffer)."""

import shutil
import struct
import subprocess
import wave
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key


def _make_runner(modes) -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")})
    runner.adapters = {}
    runner._model = "gpt-6.3-astra"
    runner._base_url = None
    runner._decide_image_input_mode = lambda **_: "native"
    runner._decide_media_input_modes = lambda **_: modes
    return runner


def _source(chat_id: str) -> SessionSource:
    return SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="private", user_name=f"u-{chat_id}")


def _event(source, path, mime, mtype) -> MessageEvent:
    return MessageEvent(text="what is in it?", message_type=mtype, source=source, media_urls=[path], media_types=[mime])


@pytest.mark.asyncio
async def test_native_audio_and_video_buffer_per_session_and_skip_path_note():
    from gateway.run_inbound_native_media import consume_native_media

    runner = _make_runner(("native", "native"))
    a, b = _source("chat-a"), _source("chat-b")
    text_a = await runner._prepare_inbound_message_text(
        event=_event(a, "/tmp/a.wav", "audio/wav", MessageType.AUDIO), source=a, history=[])
    text_b = await runner._prepare_inbound_message_text(
        event=_event(b, "/tmp/b.mp4", "video/mp4", MessageType.VIDEO), source=b, history=[])

    assert "audio file attachment" not in text_a and "video attachment" not in text_b
    assert consume_native_media(runner, build_session_key(a)) == {"audio": ["/tmp/a.wav"], "video": [], "video_audio": True}
    assert consume_native_media(runner, build_session_key(b)) == {"audio": [], "video": ["/tmp/b.mp4"], "video_audio": True}
    assert consume_native_media(runner, build_session_key(a)) == {}  # one-shot


@pytest.mark.asyncio
async def test_text_mode_keeps_path_notes_and_voice_notes_never_buffer():
    from gateway.run_inbound_native_media import consume_native_media

    runner = _make_runner(("text", "text"))
    src = _source("chat-a")
    text = await runner._prepare_inbound_message_text(
        event=_event(src, "/tmp/a.mp4", "video/mp4", MessageType.VIDEO), source=src, history=[])
    assert "[The user sent a video attachment" in text
    assert consume_native_media(runner, build_session_key(src)) == {}


def _wav(path, seconds=0.5):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", 0) for _ in range(int(16000 * seconds))))
    return str(path)


def test_turn_content_carries_audio_and_notes_skipped_clip(tmp_path):
    from gateway.run_inbound_native_media import native_media_run_content

    sent = []
    adapter = SimpleNamespace(send=lambda chat, text, metadata=None: sent.append(text) or "coro")
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(source=_source("chat-a"), _status_thread_metadata=None),
        _runner=SimpleNamespace(_delivery_adapter_for=lambda _s: adapter,
                                _prepend_inbound_media_file_notes=GatewayRunner._prepend_inbound_media_file_notes),
        _schedule=lambda coro, _msg: None,
    )
    good, missing = _wav(tmp_path / "ok.wav"), str(tmp_path / "gone.mp4")
    parts = native_media_run_content(turn, "listen", [], {"audio": [good], "video": [missing], "video_audio": True})

    assert isinstance(parts, list) and parts[0]["type"] == "text"
    assert f"[Audio attached at: {good} |" in parts[0]["text"]
    assert "[The user sent a video attachment" in parts[0]["text"] and "gone.mp4: the file is missing" in parts[0]["text"]
    assert [p["input_audio"]["format"] for p in parts if p["type"] == "input_audio"] == ["wav"]
    assert len(sent) == 1 and "gone.mp4" in sent[0]


def _ogg_opus_clip(path, seconds: float) -> str:
    import struct

    def _page(payload: bytes, *, header_type: int, granule: int, seq: int) -> bytes:
        segs = [255] * (len(payload) // 255) + ([len(payload) % 255] if len(payload) % 255 or not payload else [])
        return b"OggS" + struct.pack("<BBqIIIB", 0, header_type, granule, 42, seq, 0, len(segs)) + bytes(segs) + payload

    head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, 312, 48_000, 0, 0)
    tags = b"OpusTags" + struct.pack("<I", 4) + b"test" + struct.pack("<I", 0)
    path.write_bytes(
        _page(head, header_type=0x02, granule=0, seq=0)
        + _page(tags, header_type=0x00, granule=0, seq=1)
        + _page(b"\xf8\xff\xfe" * 16, header_type=0x04, granule=312 + round(seconds * 48_000), seq=2)
    )
    return str(path)


def test_turn_content_passes_ogg_through_for_google_ai_ultra_without_ffmpeg(tmp_path, monkeypatch):
    from agent import media_input
    from gateway.run_inbound_native_media import native_media_run_content

    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", lambda _name: None)
    clip = _ogg_opus_clip(tmp_path / "voice.ogg", 2.5)
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(source=_source("chat-a"), _status_thread_metadata=None),
        _runner=SimpleNamespace(_delivery_adapter_for=lambda _s: None,
                                _prepend_inbound_media_file_notes=GatewayRunner._prepend_inbound_media_file_notes),
        _schedule=lambda coro, _msg: None,
    )
    parts = native_media_run_content(
        turn, "listen", [], {"audio": [clip], "video": [], "video_audio": True},
        provider="google-ai-ultra",
    )
    assert isinstance(parts, list) and parts[0]["type"] == "text"
    assert [p["input_audio"]["format"] for p in parts if p["type"] == "input_audio"] == ["ogg"]


def test_skipped_clip_paths_stay_out_of_warning_logs(tmp_path, caplog):
    """Gateway logs at INFO+ are shared in debug uploads: a skipped clip is counted there, its path only at DEBUG."""
    import logging

    from gateway.run_inbound_native_media import native_media_run_content

    turn = SimpleNamespace(
        _ctx=SimpleNamespace(source=_source("chat-a"), _status_thread_metadata=None),
        _runner=SimpleNamespace(_delivery_adapter_for=lambda _s: None,
                                _prepend_inbound_media_file_notes=GatewayRunner._prepend_inbound_media_file_notes),
        _schedule=lambda coro, _msg: None,
    )
    missing = str(tmp_path / "private-name.mp4")
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        native_media_run_content(turn, "look", [], {"audio": [], "video": [missing], "video_audio": True})
    loud = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any("skipped 1 path" in m for m in loud)
    assert not any("private-name" in m for m in loud), loud
    assert any("private-name" in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)


def _audio_only_mp4(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=1", "-c:a", "aac", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return str(path)


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
async def test_audio_only_clip_labelled_video_rides_as_audio(tmp_path, monkeypatch):
    """Every client's ``video/*`` MIME is extension-derived: the gateway settles an audio-only .mp4 by its streams."""
    from agent import media_input
    from gateway.run_inbound_native_media import consume_native_media

    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    clip = _audio_only_mp4(tmp_path / "voice.mp4")
    runner = _make_runner(("native", "native"))
    src = _source("chat-a")
    await runner._prepare_inbound_message_text(event=_event(src, clip, "video/mp4", MessageType.VIDEO), source=src, history=[])
    assert consume_native_media(runner, build_session_key(src)) == {"audio": [clip], "video": [], "video_audio": True}
