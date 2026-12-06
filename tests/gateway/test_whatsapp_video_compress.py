"""WhatsApp video send: >4 MB uploads fail on this egress ("Media upload
failed on all hosts"), so send_video compresses first, retries once smaller,
and reports final failure honestly instead of a bare caption."""
import asyncio
import os
import shutil
import subprocess

import pytest

from plugins.platforms.whatsapp.adapter import _wa_compress_video, _WA_VIDEO_MAX_BYTES

_needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed")


def _make_video(path, seconds=3, bitrate="8M"):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"testsrc2=size=1280x720:rate=24:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "libx264", "-b:v", bitrate, "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, timeout=120)


@_needs_ffmpeg
def test_big_video_compressed_under_cap(tmp_path):
    src = tmp_path / "big.mp4"
    _make_video(src, seconds=6, bitrate="10M")
    assert src.stat().st_size > _WA_VIDEO_MAX_BYTES
    out = _wa_compress_video(str(src))
    assert out != str(src)
    assert os.path.getsize(out) <= _WA_VIDEO_MAX_BYTES
    # original untouched
    assert src.stat().st_size > _WA_VIDEO_MAX_BYTES


@_needs_ffmpeg
def test_small_video_untouched(tmp_path):
    src = tmp_path / "small.mp4"
    _make_video(src, seconds=1, bitrate="200k")
    assert src.stat().st_size <= _WA_VIDEO_MAX_BYTES
    assert _wa_compress_video(str(src)) == str(src)


def test_missing_file_returns_path(tmp_path):
    missing = str(tmp_path / "nope.mp4")
    assert _wa_compress_video(missing) == missing


class _FakeResult:
    def __init__(self, success, error=None):
        self.success = success
        self.error = error
        self.message_id = "MID1" if success else None
        self.raw_response = None


def _adapter_with(monkeypatch, send_results):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    adapter = object.__new__(WhatsAppAdapter)
    from gateway.config import Platform
    adapter.platform = Platform.WHATSAPP
    calls = {"media": [], "text": []}

    async def fake_bridge(chat_id, file_path, media_type, caption=None, file_name=None, reply_to=None):
        calls["media"].append(file_path)
        return send_results[min(len(calls["media"]) - 1, len(send_results) - 1)]

    async def fake_send(chat_id, text, reply_to=None, **kw):
        calls["text"].append(text)
        return _FakeResult(True)

    monkeypatch.setattr(adapter, "_send_media_to_bridge", fake_bridge)
    monkeypatch.setattr(adapter, "send", fake_send)
    return adapter, calls


@_needs_ffmpeg
def test_retry_smaller_then_success(tmp_path, monkeypatch):
    src = tmp_path / "big.mp4"
    _make_video(src, seconds=6, bitrate="10M")
    adapter, calls = _adapter_with(
        monkeypatch, [_FakeResult(False, "Media upload failed on all hosts"), _FakeResult(True)])
    result = asyncio.run(adapter.send_video("123@g.us", str(src), caption="nih"))
    assert result.success
    assert len(calls["media"]) == 2
    assert calls["media"][1] != calls["media"][0]
    assert os.path.getsize(calls["media"][1]) <= 2_500_000
    assert calls["text"] == []  # no failure notice on success


@_needs_ffmpeg
def test_final_failure_sends_honest_notice(tmp_path, monkeypatch):
    src = tmp_path / "big.mp4"
    _make_video(src, seconds=6, bitrate="10M")
    adapter, calls = _adapter_with(
        monkeypatch, [_FakeResult(False, "Media upload failed on all hosts")])
    result = asyncio.run(adapter.send_video("123@g.us", str(src), caption="Nih videonya"))
    assert not result.success
    assert len(calls["text"]) == 1
    assert "gagal terkirim" in calls["text"][0]
    assert "Nih videonya" in calls["text"][0]
    assert result.raw_response.get("failure_notice_sent") is True
