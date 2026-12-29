"""Tests for Codex Responses input_audio conversion and sampled video_analyze fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent.codex_responses_adapter import (
    CodexUnsupportedVideoError,
    _chat_content_to_responses_parts,
    _summarize_user_message_for_log,
    _tool_output_items,
)
from tools import vision_tools as vt
from tools import vision_tools_video_prep as vp

_VALID_B64 = base64.b64encode(b"RIFFtestWAVEfmt ").decode("ascii")


def test_codex_adapter_converts_input_audio_formats_and_canonicalizes_mime():
    # Responses data-URL form with alias mime audio/x-wav -> canonical audio/wav
    parts = _chat_content_to_responses_parts([
        {"type": "text", "text": "Listen"},
        {"type": "input_audio", "audio_url": f"data:audio/x-wav;base64,{_VALID_B64}"},
    ], role="user")
    assert parts == [
        {"type": "input_text", "text": "Listen"},
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_VALID_B64}"},
    ]

    # Chat Completions input_audio: {data, format} -> Responses audio_url
    cc_parts = _chat_content_to_responses_parts([
        {"type": "input_audio", "input_audio": {"data": _VALID_B64, "format": "mp3"}},
    ], role="user")
    assert cc_parts == [{"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{_VALID_B64}"}]

    # Responses file_id passthrough
    fid_parts = _chat_content_to_responses_parts([
        {"type": "input_audio", "file_id": "file-123"},
    ], role="user")
    assert fid_parts == [{"type": "input_audio", "file_id": "file-123"}]


def test_codex_adapter_omits_non_user_tool_or_invalid_audio_explicitly():
    # Assistant role cannot carry input_audio
    asst = _chat_content_to_responses_parts([
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_VALID_B64}"},
    ], role="assistant")
    assert asst == [{"type": "output_text", "text": "[audio omitted: only user messages can carry audio]", "annotations": []}]

    # Tool outputs must omit input_audio while still preserving input_image
    tool_items = _tool_output_items({
        "role": "tool",
        "tool_call_id": "call_1",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_VALID_B64}"},
        ],
    })
    assert tool_items[0]["output"] == [
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        {"type": "input_text", "text": "[audio omitted: this endpoint takes audio only in user messages]"},
    ]

    # Remote audio URL, invalid base64, unsupported format (incl. raw pcm), non-string file_id, and conflicting sources
    bad_cases = [
        {"type": "input_audio", "audio_url": "https://example.com/clip.wav"},
        {"type": "input_audio", "audio_url": "data:audio/wav;base64,not!valid!b64"},
        {"type": "input_audio", "input_audio": {"data": _VALID_B64, "format": "flac"}},
        {"type": "input_audio", "input_audio": {"data": _VALID_B64, "format": "pcm"}},
        {"type": "input_audio", "file_id": {"bad": 1}},
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_VALID_B64}", "file_id": "file-1"},
        {"type": "input_audio"},
    ]
    for bad in bad_cases:
        out = _chat_content_to_responses_parts([bad], role="user")
        assert len(out) == 1
        assert out[0]["type"] == "input_text"
        assert out[0]["text"].startswith("[audio omitted:")


def test_summarize_user_message_for_log_counts_images_and_audio_separately():
    summary = _summarize_user_message_for_log([
        {"type": "text", "text": "Check this"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBBB"}},
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_VALID_B64}"},
    ])
    assert "[2 images]" in summary
    assert "[1 audio clip]" in summary
    assert "Check this" in summary


@pytest.mark.parametrize("with_audio", [True, False])
def test_prepare_video_for_responses_real_ffmpeg(tmp_path: Path, with_audio: bool):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    clip = tmp_path / ("av.mp4" if with_audio else "silent.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=2"]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=2"])
    cmd.extend(["-c:v", "mpeg4", str(clip)])
    subprocess.run(cmd, check=True, timeout=20)

    prepared = asyncio.run(vp.prepare_video_for_responses(clip))
    image_parts = [p for p in prepared.parts if p["type"] == "image_url"]
    audio_parts = [p for p in prepared.parts if p["type"] == "input_audio"]
    assert len(image_parts) == 2
    assert all(p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in image_parts)
    note = prepared.format_note()
    if with_audio:
        assert len(audio_parts) == 1
        assert audio_parts[0]["input_audio"]["format"] == "wav" and audio_parts[0]["input_audio"]["data"]
        assert "audio included" in note
    else:
        assert audio_parts == []
        assert "no audio track" in note


def test_prepare_video_extracts_frame_for_subsecond_clip(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    clip = tmp_path / "short.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=160x120:d=0.2", "-c:v", "mpeg4", str(clip)],
        check=True, timeout=20,
    )
    prepared = asyncio.run(vp.prepare_video_for_responses(clip))
    assert prepared.frame_count == 1
    assert prepared.parts[0]["type"] == "image_url"


def test_prepare_video_raises_clear_error_without_ffmpeg(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(vp, "_resolve_tool", lambda _name: None)
    with pytest.raises(RuntimeError, match="FFmpeg is required"):
        asyncio.run(vp.prepare_video_for_responses(tmp_path / "clip.mp4"))


def test_video_analyze_falls_back_on_codex_rejection_and_retries_without_audio(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    # Minimal valid MP4 header for _detect_video_mime_type
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    sampled_parts = [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_VALID_B64}"},
    ]
    prepared = vp.PreparedVideoMedia(
        parts=sampled_parts, frame_count=1, duration=150.0, audio_status="truncated", max_audio_seconds=120.0,
    )

    async def fake_prepare(_path, **_kw):
        return prepared

    monkeypatch.setattr(vp, "prepare_video_for_responses", fake_prepare)

    seen_calls: list[list[dict]] = []

    async def fake_call_vision_llm(call_kwargs, _empty_log):
        content = call_kwargs["messages"][0]["content"]
        seen_calls.append(content)
        if len(seen_calls) == 1:
            raise CodexUnsupportedVideoError("Codex Responses does not support video_url input; use a video-capable provider.")
        if len(seen_calls) == 2:
            raise RuntimeError("Error code: 400 - Audio input is not supported by this model.")
        return "Blue screen visible."

    monkeypatch.setattr(vt, "_call_vision_llm", fake_call_vision_llm)

    result = json.loads(asyncio.run(vt.video_analyze_tool(str(clip), "What color is it?", model="gpt-6.1-sol")))
    assert result["success"] is True
    assert "Blue screen visible." in result["analysis"]
    # Structured note must not retain "(first 120s)" when audio was omitted by model
    assert result["scale_note"] == "Video sampled for Responses API: 1 frames across 150.0s; audio omitted (model does not support audio)"
    assert len(seen_calls) == 3
    assert [p["type"] for p in seen_calls[1]] == ["text", "image_url", "input_audio"]
    assert [p["type"] for p in seen_calls[2]] == ["text", "image_url"]


def test_video_analyze_does_not_swallow_non_codex_errors(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    monkeypatch.setattr(vt, "_call_vision_llm", AsyncMock(side_effect=RuntimeError("402 payment required")))
    monkeypatch.setattr(vp, "prepare_video_for_responses", AsyncMock(side_effect=AssertionError("should not run")))

    result = json.loads(asyncio.run(vt.video_analyze_tool(str(clip), "Describe", model="google/gemini-2.5-flash")))
    assert result["success"] is False
    assert "402" in result["error"]
