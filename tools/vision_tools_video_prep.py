"""Prepare video files as sampled JPEG frames + optional WAV audio for Responses endpoints
(such as Codex OAuth) that reject raw ``video_url`` / ``input_video`` / ``video_read`` wire parts
but accept ``input_image`` and ``input_audio``."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

_DEFAULT_MAX_FRAMES = 24
_DEFAULT_MAX_AUDIO_SECONDS = 120.0
_MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MiB raw (~13.3 MiB base64, well under 50 MiB Responses cap)
_FFMPEG_TIMEOUT_SECONDS = 60


def is_codex_video_unsupported_error(exc: Exception) -> bool:
    """True when ``codex_responses_adapter`` rejected a raw video part."""
    return isinstance(exc, ValueError) and "codex responses does not support" in str(exc).lower()


def is_audio_unsupported_error(exc: Exception) -> bool:
    """True when the Responses model rejected ``input_audio`` (e.g. non-audio Codex models)."""
    msg = str(exc).lower()
    return (
        "audio input is not supported" in msg
        or "unsupported content type: input_audio" in msg
        or "invalid value: 'input_audio'" in msg
    )


def _probe_video(video_path: Path) -> tuple[Optional[float], Optional[bool]]:
    """Return ``(duration_seconds, has_audio)`` via ``ffprobe``; ``(None, None)`` if unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None, None
    try:
        proc = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration:stream=codec_type",
                "-of", "json", str(video_path),
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None
        data = json.loads(proc.stdout)
        raw_dur = (data.get("format") or {}).get("duration")
        duration = float(raw_dur) if raw_dur is not None and float(raw_dur) > 0 else None
        streams = data.get("streams") or []
        has_audio = any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams)
        return duration, has_audio
    except (subprocess.SubprocessError, OSError, ValueError, TypeError):
        return None, None


def prepare_video_for_responses(
    video_path: Path,
    *,
    max_frames: int = _DEFAULT_MAX_FRAMES,
    max_audio_seconds: float = _DEFAULT_MAX_AUDIO_SECONDS,
) -> tuple[list[dict[str, Any]], str]:
    """Extract uniformly sampled JPEG frames (spanning the full video duration) plus optional
    mono 16kHz WAV audio using local FFmpeg. Returns ``(media_parts, sampling_note)``."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is required to analyze video on Codex Responses routes. "
            "Install ffmpeg or configure a video-capable vision provider."
        )

    duration, has_audio = _probe_video(video_path)
    fps = (max_frames / duration) if (duration is not None and duration > max_frames) else 1.0
    vf = f"fps={fps:.4f},scale='min(768,iw)':-2"

    with tempfile.TemporaryDirectory(prefix="hermes_video_prep_") as td:
        out_dir = Path(td)
        frame_pattern = str(out_dir / "frame_%04d.jpg")
        frame_proc = subprocess.run(
            [
                ffmpeg, "-v", "error", "-y", "-i", str(video_path),
                "-vf", vf, "-frames:v", str(max_frames), "-q:v", "4", frame_pattern,
            ],
            capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT_SECONDS, check=False,
        )
        frame_files = sorted(out_dir.glob("frame_*.jpg"))
        if not frame_files:
            detail = (frame_proc.stderr or "").strip()[:200]
            raise ValueError(f"Could not extract video frames with FFmpeg{': ' + detail if detail else ''}.")

        parts: list[dict[str, Any]] = []
        for fpath in frame_files:
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        audio_included = False
        audio_truncated = False
        if has_audio is not False:
            wav_path = out_dir / "audio.wav"
            audio_proc = subprocess.run(
                [
                    ffmpeg, "-v", "error", "-y", "-i", str(video_path),
                    "-vn", "-t", f"{max_audio_seconds:.1f}",
                    "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path),
                ],
                capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT_SECONDS, check=False,
            )
            if audio_proc.returncode == 0 and wav_path.exists():
                wav_bytes = wav_path.read_bytes()
                if 44 < len(wav_bytes) <= _MAX_AUDIO_BYTES:
                    wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
                    parts.append({"type": "input_audio", "audio_url": f"data:audio/wav;base64,{wav_b64}"})
                    audio_included = True
                    audio_truncated = duration is not None and duration > max_audio_seconds

    dur_label = f" across {duration:.1f}s" if duration is not None else ""
    if audio_included:
        audio_label = f"audio included (first {int(max_audio_seconds)}s)" if audio_truncated else "audio included"
    else:
        audio_label = "no audio track"
    note = f"Video sampled for Responses API: {len(frame_files)} frames{dur_label}; {audio_label}"
    return parts, note


def build_sampled_video_messages(
    prompt: str,
    media_parts: list[dict[str, Any]],
    note: str,
    *,
    include_audio: bool = True,
) -> list[dict[str, Any]]:
    """Build a single user message containing the sampling note, prompt, frames, and optional audio."""
    selected = [p for p in media_parts if include_audio or p.get("type") != "input_audio"]
    return [{"role": "user", "content": [{"type": "text", "text": f"[{note}]\n\n{prompt}"}, *selected]}]


async def analyze_video_via_sampled_media(
    video_path: Path,
    prompt: str,
    model: Optional[str],
    call_vision_llm: Callable[[dict[str, Any], str], Awaitable[str]],
    build_call_kwargs: Callable[..., dict[str, Any]],
) -> tuple[str, str]:
    """Fallback path when a Responses route rejects raw ``video_url``: extract frames + audio
    with FFmpeg and call the vision LLM; if the model rejects ``input_audio``, retry frames-only."""
    media_parts, note = await asyncio.to_thread(prepare_video_for_responses, video_path)
    has_audio_part = any(p.get("type") == "input_audio" for p in media_parts)
    messages = build_sampled_video_messages(prompt, media_parts, note, include_audio=True)
    call_kwargs = build_call_kwargs(messages, model, 180.0, min_timeout=180.0)
    try:
        analysis = await call_vision_llm(call_kwargs, "Empty video response, retrying once")
        return analysis, note
    except Exception as exc:
        if not (has_audio_part and is_audio_unsupported_error(exc)):
            raise
        logger.info("Model rejected input_audio during sampled video analysis; retrying with frames only")
        frames_only_note = note.replace("; audio included", "; audio omitted (model does not support audio)")
        retry_messages = build_sampled_video_messages(prompt, media_parts, frames_only_note, include_audio=False)
        retry_kwargs = build_call_kwargs(retry_messages, model, 180.0, min_timeout=180.0)
        analysis = await call_vision_llm(retry_kwargs, "Empty video response, retrying once")
        return analysis, frames_only_note
