"""Prepare video files as sampled JPEG frames + optional WAV audio for Responses endpoints
(such as Codex OAuth) that reject raw ``video_url`` / ``input_video`` / ``video_read`` wire parts
but accept ``input_image`` and ``input_audio``."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from agent.codex_responses_adapter import CodexUnsupportedVideoError
from agent.media_input import frame_sampling_runs
from hermes_platform.resolver import locate_command
from terminal_backends.local import build_subprocess_env

logger = logging.getLogger(__name__)

_DEFAULT_MAX_FRAMES = 24
_DEFAULT_MAX_AUDIO_SECONDS = 120.0
_MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MiB raw (~13.3 MiB base64, well under 50 MiB Responses cap)
_MIN_AUDIO_BYTES = 1024  # FFmpeg writes a 78-byte WAV header for zero samples
_MAX_TOTAL_FRAME_BYTES = 12 * 1024 * 1024
_FFMPEG_TIMEOUT_SECONDS = 60.0
_HOSTED_TIMEOUT_SECONDS = 300.0  # Astra may read the clip several times in one response


@dataclass(frozen=True)
class PreparedVideoMedia:
    parts: list[dict[str, Any]]
    frame_count: int
    duration: Optional[float]
    audio_status: str  # included | truncated | none | oversized | failed
    max_audio_seconds: float

    def format_note(self, *, audio_status_override: Optional[str] = None) -> str:
        status = audio_status_override or self.audio_status
        dur_label = f" across {self.duration:.1f}s" if self.duration is not None else " (first 24s at 1 fps)"
        audio_labels = {
            "included": "audio included",
            "truncated": f"audio included (first {int(self.max_audio_seconds)}s)",
            "none": "no audio track",
            "oversized": "audio omitted (exceeded 10 MiB limit)",
            "failed": "audio extraction failed",
            "omitted_by_model": "audio omitted (model does not support audio)",
        }
        return f"Video sampled for Responses API: {self.frame_count} frames{dur_label}; {audio_labels.get(status, status)}"


def is_codex_video_unsupported_error(exc: Exception) -> bool:
    """True when ``codex_responses_adapter`` or OpenAI's own Chat Completions rejected a raw video part."""
    if isinstance(exc, CodexUnsupportedVideoError):
        return True
    msg = str(exc).lower()
    return "invalid value: 'video_url'" in msg or (isinstance(exc, ValueError) and "codex responses does not support" in msg)


def is_audio_unsupported_error(exc: Exception) -> bool:
    """True when the Responses model rejected ``input_audio`` (e.g. non-audio Codex models)."""
    msg = str(exc).lower()
    return (
        "audio input is not supported" in msg
        or "unsupported content type: input_audio" in msg
        or "invalid value: 'input_audio'" in msg
        or "expected to be either text or image_url" in msg  # OpenAI Chat Completions
    )


async def _run_cancellable_subprocess(cmd: list[str], *, timeout: float) -> tuple[int, bytes, bytes]:
    """Run a subprocess asynchronously with sanitized env, null stdin, and cancel/timeout reap."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=build_subprocess_env(),
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode or 0, stdout, stderr
    except (TimeoutError, asyncio.CancelledError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            pass
        raise


def _read_extracted_frames(out_dir: Path) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    total_frame_bytes = 0
    for fpath in sorted(out_dir.glob("frame_*.jpg")):
        raw = fpath.read_bytes()
        if parts and total_frame_bytes + len(raw) > _MAX_TOTAL_FRAME_BYTES:
            break
        total_frame_bytes += len(raw)
        b64 = base64.b64encode(raw).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return parts


def _read_wav_bytes(wav_path: Path) -> Optional[bytes]:
    return wav_path.read_bytes() if wav_path.exists() else None


def _resolve_tool(name: str) -> Optional[str]:
    cmd = locate_command(name).command
    return cmd[0] if cmd else None


async def _probe_video(video_path: Path) -> tuple[Optional[float], Optional[bool]]:
    """Return ``(duration_seconds, has_audio)`` via ``ffprobe``; ``(None, None)`` if unavailable."""
    ffprobe = _resolve_tool("ffprobe")
    if not ffprobe:
        return None, None
    try:
        rc, stdout, _ = await _run_cancellable_subprocess(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration:stream=codec_type",
                "-of", "json", str(video_path),
            ],
            timeout=15.0,
        )
        if rc != 0 or not stdout.strip():
            return None, None
        data = json.loads(stdout.decode("utf-8", errors="replace"))
        raw_dur = (data.get("format") or {}).get("duration")
        duration = float(raw_dur) if raw_dur is not None and float(raw_dur) > 0 else None
        streams = data.get("streams") or []
        has_audio = any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams)
        return duration, has_audio
    except (TimeoutError, OSError, ValueError, TypeError):
        return None, None


async def prepare_video_for_responses(
    video_path: Path,
    *,
    max_frames: int = _DEFAULT_MAX_FRAMES,
    max_audio_seconds: float = _DEFAULT_MAX_AUDIO_SECONDS,
) -> PreparedVideoMedia:
    """Extract JPEG frames (bounded to 768px on both axes, uniformly sampled when duration is
    known) plus optional mono 16kHz WAV audio using cancellable FFmpeg subprocesses."""
    ffmpeg = _resolve_tool("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is required to analyze video on Codex Responses routes. "
            "Install ffmpeg or configure a video-capable vision provider."
        )

    duration, has_audio = await _probe_video(video_path)

    with tempfile.TemporaryDirectory(prefix="hermes_video_prep_") as td:
        out_dir = Path(td)
        # Uniform samples at ≤ 1 fps; short clips (<1s) can produce 0 frames, so then a single frame.
        _, runs = frame_sampling_runs(ffmpeg, video_path, out_dir, duration, max_frames=max_frames, max_fps=1.0,
                                      fallback_frames=1)
        parts: list[dict[str, Any]] = []
        try:
            for argv in runs:
                await _run_cancellable_subprocess(argv, timeout=_FFMPEG_TIMEOUT_SECONDS)
                parts = await asyncio.to_thread(_read_extracted_frames, out_dir)
                if parts:
                    break
        except TimeoutError as exc:
            raise RuntimeError("FFmpeg timed out while extracting video frames.") from exc

        if not parts:
            raise ValueError("Could not extract any decodable video frames with FFmpeg.")

        audio_status = "none"
        if has_audio is not False:
            wav_path = out_dir / "audio.wav"
            try:
                rc, _, _ = await _run_cancellable_subprocess(
                    [
                        ffmpeg, "-v", "error", "-y", "-i", str(video_path),
                        "-vn", "-t", f"{max_audio_seconds:.1f}",
                        "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path),
                    ],
                    timeout=_FFMPEG_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                rc = -1
            wav_bytes = await asyncio.to_thread(_read_wav_bytes, wav_path) if rc == 0 else None
            if wav_bytes is not None:
                if len(wav_bytes) > _MAX_AUDIO_BYTES:
                    audio_status = "oversized"
                elif len(wav_bytes) >= _MIN_AUDIO_BYTES:
                    wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
                    parts.append({"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}})  # both wires take this
                    audio_status = (
                        "truncated" if (duration is not None and duration > max_audio_seconds) else "included"
                    )
                elif has_audio is True:
                    audio_status = "failed"
            elif has_audio is True:
                audio_status = "failed"

    return PreparedVideoMedia(
        parts=parts,
        frame_count=sum(1 for p in parts if p["type"] == "image_url"),
        duration=duration,
        audio_status=audio_status,
        max_audio_seconds=max_audio_seconds,
    )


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
    prepared = await prepare_video_for_responses(video_path)
    note = prepared.format_note()
    has_audio_part = any(p.get("type") == "input_audio" for p in prepared.parts)
    messages = build_sampled_video_messages(prompt, prepared.parts, note, include_audio=True)
    call_kwargs = build_call_kwargs(messages, model, 180.0, min_timeout=180.0)
    try:
        analysis = await call_vision_llm(call_kwargs, "Empty video response, retrying once")
        return analysis, note
    except Exception as exc:
        if not (has_audio_part and is_audio_unsupported_error(exc)):
            raise
        logger.info("Model rejected input_audio during sampled video analysis; retrying with frames only")
        frames_only_note = prepared.format_note(audio_status_override="omitted_by_model")
        retry_messages = build_sampled_video_messages(prompt, prepared.parts, frames_only_note, include_audio=False)
        retry_kwargs = build_call_kwargs(retry_messages, model, 180.0, min_timeout=180.0)
        analysis = await call_vision_llm(retry_kwargs, "Empty video response, retrying once")
        return analysis, frames_only_note


async def analyze_video_via_hosted_read(video_path: Path, prompt: str, model: Optional[str]) -> Optional[str]:
    """The vision route is GPT-6.3 Astra on the OpenAI API: upload the file, let Astra read it with its hosted
    ``video_read`` tool, delete the upload. None on any other route, or when OpenAI could not read the
    file, so the caller samples frames. (OpenAI refuses a hosted video beside function tools, so chats use
    the client form instead: ``agent.transports.video_read``.)"""
    return await asyncio.to_thread(_hosted_read, video_path, prompt, model)


def _hosted_read(video_path: Path, prompt: str, model: Optional[str]) -> Optional[str]:
    # health: allow PLC0415 -- the provider client stack loads on a video call, not with the tool registry
    from agent.aux_accounting import ServingCredential, record_aux_usage
    from agent.auxiliary_client import resolve_vision_provider_client  # health: allow PLC0415 -- as above
    from agent.model_metadata import strip_codex_context_variant_suffix  # health: allow PLC0415 -- as above
    from agent.transports.codex import _is_openai_api_origin  # health: allow PLC0415 -- as above
    from agent.transports.video_read import model_reads_video  # health: allow PLC0415 -- as above
    from openai import OpenAIError  # health: allow PLC0415 -- as above

    provider, wrapper, wire_model = resolve_vision_provider_client(model=model)
    wire_model = strip_codex_context_variant_suffix(wire_model)
    client = getattr(wrapper, "_real_client", wrapper)
    if client is None or not _is_openai_api_origin(str(client.base_url)) or not model_reads_video(wire_model):
        return None
    file_id = None
    try:
        with video_path.open("rb") as fh:
            file_id = client.files.create(
                file=(f"clip{video_path.suffix.lower()}", fh), purpose="user_data",
                expires_after={"anchor": "created_at", "seconds": 3600}, timeout=_HOSTED_TIMEOUT_SECONDS,
            ).id
        response = client.responses.create(
            model=wire_model, store=False, timeout=_HOSTED_TIMEOUT_SECONDS,
            tools=[{"type": "video_read", "execution": "server"}],
            input=[{"role": "user", "content": [
                {"type": "input_video_reference", "execution": "server", "file_id": file_id},
                {"type": "input_text", "text": prompt},
            ]}],
        )
        record_aux_usage(response, "vision", provider=provider, base_url=str(client.base_url), serving=ServingCredential.of(client))
        # An unreadable file still "completes", with an apology as the answer and a string for each read.
        read = any(getattr(item, "type", "") == "video_read_call_output" and not isinstance(getattr(item, "output", ""), str)
                   for item in response.output)
        return (response.output_text or None) if read and response.status == "completed" else None
    except (OpenAIError, OSError) as exc:
        logger.warning("Hosted video read failed (%s); sampling frames instead", type(exc).__name__)
        return None
    finally:
        if file_id:
            try:
                client.files.delete(file_id, timeout=15)
            except OpenAIError:
                logger.warning("Could not delete the uploaded video; it expires in one hour", exc_info=True)
