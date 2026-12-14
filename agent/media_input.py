"""Native audio and video for user turns, on models that take them (GPT-6.3 Astra and peers).

Every surface (CLI, TUI, Desktop/Webapp, messaging gateway) hands attached file paths to
:func:`build_native_media_parts`, the same seam images use (``image_routing.build_native_content_parts``).

Wire shape, verified live against each route that serves GPT-6.3 Astra:

* **Audio** becomes one Chat Completions ``input_audio`` part (``{"data": <base64>, "format": "wav"|"mp3"}``).
  OpenRouter and the Nous Portal take it verbatim; the Responses converter
  (``codex_responses_adapter._input_audio_part``) rewrites it to ``input_audio.audio_url`` for the
  OpenAI API and the ChatGPT Codex backend. The OpenAI API's own Chat Completions route rejects audio,
  which never matters here: official OpenAI hosts always run on Responses.
* **Video** becomes uniformly sampled, timestamped JPEG frames plus the soundtrack as ``input_audio``.
  That is the one shape every route accepts: the Codex backend rejects the ``video_read`` tool and
  ``input_video`` parts, and neither aggregator serves video input for this model.

:func:`decide_media_input_mode` picks ``native`` or ``text`` per kind, like images: ``agent.audio_input_mode``
/ ``agent.video_input_mode`` (``auto`` | ``native`` | ``text``) and, in ``auto``, the model's catalog
(config ``supports_audio`` override → models.dev → Nous Portal catalog). ``text`` keeps each surface's
existing behaviour (a path note the agent can hand to a tool; voice notes default to STT).

Limits come from OpenAI's audio guide: 20 minutes per recording and 50 MiB per inline data URL.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import subprocess
import tempfile
import contextlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".weba", ".aiff", ".aif", ".amr"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mpeg", ".mpg", ".3gp", ".wmv", ".flv", ".webm"})
# Containers that hold either; ffprobe's stream list decides.
_AMBIGUOUS_EXTENSIONS = frozenset({".webm", ".mp4", ".ogg", ".3gp", ".mkv"})

_VALID_MODES = frozenset({"auto", "native", "text"})
# Wires whose converters carry ``input_audio``; Anthropic/Bedrock/app-server have no audio part.
_AUDIO_API_MODES = frozenset({"", "chat_completions", "codex_responses"})

MAX_AUDIO_SECONDS = 20 * 60
# Base64 inflates by 4/3; 36 MiB raw stays under the 50 MiB inline data-URL cap with the prefix.
_MAX_INLINE_AUDIO_BYTES = 36 * 1024 * 1024
_PASSTHROUGH_FORMATS = {".wav": "wav", ".mp3": "mp3"}
_MAX_FRAMES = 32
_MAX_FPS = 2.0
_SCALE_FILTER = "scale='min(768,iw)':'min(768,ih)':force_original_aspect_ratio=decrease"
_FFMPEG_TIMEOUT = 120.0
_AUDIO_CONTEXT_TOKENS_PER_SECOND = 10  # "about 600 tokens of context per minute" (OpenAI audio guide)
AUDIO_PART_TYPES = frozenset({"input_audio", "audio"})
# Text part opening one video's part group: ``[Video frames from <path> | <sampling>; <soundtrack>]``.
VIDEO_GROUP_LABEL_PREFIX = "[Video frames from "


class MediaUnavailable(Exception):
    """A clip cannot be sent natively; ``str(exc)`` is a short reason fit for the user and the model."""


@dataclass(frozen=True)
class PreparedMedia:
    """Wire parts for one attachment plus the one-line hint naming it in the turn's text part."""

    kind: str
    path: str
    parts: list[dict[str, Any]]
    hint: str


@dataclass(frozen=True)
class _Probe:
    duration: Optional[float]
    has_video: bool
    has_audio: bool


# ── Capability ─────────────────────────────────────────────────────────────


def _coerce_mode(raw: Any) -> str:
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    return mode if mode in _VALID_MODES else "auto"


def _main_scoped_cfg(cfg: Any, provider: str, model: str, requested_provider: str) -> Any:
    """``cfg`` without ``model.supports_audio`` when (provider, model) is not the configured main model.

    The ``model:`` block describes the main model, so its capability flag must not leak onto a
    fallback, a ``/model`` switch or an auxiliary route; ``providers.<p>.models.<m>`` stays per-model.
    An unset ``model.default`` / ``model.provider`` matches anything (the legacy shortcut).
    """
    from agent.image_routing import _canonical_provider

    model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
    if not isinstance(model_cfg, dict) or not any(k in model_cfg for k in ("supports_audio", "audio")):
        return cfg
    from hermes_cli.model_normalize import normalize_model_for_provider

    main_model = str(model_cfg.get("default") or "").strip()
    main_provider = _canonical_provider(str(model_cfg.get("provider") or ""))

    def _norm(name: str) -> str:  # compare as the runtime names it (``custom/x`` runs as ``x``)
        return (normalize_model_for_provider(name, main_provider or provider) or name).strip().lower()

    same_model = not main_model or _norm(main_model) == _norm(model or "")
    same_provider = not main_provider or main_provider in {_canonical_provider(p) for p in (provider, requested_provider) if p}
    if same_model and same_provider:
        return cfg
    return {**cfg, "model": {k: v for k, v in model_cfg.items() if k not in ("supports_audio", "audio")}}


def lookup_supports_audio(provider: str, model: str, cfg: Optional[dict[str, Any]] = None, *, requested_provider: str = "") -> Optional[bool]:
    """True/False when audio-input capability is known for the route, None when unknown.

    Order: config ``supports_audio`` (``model.``, ``providers.<p>.models.<m>.``, legacy
    ``custom_providers``) → the Nous Portal catalog for ``nous`` → models.dev.
    """
    from agent import image_routing as ir

    override = ir._supports_vision_override(_main_scoped_cfg(cfg, provider, model, requested_provider), provider, model,
                                            requested_provider=requested_provider, keys=("supports_audio", "audio"))
    if override is not None:
        return override
    canonical = ir._canonical_provider(provider)
    if not canonical or not model:
        return None
    if canonical == "nous":
        from hermes_cli.models_reasoning_caps import nous_model_accepts

        return nous_model_accepts(model, "audio", allow_fetch=True)
    from agent.model_metadata import strip_codex_context_variant_suffix
    from agent.models_dev import get_model_info

    info = get_model_info(canonical, strip_codex_context_variant_suffix(model) if canonical == "openai-codex" else model)
    return None if info is None else info.supports_audio_input()


def can_send_voice_notes(
    provider: str, model: str, cfg: dict[str, Any], *, api_mode: str, requested_provider: str = "",
) -> bool:
    """An explicit file-mode override cannot establish support for sending a user's speech."""
    settings = cfg.get("agent") or {}
    if settings.get("native_voice_notes") is not True or not (provider and model and api_mode):
        return False
    if api_mode not in _AUDIO_API_MODES or _coerce_mode(settings.get("audio_input_mode")) == "text":
        return False
    return lookup_supports_audio(provider, model, cfg, requested_provider=requested_provider) is True


VOICE_NOTE_MARKER = "[User sent a voice note]"


def _replace_voice_marker(content: Any, transcript: str) -> Any:
    """Replace the note once without mutating shared multimodal parts."""
    if isinstance(content, str):
        return content.replace(VOICE_NOTE_MARKER, transcript, 1)
    if isinstance(content, list):
        for i, part in enumerate(content):
            text = part.get("text") if isinstance(part, dict) else None
            if isinstance(text, str) and VOICE_NOTE_MARKER in text:
                result = content.copy()
                result[i] = {**part, "text": text.replace(VOICE_NOTE_MARKER, transcript, 1)}
                return result
    return content


@dataclass
class VoiceNote:
    """Turn-local media. Only the main request copy gets audio, never history or side requests."""

    parts: list[dict[str, Any]]
    transcribe: Callable[[], str]
    fallback: Optional[str] = None

    def reject(self, error: Exception) -> bool:
        """Only retry an audio refusal once. Auth and transient errors still use failover."""
        from agent.audio_eviction_policy import is_audio_too_large_error

        status = getattr(error, "status_code", None)
        if self.fallback is not None or status not in (None, 400, 413, 415, 422):
            return False
        detail = f"{getattr(error, 'body', '')} {error}".lower()
        if not (is_audio_too_large_error(error) or status == 413 or "input_audio" in detail or
                ("audio" in detail and any(word in detail for word in ("support", "invalid", "accept", "format", "allow")))):
            return False
        self.fallback = self.transcribe()
        return True

    def _supported(self, agent: Any, messages: list, index: int) -> bool:
        from agent.audio_eviction_policy import outbound_audio_budget_seconds, outbound_retired_audio_keys, retire_outbound_audio
        from hermes_cli.config import load_config

        try:
            if not can_send_voice_notes(agent.provider, agent.model, load_config(), api_mode=agent.api_mode,
                                        requested_provider=getattr(agent, "requested_provider", "") or ""):
                return False
            # Simulate eviction without latching any retirements. A marker isn't a useful
            # substitute for speech, even when just one of several clips wouldn't fit.
            kept, _ = retire_outbound_audio(messages, outbound_retired_audio_keys(agent).copy(),
                                             budget_seconds=outbound_audio_budget_seconds(agent))
            return kept[index]["content"][-len(self.parts):] == self.parts
        except Exception:
            logger.debug("Voice note route unavailable; using STT policy", exc_info=True)
            return False

    def remember_fallback(self, agent: Any, messages: list) -> None:
        """Replace the current note's placeholder even when the gateway saved it before dispatch."""
        if self.fallback is None:
            return
        from agent.agent_init_session import agent_interface
        from agent.session_persistence import _persist_lock, durable_user_row_content

        with _persist_lock(agent):
            idx = getattr(agent, "_persist_user_message_idx", None)
            if idx is None:
                idx = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), -1)
            if not 0 <= idx < len(messages) or messages[idx].get("role") != "user":
                return
            row = messages[idx]
            live = _replace_voice_marker(row.get("content"), self.fallback)
            if live == row.get("content"):
                return
            row["content"] = live
            override = getattr(agent, "_persist_user_message_override", None)
            if override is not None:
                agent._persist_user_message_override = _replace_voice_marker(override, self.fallback)
            shadow = _replace_voice_marker(row.get("api_content"), self.fallback)
            durable, shadow = durable_user_row_content(agent, row, live, shadow)
            if shadow is not None:
                row["api_content"] = shadow
            db = getattr(agent, "_session_db", None)
            row_id = row.get("_row_id")
            if db is not None and isinstance(row_id, int):
                store = agent_interface(agent)
                target = store.messages if store is not None else db
                session = row.get("_submit_row_session_id") or agent.session_id
                target.set_user_message_content(session, row_id, durable, display_metadata={})
                if isinstance(shadow, str) and shadow:
                    target.set_message_api_content(session, row_id, durable, shadow)

    def for_request(self, agent: Any, messages: list) -> list:
        for i in reversed(range(len(messages))):
            message = messages[i]
            if message.get("role") != "user":
                continue
            content = message.get("content")
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            if any(VOICE_NOTE_MARKER in (p.get("text") or "") for p in parts if isinstance(p, dict)):
                result = messages.copy()
                result[i] = {**message, "content": [*parts, *self.parts]}
                if self.fallback is None and not self._supported(agent, result, i):
                    self.fallback = self.transcribe()
                if self.fallback is not None:
                    result[i] = {**message, "content": _replace_voice_marker(content, self.fallback)}
                return result
            # The current turn may already contain the transcript after a tool call.
            # Never substitute this note into a previous user's marker.
            break
        return messages


@contextlib.contextmanager
def voice_note_turn(agent: Any, note: Optional[VoiceNote]):
    """Cached agents outlive their turn. Never let a warmer replay the recording."""
    if note is None:
        yield
        return
    previous = getattr(agent, "_skip_prompt_cache_warming", False)
    agent._skip_prompt_cache_warming = True
    agent._voice_note = note
    if getattr(agent, "_voice_turn_pending", False):
        # Preserve the voice effort without routing a recording to auxiliary.voice_chat.
        agent._voice_turn_pending = False
        agent._voice_reasoning_only_pending = True
    try:
        yield
    finally:
        agent._voice_note = None
        agent._skip_prompt_cache_warming = previous


def decide_media_input_mode(
    kind: str, provider: str, model: str, cfg: Optional[dict[str, Any]], *,
    requested_provider: str = "", api_mode: str = "",
) -> str:
    """``"native"`` or ``"text"`` for an ``audio`` or ``video`` attachment this turn.

    Video goes native when the model takes images natively (frames are images); whether its
    soundtrack rides along is the separate ``audio`` decision. A route whose wire has no audio
    part (Anthropic, Bedrock, a Codex app-server) is ``text`` for audio whatever the catalog says.
    """
    agent_cfg = cfg.get("agent") if isinstance(cfg, dict) else None
    configured = _coerce_mode(agent_cfg.get(f"{kind}_input_mode") if isinstance(agent_cfg, dict) else None)
    if api_mode == "codex_app_server" or (kind == "audio" and (api_mode or "") not in _AUDIO_API_MODES):
        return "text"
    if configured != "auto":
        return configured
    if kind == "video":
        # Frames go to the model itself whenever it sees; an auxiliary.vision backend is
        # an image-description route and never decides where a video goes.
        from agent.image_routing import _lookup_supports_vision

        extra = {"requested_provider": requested_provider} if requested_provider else {}
        return "native" if _lookup_supports_vision(provider, model, cfg, **extra) is True else "text"
    if kind == "audio":
        verdict = lookup_supports_audio(provider, model, cfg, requested_provider=requested_provider)
        return "native" if verdict is True else "text"
    return "text"


# ── Classification ─────────────────────────────────────────────────────────


def _resolve_ffmpeg_tool(name: str) -> Optional[str]:
    from hermes_platform.resolver import locate_command

    cmd = locate_command(name).command
    return cmd[0] if cmd else None


def _run(cmd: list[str], *, timeout: float = _FFMPEG_TIMEOUT) -> subprocess.CompletedProcess:
    from terminal_backends.local import build_subprocess_env

    return subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, env=build_subprocess_env())


def _probe(path: Path) -> _Probe:
    """Duration and stream kinds via ffprobe; unknown duration and suffix-guessed streams without it."""
    ffprobe = _resolve_ffmpeg_tool("ffprobe")
    suffix = path.suffix.lower()
    guess = _Probe(None, suffix in VIDEO_EXTENSIONS and suffix != ".webm", suffix in AUDIO_EXTENSIONS)
    if not ffprobe:
        return guess
    try:
        # ``stream=disposition`` prints nothing; the flag must be named in its own section.
        proc = _run([ffprobe, "-v", "error", "-show_entries",
                     "format=duration:stream=codec_type:stream_disposition=attached_pic",
                     "-of", "json", str(path)], timeout=20.0)
        data = json.loads(proc.stdout.decode("utf-8", "replace") or "{}") if proc.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        return guess
    streams = [s for s in data.get("streams") or [] if isinstance(s, dict)]
    if not streams:
        return guess
    # Cover art in an audio file is a one-frame "video" stream flagged attached_pic.
    video = any(s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic") for s in streams)
    try:
        duration = float((data.get("format") or {}).get("duration") or 0) or None
    except (TypeError, ValueError):
        duration = None
    return _Probe(duration, video, any(s.get("codec_type") == "audio" for s in streams))


def media_kind(path: str | Path) -> Optional[str]:
    """``"audio"``, ``"video"`` or None for a local file, by suffix; containers that carry either
    (``.webm``, ``.mp4``, ``.ogg``…) are settled by their streams."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        return None
    if suffix in _AMBIGUOUS_EXTENSIONS and p.is_file():
        probe = _probe(p)
        if probe.has_video:
            return "video"
        if probe.has_audio:
            return "audio"
    return "audio" if suffix in AUDIO_EXTENSIONS else "video"


def split_media_paths(paths: Iterable[str]) -> tuple[list[str], list[str], list[str]]:
    """``(other, audio, video)`` paths, order kept."""
    other: list[str] = []
    audio: list[str] = []
    video: list[str] = []
    for raw in paths:
        kind = media_kind(raw)
        (audio if kind == "audio" else video if kind == "video" else other).append(raw)
    return other, audio, video


# ── Preparation ────────────────────────────────────────────────────────────


def _fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "length unknown"
    s = round(seconds)
    return f"{seconds:.1f}s" if seconds < 60 else f"{s // 60}m{s % 60:02d}s"


def media_duration_label(path: str | Path) -> str:
    """The clip's length as hint lines show it (``3.1s``, ``2m05s``, ``length unknown``), for attach notices."""
    return _fmt_duration(_probe(Path(path)).duration)


def _require_ffmpeg() -> str:
    ffmpeg = _resolve_ffmpeg_tool("ffmpeg")
    if not ffmpeg:
        raise MediaUnavailable("ffmpeg is not installed, so the clip could not be prepared")
    return ffmpeg


def _encode_audio(ffmpeg: str, src: Path, out_dir: Path, *, seek: Optional[float] = None) -> tuple[bytes, str]:
    """Soundtrack/clip as mono MP3 (64 kbps), falling back to 16 kHz WAV when the build lacks an MP3 encoder."""
    head = [ffmpeg, "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1"]
    for fmt, tail in (("mp3", ["-ar", "24000", "-b:a", "64k", "-f", "mp3"]), ("wav", ["-ar", "16000", "-f", "wav"])):
        out = out_dir / f"audio.{fmt}"
        try:
            proc = _run([*head, "-t", str(MAX_AUDIO_SECONDS), *tail, str(out)])
        except subprocess.TimeoutExpired as exc:
            raise MediaUnavailable("audio conversion timed out") from exc
        if proc.returncode == 0 and out.is_file() and out.stat().st_size > 1024:
            return out.read_bytes(), fmt
    raise MediaUnavailable("ffmpeg could not decode the audio")


def _audio_part(raw: bytes, fmt: str, seconds: Optional[float] = None) -> dict[str, Any]:
    """One ``input_audio`` part; the probed ``seconds`` is recorded off-wire for the audio budget."""
    if len(raw) > _MAX_INLINE_AUDIO_BYTES:
        raise MediaUnavailable("the audio is over the 50 MiB inline limit")
    part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": fmt}}
    _remember_duration(part, seconds)
    return part


_UNKNOWN_LENGTH = "could not check the clip length"


@contextlib.contextmanager
def _file_errors() -> Iterator[None]:
    """A file-access failure (permissions, a vanished file) is one skipped clip, never an aborted turn."""
    try:
        yield
    except OSError as exc:
        raise MediaUnavailable("the file could not be read") from exc


def _wav_seconds(p: Path) -> Optional[float]:
    """A WAV file's length from its own header (``fmt`` byte rate, ``data`` chunk size); None when unparseable."""
    with p.open("rb") as fh:
        head = fh.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return None
        rate = 0
        while len(chunk := fh.read(8)) == 8:
            cid, size = chunk[:4], int.from_bytes(chunk[4:], "little")
            if cid == b"fmt ":
                fmt = fh.read(size)
                rate = int.from_bytes(fmt[8:12], "little") if len(fmt) >= 12 else 0
                size -= len(fmt)
            elif cid == b"data":
                data = min(size, max(p.stat().st_size - fh.tell(), 0))  # streamed WAVs write 0xFFFFFFFF
                return data / rate if rate > 0 else None
            fh.seek(size + (size & 1), 1)
    return None


def prepare_audio(path: str | Path) -> PreparedMedia:
    """One ``input_audio`` part for an audio file. WAV/MP3 under the size cap pass through untouched;
    anything else is converted to MP3. Raises :class:`MediaUnavailable` past 20 minutes, when the length
    cannot be checked (no ffprobe and not a WAV), or on failure."""
    p = Path(path)
    _check_readable(p)
    with _file_errors():
        duration = _probe(p).duration
        if duration is None and p.suffix.lower() == ".wav":
            duration = _wav_seconds(p)
        if duration is None:  # unchecked, a long clip would be refused upstream or silently cut by ``-t``
            raise MediaUnavailable(_UNKNOWN_LENGTH)
        if duration > MAX_AUDIO_SECONDS:
            raise MediaUnavailable(f"the clip is {_fmt_duration(duration)}, over the model's 20-minute limit")
        fmt = _PASSTHROUGH_FORMATS.get(p.suffix.lower())
        if fmt and p.stat().st_size <= _MAX_INLINE_AUDIO_BYTES:
            part = _audio_part(p.read_bytes(), fmt, duration)
        else:
            with tempfile.TemporaryDirectory(prefix="hermes_audio_") as td:
                part = _audio_part(*_encode_audio(_require_ffmpeg(), p, Path(td)), duration)
    return PreparedMedia("audio", str(path), [part], f"[Audio attached at: {path} | {_fmt_duration(duration)}]")


def _check_readable(p: Path) -> None:
    if not p.is_file():
        raise MediaUnavailable("the file is missing")
    try:
        from agent.file_safety import raise_if_read_blocked

        raise_if_read_blocked(str(p))
    except ValueError as exc:
        raise MediaUnavailable(str(exc)) from exc
    except ImportError:
        pass


def frame_sampling_runs(
    ffmpeg: str, src: Path, out_dir: Path, duration: Optional[float], *, max_frames: int, max_fps: float,
    fallback_frames: int,
) -> tuple[float, list[list[str]]]:
    """``(fps, argvs)`` to sample a video's frames as ``out_dir/frame_NNNN.jpg`` (≤ 768 px, JPEG q4):
    uniformly, ≤ *max_frames* at ≤ *max_fps*; then, for a clip shorter than one sample, up to
    *fallback_frames* frames unsampled. Callers run the argvs in order with their own runner (sync
    here, cancellable async in ``video_analyze``) and stop at the first that wrote frames."""
    fps = max_fps if not duration else max(min(max_fps, max_frames / duration), 1e-6)
    head = [ffmpeg, "-v", "error", "-y", "-i", str(src), "-vf"]
    tail = ["-q:v", "4", str(out_dir / "frame_%04d.jpg")]
    return fps, [[*head, f"fps={fps:.6g},{_SCALE_FILTER}", "-frames:v", str(max_frames), *tail],
                 [*head, _SCALE_FILTER, "-frames:v", str(fallback_frames), *tail]]


def _extract_frames(ffmpeg: str, src: Path, out_dir: Path, duration: Optional[float]) -> tuple[list[dict[str, Any]], float]:
    fps, runs = frame_sampling_runs(ffmpeg, src, out_dir, duration, max_frames=_MAX_FRAMES, max_fps=_MAX_FPS,
                                    fallback_frames=_MAX_FRAMES)
    for argv in runs:
        try:
            _run(argv)
        except subprocess.TimeoutExpired as exc:
            raise MediaUnavailable("frame extraction timed out") from exc
        frames = sorted(out_dir.glob("frame_*.jpg"))
        if frames:
            return [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode("ascii")}}
                    for f in frames], fps
    raise MediaUnavailable("ffmpeg could not decode any video frames")


def prepare_video(path: str | Path, *, include_audio: bool) -> PreparedMedia:
    """Uniformly sampled JPEG frames (≤ 32, ≤ 2 fps, ≤ 768 px) plus, when *include_audio* and the
    file has a soundtrack, the soundtrack as one ``input_audio`` part. The hint states the sampling
    so the model can place what it sees and hears in time."""
    p = Path(path)
    _check_readable(p)
    ffmpeg = _require_ffmpeg()
    with _file_errors():
        return _prepare_video(p, path, ffmpeg, include_audio)


def _prepare_video(p: Path, path: str | Path, ffmpeg: str, include_audio: bool) -> PreparedMedia:
    probe = _probe(p)
    with tempfile.TemporaryDirectory(prefix="hermes_video_") as td:
        frames, fps = _extract_frames(ffmpeg, p, Path(td), probe.duration)
        sound = "no soundtrack"
        audio: list[dict[str, Any]] = []
        if probe.has_audio and not include_audio:
            sound = "soundtrack not sent (this model does not take audio)"
        elif probe.has_audio and probe.duration is None:  # ``-t`` would cut it silently
            sound = f"soundtrack not sent ({_UNKNOWN_LENGTH})"
        elif probe.has_audio and (probe.duration or 0.0) > MAX_AUDIO_SECONDS:
            sound = "soundtrack not sent (over the model's 20-minute audio limit)"
        elif probe.has_audio:
            try:
                audio = [_audio_part(*_encode_audio(ffmpeg, p, Path(td)), probe.duration)]
                sound = "soundtrack attached as audio"
            except MediaUnavailable as exc:
                sound = f"soundtrack not sent ({exc})"
    step = 1.0 / fps
    last = (len(frames) - 1) * step
    sampling = f"{len(frames)} frame{'s' if len(frames) != 1 else ''} in order, one every {step:.2g}s from t=0s to t={last:.1f}s"
    # The label opens the video's part group (frames, then its soundtrack) and the group ends at the next
    # text part or the end of the message: a converter can find exactly this video's parts by that rule.
    label = {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}{path} | {sampling}; {sound}]"}
    hint = f"[Video attached at: {path} | {_fmt_duration(probe.duration)}]"
    return PreparedMedia("video", str(path), [label, *frames, *audio], hint)


# ── Turn assembly ──────────────────────────────────────────────────────────

_DEFAULT_MEDIA_CAPTION = "What's in this attachment?"


def build_native_media_parts(
    user_text: str,
    image_paths: Iterable[str] = (),
    *,
    audio_paths: Iterable[str] = (),
    video_paths: Iterable[str] = (),
    video_audio: bool = True,
    image_urls: Optional[list[str]] = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """``content`` for a user turn with images, audio and video. Images go through
    :func:`agent.image_routing.build_native_content_parts`; each clip adds a hint line to the one text
    part and its parts after the images. Returns ``(parts, skipped)`` with ``skipped`` as
    ``(path, reason)`` for every attachment that could not be sent, so the caller can say why."""
    from agent.image_routing import build_native_content_parts

    prepared: list[PreparedMedia] = []
    skipped: list[tuple[str, str]] = []
    jobs = [(a, lambda x: prepare_audio(x)) for a in audio_paths]
    jobs += [(v, lambda x: prepare_video(x, include_audio=video_audio)) for v in video_paths]
    for raw, prep in jobs:
        try:
            prepared.append(prep(raw))
        except MediaUnavailable as exc:
            skipped.append((str(raw), str(exc)))
    parts, bad_images = build_native_content_parts(user_text, list(image_paths), image_urls)
    skipped += [(p, "the image could not be read") for p in bad_images]
    if not prepared:
        return parts, skipped
    hints = "\n".join(m.hint for m in prepared)
    if parts:  # [text, *images]; with images the text already ends in their hint block
        rest = parts[1:]
        sep = "\n" if rest else "\n\n"
        head = {"type": "text", "text": f"{parts[0]['text']}{sep}{hints}"}
    else:
        head, rest = {"type": "text", "text": f"{_DEFAULT_MEDIA_CAPTION}\n\n{hints}"}, []
    return [head, *rest, *(part for m in prepared for part in m.parts)], skipped


def audio_context_tokens(msg: Any) -> int:
    """Context cost of every audio part one message sends: chat ``content`` (a ``_multimodal`` tool
    envelope included) and a Responses item's ``output`` (converted tool results). Each clip is priced
    by :func:`audio_parts_seconds`, the same durations the request audio budget retires by."""
    if not isinstance(msg, dict):
        return 0
    content = msg.get("content")
    if isinstance(content, dict) and content.get("_multimodal"):
        content = content.get("content")
    return sum(int(seconds) * _AUDIO_CONTEXT_TOKENS_PER_SECOND
               for parts in (content, msg.get("output")) if isinstance(parts, list)
               for _, seconds, _ in audio_parts_seconds(parts))


# ── Clip durations (one source for the audio budget and the context estimate) ──

_AUDIO_HINT_RE = re.compile(r"\[Audio attached at: (.+?) \| ([^\]\n]*)\]")
_MEDIA_HINT_RE = re.compile(r"\[(?:Audio|Video) attached at: (.+?) \| ([^\]\n]*)\]")
_DURATION_RE = re.compile(r"^(?:(\d+)m)?(\d+(?:\.\d+)?)s$")


def _part_text(part: Any) -> Optional[str]:
    if isinstance(part, str):
        return part
    if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
        return str(part.get("text") or "")
    return None


def _is_audio_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in AUDIO_PART_TYPES


def video_group_path(part: Any) -> Optional[str]:
    """The video path a group label part names, None for any other part."""
    text = _part_text(part)
    if text is None or not text.startswith(VIDEO_GROUP_LABEL_PREFIX):
        return None
    return text[len(VIDEO_GROUP_LABEL_PREFIX):].split(" | ", 1)[0].rstrip("]")


def audio_part_paths(parts: list) -> list[Optional[str]]:
    """Source path of each audio part, in order: a video's soundtrack names the video (its group
    label), a clip takes the next ``[Audio attached at: …]`` hint, anything else is None."""
    hints = [m.group(1) for p in parts if (t := _part_text(p)) for m in _AUDIO_HINT_RE.finditer(t)]
    paths: list[Optional[str]] = []
    group: Optional[str] = None
    for part in parts:
        if _part_text(part) is not None:
            group = video_group_path(part)
        elif _is_audio_part(part):
            paths.append(group if group else (hints.pop(0) if hints else None))
    return paths


def _hint_seconds(label: str) -> Optional[float]:
    """``3.1s`` / ``8m00s`` (the hint's duration label) in seconds; None for ``length unknown``."""
    m = _DURATION_RE.match(label.strip())
    return int(m.group(1) or 0) * 60 + float(m.group(2)) if m else None


def audio_parts_seconds(parts: list) -> list[tuple[int, float, bool]]:
    """``(part index, seconds, known)`` for each audio part of one message, oldest first. ``known``
    means a probed duration: recorded when this process prepared the clip, else stated by the turn's
    ``[Audio|Video attached at: <path> | 8m00s]`` hint. Otherwise a header-aware size estimate."""
    hinted = {m.group(1): _hint_seconds(m.group(2)) for p in parts if (t := _part_text(p)) for m in _MEDIA_HINT_RE.finditer(t)}
    paths = iter(audio_part_paths(parts))
    out: list[tuple[int, float, bool]] = []
    for j, part in enumerate(parts):
        if not _is_audio_part(part):
            continue
        path = next(paths)
        seconds = known_audio_part_seconds(part)
        if seconds is None and path is not None:
            seconds = hinted.get(path)
        out.append((j, seconds, True) if seconds is not None else (j, audio_part_seconds_estimate(part), False))
    return out


def _audio_payload(part: Any) -> tuple[str, str]:
    """``(base64 data, format)`` of an audio part in either wire shape; ``("", "")`` otherwise."""
    if not isinstance(part, dict):
        return "", ""
    payload = part.get("input_audio")
    if isinstance(payload, dict):
        return str(payload.get("data") or ""), str(payload.get("format") or "")
    url = part.get("audio_url")
    if isinstance(url, str):
        return url.split(",", 1)[-1], "wav" if url.startswith("data:audio/wav") else "mp3"
    return "", ""


# Probed durations of the clips this process built, keyed by payload digest. Kept off the part
# itself: every converter forwards part dicts, and providers reject unknown keys.
_KNOWN_DURATIONS: OrderedDict[str, float] = OrderedDict()
_CACHE_SIZE = 256


def audio_payload_digest(part: Any) -> str:
    """sha256 of the whole base64 payload (``file_id`` for an uploaded clip; "" for a non-audio
    part). Whole-payload, never sampled: two recordings with equal length and silent ends differ."""
    data, _ = _audio_payload(part)
    if not data:
        data = str(part.get("file_id") or "") if isinstance(part, dict) else ""
    return hashlib.sha256(data.encode("utf-8", "replace")).hexdigest() if data else ""


def _remember_duration(part: dict[str, Any], seconds: Optional[float]) -> None:
    if seconds and seconds > 0:
        _KNOWN_DURATIONS[audio_payload_digest(part)] = float(seconds)
        while len(_KNOWN_DURATIONS) > _CACHE_SIZE:
            _KNOWN_DURATIONS.popitem(last=False)


def known_audio_part_seconds(part: Any) -> Optional[float]:
    """The probed duration of a clip this process prepared, None when it was not recorded."""
    digest = audio_payload_digest(part)
    return _KNOWN_DURATIONS.get(digest) if digest else None


# MPEG audio bitrates (kbps) by [version is MPEG-1][layer index 1..3][bitrate index].
_MP3_BITRATES = {
    (True, 1): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),   # Layer III
    (True, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),  # Layer II
    (True, 3): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),  # Layer I
    (False, 1): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (False, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (False, 3): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
}


def _estimated_bytes_per_second(data: str, fmt: str) -> int:
    """Raw bytes per second from the payload's own header (WAV byte rate, first MP3 frame's
    bitrate), else 16 kHz mono WAV / 64 kbps."""
    fallback = 32_000 if fmt == "wav" else 8_000
    try:
        head = base64.b64decode(data[:16384][: len(data[:16384]) // 4 * 4])
    except (ValueError, TypeError):
        return fallback
    if fmt == "wav":
        if head[:4] == b"RIFF" and head[8:12] == b"WAVE" and len(head) >= 32:
            rate = int.from_bytes(head[28:32], "little")
            return rate if rate > 0 else fallback
        return fallback
    pos = 0
    if head[:3] == b"ID3" and len(head) >= 10:  # skip an ID3v2 tag (syncsafe size)
        pos = 10 + sum((b & 0x7F) << (7 * (3 - i)) for i, b in enumerate(head[6:10]))
    for i in range(pos, len(head) - 3):
        b1, b2 = head[i + 1], head[i + 2]
        if head[i] != 0xFF or (b1 & 0xE0) != 0xE0:
            continue
        version, layer, index = (b1 >> 3) & 3, (b1 >> 1) & 3, b2 >> 4
        if version == 1 or layer == 0 or index in (0, 15):
            continue
        kbps = _MP3_BITRATES[(version == 3, layer)][index]
        return kbps * 125
    return fallback


def audio_part_seconds_estimate(part: Any) -> float:
    """Clip length from its payload alone: recorded probe duration, else a header-aware size estimate."""
    known = known_audio_part_seconds(part)
    if known is not None:
        return known
    data, fmt = _audio_payload(part)
    if not data:
        return 0.0
    return max(1.0, (len(data) * 3 // 4) / _estimated_bytes_per_second(data, fmt))


def audio_part_context_tokens(part: Any) -> int:
    """Context cost of one audio part (OpenAI: ~600 tokens per minute), from the probed duration
    when this process prepared the clip, else from the payload's header bitrate. Never prices the
    base64 text itself."""
    seconds = audio_part_seconds_estimate(part)
    return int(seconds) * _AUDIO_CONTEXT_TOKENS_PER_SECOND if seconds else 0


__all__ = [
    "AUDIO_EXTENSIONS",
    "AUDIO_PART_TYPES",
    "MAX_AUDIO_SECONDS",
    "VIDEO_EXTENSIONS",
    "VIDEO_GROUP_LABEL_PREFIX",
    "VOICE_NOTE_MARKER",
    "MediaUnavailable",
    "PreparedMedia",
    "VoiceNote",
    "audio_context_tokens",
    "audio_part_context_tokens",
    "audio_part_paths",
    "audio_part_seconds_estimate",
    "audio_parts_seconds",
    "audio_payload_digest",
    "build_native_media_parts",
    "can_send_voice_notes",
    "decide_media_input_mode",
    "frame_sampling_runs",
    "known_audio_part_seconds",
    "lookup_supports_audio",
    "media_duration_label",
    "media_kind",
    "prepare_audio",
    "prepare_video",
    "split_media_paths",
    "video_group_path",
    "voice_note_turn",
]
