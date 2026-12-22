"""GPT-6.3 Astra's native ``video_read`` tool in client execution mode (OpenAI API Responses only).

On api.openai.com the Responses converter replaces each labelled video group of a user message
(``agent.media_input.prepare_video``: label text, sampled frames, optional soundtrack) with one
``input_video_reference`` and declares ``{"type": "video_read", "execution": "client"}``. The model
then asks for metadata (``video_metadata_call``) or a segment (``video_read_call``: time range,
fps, frame size, optional crop, modalities). Those items become Hermes tool calls under the
reserved name :data:`VIDEO_READ_TOOL`, served here from the local file with ffmpeg; the converter
turns each call + result back into the original item + ``*_call_output`` on every replay.

Every other route (and any failure to resolve the file) keeps the pre-sampled frames group, and so
does every request built inside :func:`frames_only` (tool-free calls such as the iteration summary).
On Codex only, a regular function with the same reserved name can request a closer look at
the overview. Its calls and results stay ordinary function items, never native video items.

Ownership: there is no process-wide id registry. A ``video_id`` resolves only against video
groups in the calling conversation's user messages. Codex additionally authenticates the file
against the active profile and transcript, never a session id supplied in a message or tool call.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import stat
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, BinaryIO, Generator, Iterator, Optional

from agent.codex_headers import is_official_codex_base_url
from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)

VIDEO_READ_TOOL = "video_read"
# Models proven to take the client ``video_read`` tool on api.openai.com (dated snapshots and -pro follow).
VIDEO_READ_MODELS = frozenset({"gpt-6.3-astra"})
_MODEL_SUFFIX_RE = re.compile(r"^(?:-pro)?(?:-\d{4}-\d{2}-\d{2})?$")
CALL_TYPES = frozenset({"video_metadata_call", "video_read_call"})
WIRE_TOOL = {"type": "video_read", "execution": "client"}
# Text marker opening a served read's tool result; the JSON after it rebuilds the wire output on replay.
_RESULT_MARKER = "video_read result "
_MAX_FRAMES = 240
MAX_SEGMENT_READS = 4
_SEGMENT_FRAMES = 32
_SEGMENT_AUDIO_SECONDS = 32
_SEGMENT_BYTES = 8 * 1024 * 1024
_SEGMENT_SNAPSHOT_BYTES = 64 * 1024 * 1024  # Match the Desktop/TUI media upload ceiling.
# A signed attachment authorizes a single container, not a playlist or network stream.
_SEGMENT_INPUT_OPTIONS = ("-protocol_whitelist", "file", "-format_whitelist",
                          "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,asf,flv,ogg")
_SEGMENT_OUTPUT_OPTIONS = ("-frames:v", str(_SEGMENT_FRAMES), "-fps_mode", "passthrough", "-frame_pts", "1")
_PROC_FD = Path("/proc/self/fd")
_SEGMENT_KEY = secrets.token_bytes(32)
_MAX_SIDE = 2048
_MAX_RESULT_B64 = 40 * 1024 * 1024
# A read's soundtrack is 16 kHz mono 16-bit WAV: 32 000 bytes/s, base64 inflates by 4/3.
_AUDIO_B64_PER_SECOND = 32000 * 4 / 3
_MAX_AUDIO_SECONDS = 600.0
_TOO_LARGE = "That read is too large; use a shorter range, a lower fps or a smaller frame size."
_FFMPEG_TIMEOUT = 120.0
_UNAVAILABLE = "The video is no longer available to read."

_IMAGE_PART_TYPES = ("image_url", "input_image")
_FRAMES_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar("video_read_frames_only", default=False)


@contextlib.contextmanager
def frames_only() -> Iterator[None]:
    """Requests converted inside this block declare no ``video_read`` tool, so video groups stay frames."""
    token = _FRAMES_ONLY.set(True)
    try:
        yield
    finally:
        _FRAMES_ONLY.reset(token)


def references_allowed() -> bool:
    return not _FRAMES_ONLY.get()


def model_reads_video(model: Any) -> bool:
    name = str(model or "").strip().lower().rsplit("/", 1)[-1]
    return any(name.startswith(base) and _MODEL_SUFFIX_RE.match(name[len(base):]) for base in VIDEO_READ_MODELS)


def video_id_for(path: str) -> str:
    return "v-" + hashlib.sha1(path.encode("utf-8", "replace"), usedforsecurity=False).hexdigest()[:10]


def _segment_label(path: Path, session_id: str, fingerprint: str) -> str:
    # Authenticate the path and transcript without touching a possibly remote filesystem.
    binding = (hermes_home_key(), session_id, str(path.absolute()), fingerprint)
    tag = hmac.digest(_SEGMENT_KEY, json.dumps(binding).encode(), "sha256").hex()[:24]
    return f"v-{fingerprint}-{tag}"


def segment_id(path: Path, session_id: Optional[str] = None, *, include_audio: bool = False,
               file_stat: Optional[os.stat_result] = None) -> Optional[str]:
    """Sign only for a trusted transcript id, not a possibly shared prompt-cache scope."""
    if not isinstance(session_id, str) or not session_id.strip():
        return None
    st = file_stat if file_stat is not None else path.stat()
    if not stat.S_ISREG(st.st_mode):
        return None
    identity = (session_id, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    fingerprint = hmac.digest(_SEGMENT_KEY, json.dumps(identity).encode(), "sha256").hex()[:24]
    # Sign the attachment's audio policy too. Editing a visual-only label cannot grant audio access.
    return _segment_label(path, session_id, ("a-" if include_audio else "") + fingerprint)


def _group_path(text: str) -> Optional[str]:
    from agent.media_input import VIDEO_GROUP_LABEL_PREFIX

    if not text.startswith(VIDEO_GROUP_LABEL_PREFIX) or " | " not in text:
        return None
    return text[len(VIDEO_GROUP_LABEL_PREFIX):text.rindex(" | ")] or None


def _part_text(part: Any) -> Optional[str]:
    text = part.get("text") if isinstance(part, dict) and part.get("type") in ("text", "input_text") else None
    return text if isinstance(text, str) else None


def _real_group_path(content: list, index: int) -> Optional[str]:
    """Path of the video group whose label is ``content[index]``: the label must be followed by the
    sampled frames (``agent.media_input.prepare_video``); a lone label is just text."""
    path = _group_path(_part_text(content[index]) or "")
    nxt = content[index + 1] if index + 1 < len(content) else None
    if not path or not (isinstance(nxt, dict) and nxt.get("type") in _IMAGE_PART_TYPES):
        return None
    return path


def replace_video_groups(content: Any) -> tuple[Any, int]:
    """Chat parts with each labelled video group (label, frames, soundtrack) of a still-present file
    replaced by a relabelled text part + one ``input_video_reference``; ``(content, groups_replaced)``."""
    if not isinstance(content, list):
        return content, 0
    out: list[Any] = []
    replaced = 0
    skipping = False
    for index, part in enumerate(content):
        if _part_text(part) is not None:
            skipping = False
            path = _real_group_path(content, index)
            if path and Path(path).is_file():
                vid = video_id_for(path)
                out += [{"type": "text", "text": f"[Video {vid} from {path} | read it with video_read]"},
                        {"type": "input_video_reference", "execution": "client", "video_id": vid}]
                replaced += 1
                skipping = True
                continue
        if not skipping:
            out.append(part)
    return out, replaced


def conversation_videos(messages: Any) -> dict[str, str]:
    """``video_id -> path`` for every real video group in *messages*' user turns: exactly the
    references the converter sends for this conversation, and nothing else."""
    found: dict[str, str] = {}
    for msg in messages if isinstance(messages, list) else ():
        content = msg.get("content") if isinstance(msg, dict) and msg.get("role") == "user" else None
        if not isinstance(content, list):
            continue
        for index in range(len(content)):
            path = _real_group_path(content, index)
            if path:
                found[video_id_for(path)] = path
                # The request copy can name the same file by its short hard link. Keep both
                # IDs for replay, and always serve the conversation's original retained path.
                if "native-inputs" in path:
                    from gateway.session_ingress_media import native_inputs_root, short_media_path
                    original = Path(path)
                    if original.parent.parent == native_inputs_root() and (alias := short_media_path(original)):
                        found[video_id_for(str(alias))] = path
    return found


def codex_segment_route(provider: Any, base_url: Any, model: Any) -> bool:
    from agent.model_metadata import strip_codex_context_variant_suffix

    return (provider == "openai-codex" and is_official_codex_base_url(base_url or "")
            and model_reads_video(strip_codex_context_variant_suffix(model or "")) and references_allowed())


def _segment_sources(messages: list, session_id: Optional[str]) -> Iterator[tuple[str, str]]:
    if not isinstance(session_id, str) or not session_id.strip():
        return
    for msg in messages:
        parts = msg.get("content") if isinstance(msg, dict) and msg.get("role") == "user" else None
        if not isinstance(parts, list):
            continue
        for i, part in enumerate(parts):
            text = _part_text(part) or ""
            match = re.search(r"; video_id=(v-((?:a-)?[0-9a-f]{24})-[0-9a-f]{24})\]\Z", text)
            if not match or not (path := _real_group_path(parts, i)):
                continue
            try:
                source = Path(path).absolute()
                if not hmac.compare_digest(match[1], _segment_label(source, session_id, match[2])):
                    continue
                vid = segment_id(source, session_id, include_audio=match[1].startswith("v-a-"))
            except (OSError, ValueError):
                continue
            if vid and hmac.compare_digest(vid, match[1]):
                yield vid, str(source)


def segment_tool(messages: list, session_id: Optional[str] = None) -> Optional[dict]:
    if not next(_segment_sources(messages, session_id), None):
        return None
    return {
        "type": "function", "name": VIDEO_READ_TOOL, "strict": False,
        "description": "Inspect a short interval missed by the video overview. Use the video_id in its label. "
                       "Choose timestamped frames (default), audio alone or both. End exclusive. "
                       f"At most {_SEGMENT_FRAMES} frames and {_SEGMENT_AUDIO_SECONDS}s of sound per call, "
                       f"{MAX_SEGMENT_READS} calls per turn.",
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "video_id": {"type": "string"}, "start_seconds": {"type": "number", "minimum": 0},
            "end_seconds": {"type": "number"},
            "fps": {"type": "number", "minimum": 1, "maximum": 60, "description": "Required unless media is audio."},
            "media": {"type": "string", "enum": ["frames", "audio", "both"]},
        }, "required": ["video_id", "start_seconds", "end_seconds"]},
    }


# ── Wire items <-> Hermes tool calls ───────────────────────────────────────


def tool_call_from_item(item: Any) -> tuple[str, str]:
    """``(call_id, arguments_json)`` for a ``video_*_call`` output item; arguments keep every field
    the replay must resend: ``compression`` and the item ``id`` (a replayed call without it is a 400
    "Missing required parameter: 'input[N].id'", even with ``store: false``)."""
    raw = item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else (
        dict(item) if isinstance(item, dict) else {k: v for k, v in vars(item).items() if v is not None})
    args = {k: v for k, v in raw.items() if k != "call_id"}
    return str(raw.get("call_id") or ""), json.dumps(args, ensure_ascii=False, sort_keys=True)


def call_item(arguments: Any, wire_call_id: str) -> Optional[dict[str, Any]]:
    """The original call item for replay, or None when *arguments* are not a stored video call."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except (TypeError, ValueError):
        return None
    if not isinstance(args, dict) or args.get("type") not in CALL_TYPES:
        return None
    return {**args, "call_id": wire_call_id, "execution": "client"}


def output_item(call_type: str, wire_call_id: str, content: Any) -> dict[str, Any]:
    """``*_call_output`` for a served call from its stored tool content (frames dropped from saved
    history become a short string, so a resumed session still sends a valid pair)."""
    kind = "video_metadata_call_output" if call_type == "video_metadata_call" else "video_read_call_output"
    item: dict[str, Any] = {"type": kind, "call_id": wire_call_id, "execution": "client"}
    if kind == "video_read_call_output":
        item["status"] = "completed"
    text = content if isinstance(content, str) else "\n".join(
        str(p.get("text") or "") for p in content or [] if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    if kind == "video_metadata_call_output":
        try:
            meta = json.loads(text)
        except (TypeError, ValueError):
            meta = None
        item["output"] = meta if isinstance(meta, dict) and "duration_seconds" in meta else (text or _UNAVAILABLE)[:300]
        return item
    item["output"] = _read_output(text, content if isinstance(content, list) else [])
    return item


def _read_output(text: str, parts: list) -> Any:
    head = text.find(_RESULT_MARKER)
    if head < 0:
        return (text or _UNAVAILABLE)[:300]
    try:
        meta = json.loads(text[head + len(_RESULT_MARKER):].splitlines()[0])
    except (ValueError, IndexError):
        return _UNAVAILABLE
    images = [p for p in parts if isinstance(p, dict) and p.get("type") in ("image_url", "input_image")]
    audio = next((p for p in parts if isinstance(p, dict) and p.get("type") in ("input_audio", "audio")), None)
    out: dict[str, Any] = {}
    stamps = meta.get("timestamps") or []
    if stamps and len(images) == len(stamps):
        urls = [p["image_url"]["url"] if isinstance(p.get("image_url"), dict) else p.get("image_url") for p in images]
        out["frames"] = [{"timestamp_seconds": t, "image_url": u} for t, u in zip(stamps, urls)]
    if audio is not None and meta.get("audio_start") is not None:
        data = (audio.get("input_audio") or {}).get("data") if isinstance(audio.get("input_audio"), dict) else None
        url = f"data:audio/wav;base64,{data}" if data else audio.get("audio_url")
        if isinstance(url, str) and url.startswith("data:audio/"):
            out["audio"] = {"start_seconds": meta["audio_start"], "audio_url": url}
    return out or "The frames and audio from this earlier read are no longer available; read the range again."


# ── Serving a call from the local file ─────────────────────────────────────


def _tool(name: str) -> Optional[str]:
    from hermes_platform.resolver import locate_command

    cmd = locate_command(name).command
    return cmd[0] if cmd else None


def _run(cmd: list[str], timeout: float = _FFMPEG_TIMEOUT, *, pass_fds: tuple[int, ...] = ()) -> subprocess.CompletedProcess:
    from terminal_backends.local import build_subprocess_env

    return subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                          env=build_subprocess_env(), pass_fds=pass_fds)


def _metadata(path: str) -> dict[str, Any]:
    ffprobe = _tool("ffprobe")
    if not ffprobe:
        raise LookupError("The video cannot be inspected on this machine.")
    proc = _run([ffprobe, "-v", "error", "-show_entries",
                 "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate", "-of", "json", path], 30.0)
    data = json.loads(proc.stdout.decode("utf-8", "replace") or "{}") if proc.returncode == 0 else {}
    streams = [s for s in data.get("streams") or [] if isinstance(s, dict)]
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise LookupError("The file has no readable video stream.")

    def rate(value: Any) -> float:
        num, _, den = str(value or "0/1").partition("/")
        try:
            return float(num) / float(den or 1) if float(den or 1) else 0.0
        except ValueError:
            return 0.0
    fps = rate(video.get("avg_frame_rate")) or rate(video.get("r_frame_rate"))
    return {
        "duration_seconds": round(float((data.get("format") or {}).get("duration") or 0), 3),
        "width": int(video.get("width") or 0), "height": int(video.get("height") or 0),
        "source_fps": round(fps, 3), "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def _frame_rate(spec: dict) -> float:
    fps = float(spec.get("fps") or 1)
    if not 0 < fps <= 60:
        raise LookupError("Frame rate must be between 0 and 60 fps.")
    return fps


def _preflight(start: float, end: float, modalities: Any, spec: dict, has_audio: bool) -> int:
    """Refuse a read the caps would reject BEFORE decoding anything; returns the audio byte reserve."""
    if "frames" in modalities and (end - start) * _frame_rate(spec) > _MAX_FRAMES:
        raise LookupError(f"That read asks for more than {_MAX_FRAMES} frames; use a shorter range or a lower fps.")
    if not ("audio" in modalities and has_audio):
        return 0
    if end - start > _MAX_AUDIO_SECONDS:
        raise LookupError(f"That read asks for more than {_MAX_AUDIO_SECONDS:g}s of audio; use a shorter range.")
    reserve = int(max(end - start, 0.0125) * _AUDIO_B64_PER_SECOND) + 1024
    if reserve > _MAX_RESULT_B64:
        raise LookupError(_TOO_LARGE)
    return reserve


def _frames(ffmpeg: str, path: str, start: float, end: float, spec: dict, td: Path,
            budget: int, *, segment: bool = False, pass_fds: tuple[int, ...] = ()) -> tuple[list[float], list[str], str]:
    fps = _frame_rate(spec)
    size = spec.get("size")
    w, h = (int(size.get("width") or 0), int(size.get("height") or 0)) if isinstance(size, dict) else (0, 0)
    filters = [f"fps={fps:.6g}"]
    crop = spec.get("crop")
    if isinstance(crop, dict) and crop:
        cx, cy = int(crop.get("x", crop.get("left", 0)) or 0), int(crop.get("y", crop.get("top", 0)) or 0)
        cw, ch = int(crop.get("width") or 0), int(crop.get("height") or 0)
        if cw > 0 and ch > 0:
            filters.append(f"crop={cw}:{ch}:{cx}:{cy}")
    if w > 0 and h > 0:
        filters.append(f"scale={min(w, _MAX_SIDE)}:{min(h, _MAX_SIDE)}")
    else:
        max_side = 768 if segment else _MAX_SIDE
        filters.append(f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease")
    # A seek between source frames can leave a nonzero first output PTS. Keep the fps filter's
    # actual ticks in segment filenames instead of assuming that the first frame starts at zero.
    inputs, outputs = (_SEGMENT_INPUT_OPTIONS, _SEGMENT_OUTPUT_OPTIONS) if segment else ((), ())
    proc = _run([ffmpeg, "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", *inputs, "-i", path,
                 "-vf", ",".join(filters), "-q:v", "4", *outputs,
                 str(td / "f_%05d.jpg")], pass_fds=pass_fds)
    files = sorted(td.glob("f_*.jpg"))
    if proc.returncode != 0 and not files:
        raise LookupError("The frames for that range could not be decoded.")
    ticks = [int(f.stem[2:]) for f in files] if segment else range(len(files))
    stamps = [round(start + i / fps, 3) for i in ticks]
    kept: list[float] = []
    urls: list[str] = []
    used = 0
    for stamp, frame in zip(stamps, files):
        if stamp >= end:
            continue
        # Running budget from the file size: a read over the cap stops before encoding the rest.
        used += (frame.stat().st_size + 2) // 3 * 4 + 64
        if used > budget:
            raise LookupError(_TOO_LARGE)
        kept.append(stamp)
        urls.append("data:image/jpeg;base64," + base64.b64encode(frame.read_bytes()).decode("ascii"))
    return kept, urls, f"{len(kept)} frames at {fps:g} fps" + (f" ({w}x{h})" if w and h else "")


def _valid_segment(args: Any) -> bool:
    if not isinstance(args, dict) or args.keys() - {"media", "fps"} != {"video_id", "start_seconds", "end_seconds"}:
        return False
    media = args.get("media", "frames")
    if not isinstance(args["video_id"], str) or media not in ("frames", "audio", "both"):
        return False
    start, end = args["start_seconds"], args["end_seconds"]
    fps = args.get("fps", 1 if media == "audio" else None)
    if not all(type(value) in (int, float) for value in (start, end, fps)):
        return False
    # Bound timestamps before arithmetic (including non-finite floats and arbitrarily large JSON ints).
    if not (0 <= start < end <= 1e9 and 1 <= fps <= 60):
        return False
    # Decimal endpoints can round just above 32 (e.g. 32.4–64.4s or 4.1–5.7s at 20 fps).
    # FFmpeg enforces the duration at microsecond precision and has a hard frame cap.
    if media != "frames" and end - start > _SEGMENT_AUDIO_SECONDS + 1e-9:
        return False
    return media == "audio" or (end - start) * fps <= _SEGMENT_FRAMES + 1e-9


def _snapshot_segment(source: BinaryIO, size: int, target: Path) -> None:
    """Copy only the verified length into the read's private directory, even if the file grows."""
    if size > _SEGMENT_SNAPSHOT_BYTES:
        raise LookupError(f"The attachment exceeds this machine's {_SEGMENT_SNAPSHOT_BYTES // 1048576} MiB snapshot limit.")
    with target.open("xb") as out:
        while size:
            chunk = source.read(min(size, 1024 * 1024))
            if not chunk:
                raise LookupError(_UNAVAILABLE)
            out.write(chunk)
            size -= len(chunk)


@contextlib.contextmanager
def _segment_input(
    path: Path, vid: str, session_id: Optional[str], td: Path,
) -> Generator[tuple[str, tuple[int, ...]], None, None]:
    """Authenticate the open file and never let ffmpeg reopen the original pathname."""
    def opener(name: str, flags: int) -> int:
        # A FIFO substituted after lookup must not block the worker before fstat.
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    def verified_stat(fd: int) -> os.stat_result:
        st = os.fstat(fd)
        if segment_id(path, session_id, file_stat=st, include_audio=vid.startswith("v-a-")) != vid:
            raise LookupError(_UNAVAILABLE)
        return st

    with open(path, "rb", opener=opener) as source:
        fd = source.fileno()
        st = verified_stat(fd)
        fd_path = _PROC_FD / str(fd)
        if os.name == "posix" and fd_path.is_file() and os.path.samestat(st, fd_path.stat()):
            yield str(fd_path), (fd,)
            verified_stat(fd)  # Pinning protects against rename, not writes through another handle.
        else:
            snapshot = td / "source"
            _snapshot_segment(source, st.st_size, snapshot)
            verified_stat(fd)
            yield str(snapshot), ()


def _segment_audio(ffmpeg: str, source: str, start: float, end: float, td: Path, fds: tuple[int, ...]) -> Optional[str]:
    """Keep the same time origin as the frames, including a delayed soundtrack's leading silence."""
    out = td / "segment.wav"
    duration = f"{end - start:.6f}"
    proc = _run([ffmpeg, "-v", "error", "-ss", f"{start:.6f}", "-t", duration, *_SEGMENT_INPUT_OPTIONS,
                 "-i", source, "-map", "0:a:0", "-map_metadata", "-1", "-ac", "1", "-af", "aresample=16000:first_pts=0",
                 "-t", duration, "-fs", str(_SEGMENT_BYTES), "-c:a", "pcm_s16le", str(out)], pass_fds=fds)
    if proc.returncode or not out.is_file():
        return None
    if (out.stat().st_size + 2) // 3 * 4 > _SEGMENT_BYTES:
        raise LookupError(_TOO_LARGE)
    # FFmpeg can succeed with a header-only WAV for an interval beyond the soundtrack.
    with wave.open(str(out), "rb") as wav:
        if not wav.getnframes():
            return None
    return base64.b64encode(out.read_bytes()).decode("ascii")


def _decode_segment(ffmpeg: str, source: str, fds: tuple[int, ...], td: Path, args: dict) -> Any:
    media = args.get("media", "frames")
    start, end = args["start_seconds"], args["end_seconds"]
    audio = None
    if media != "frames" and args["video_id"].startswith("v-a-"):
        audio = _segment_audio(ffmpeg, source, start, end, td, fds)
    parts: list[dict[str, Any]] = []
    notes = []
    if media != "audio":
        budget = _SEGMENT_BYTES - len(audio or "")
        stamps, urls, note = _frames(ffmpeg, source, start, end, {"fps": args["fps"]}, td, budget,
                                     segment=True, pass_fds=fds)
        if len(stamps) > _SEGMENT_FRAMES:
            return _TOO_LARGE
        notes.append(note)
        for stamp, url in zip(stamps, urls):
            parts.extend([{"type": "text", "text": f"{stamp:.3f}s"}, {"type": "image_url", "image_url": {"url": url}}])
    if media != "frames":
        sound = f"audio from {start:.3f}s" if audio else "audio unavailable for this range"
        if not parts and not audio:
            return sound
        notes.append(sound)
        parts.append({"type": "text", "text": sound})
        if audio:
            parts.append({"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}})
    if not parts:
        return "Nothing could be read from that range."
    summary = f"[video_read {start:g}-{end:g}s: {', '.join(notes)}]"
    return {"_multimodal": True, "content": parts, "text_summary": summary}


def serve_segment(args: Any, messages: list, session_id: Optional[str] = None) -> Any:
    """Only a prepared local attachment is addressable, never a path from function arguments."""
    from agent.file_safety import raise_if_read_blocked

    if not _valid_segment(args):
        return (f"Specify video_id, start_seconds < end_seconds and media (frames, audio or both). "
                f"At most {_SEGMENT_AUDIO_SECONDS}s of audio. For frames specify 1–60 fps, at most {_SEGMENT_FRAMES} frames.")
    path = dict(_segment_sources(messages, session_id)).get(args["video_id"])
    if not path:
        return "Unknown video_id."
    try:
        raise_if_read_blocked(path)
        ffmpeg = _tool("ffmpeg")
        if not ffmpeg:
            return _UNAVAILABLE
        with tempfile.TemporaryDirectory(prefix="hermes_video_read_") as tmp:
            td = Path(tmp)
            with _segment_input(Path(path), args["video_id"], session_id, td) as (source, fds):
                return _decode_segment(ffmpeg, source, fds, td, args)
    except LookupError as exc:
        return str(exc)
    except (OSError, ValueError, subprocess.SubprocessError, wave.Error, EOFError):
        return _UNAVAILABLE


def _audio(ffmpeg: str, path: str, start: float, end: float, td: Path) -> Optional[str]:
    out = td / "clip.wav"
    if end - start < 0.0125:
        end = start + 0.0125
    proc = _run([ffmpeg, "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", path, "-vn",
                 "-ac", "1", "-ar", "16000", "-f", "wav", str(out)])
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size <= 44:
        return None
    return base64.b64encode(out.read_bytes()).decode("ascii")


def _resolve(args: dict, messages: Any) -> str:
    path = conversation_videos(messages).get(str(args.get("video_id") or ""))
    if not path or not Path(path).is_file():
        raise LookupError(_UNAVAILABLE if path else "Unknown video_id.")
    from agent.file_safety import raise_if_read_blocked

    try:
        raise_if_read_blocked(path)
    except ValueError as exc:
        raise LookupError("The video cannot be read.") from exc
    return path


def serve(args: Any, messages: Any = None) -> Any:
    """Answer one stored video call against the calling conversation's *messages*: metadata JSON
    (string), a multimodal envelope for a read, or a short reason string. Never raises."""
    try:
        if not isinstance(args, dict):
            args = json.loads(args) if isinstance(args, str) else {}
        path = _resolve(args, messages)
        if args.get("type") == "video_metadata_call":
            return json.dumps(_metadata(path))
        if args.get("type") != "video_read_call":
            return "Unsupported video call."
        return _serve_read(path, args)
    except LookupError as exc:
        return str(exc)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        logger.warning("video_read failed: %s", exc)
        return "The video could not be read; try a shorter range."


def _serve_read(path: str, args: dict) -> Any:
    ffmpeg = _tool("ffmpeg")
    if not ffmpeg:
        return "The video cannot be decoded on this machine."
    meta = _metadata(path)
    start = max(0.0, float(args.get("start_seconds") or 0))
    end = float(args.get("end_seconds") or meta["duration_seconds"] or start + 1)
    if meta["duration_seconds"]:
        end = min(end, meta["duration_seconds"])
    if end <= start:
        return "The requested range is empty or past the end of the video."
    modalities = args.get("modalities") or ["frames", "audio"]
    audio_reserve = _preflight(start, end, modalities, args.get("frames") or {}, bool(meta["has_audio"]))
    parts: list[dict[str, Any]] = []
    record: dict[str, Any] = {"video_id": args.get("video_id"), "start": start, "end": end}
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hermes_video_read_") as tmp:
        td = Path(tmp)
        if "frames" in modalities:
            stamps, urls, note = _frames(
                ffmpeg, path, start, end, args.get("frames") or {}, td, _MAX_RESULT_B64 - audio_reserve)
            record["timestamps"] = stamps
            parts += [{"type": "image_url", "image_url": {"url": u}} for u in urls]
            notes.append(note)
        if "audio" in modalities and meta["has_audio"]:
            data = _audio(ffmpeg, path, start, end, td)
            if data:
                record["audio_start"] = start
                parts.append({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}})
                notes.append(f"audio from {start:g}s")
    if not parts:
        return "Nothing could be read from that range."
    if sum(len(json.dumps(p)) for p in parts) > _MAX_RESULT_B64:
        return _TOO_LARGE
    summary = f"[video_read {args.get('video_id')} {start:g}-{end:g}s: {', '.join(notes)}]"
    head = {"type": "text", "text": f"{summary}\n{_RESULT_MARKER}{json.dumps(record, separators=(',', ':'))}"}
    return {"_multimodal": True, "content": [head, *parts], "text_summary": summary}


__all__ = [
    "CALL_TYPES", "MAX_SEGMENT_READS", "VIDEO_READ_MODELS", "VIDEO_READ_TOOL", "WIRE_TOOL", "call_item",
    "codex_segment_route", "conversation_videos", "frames_only", "model_reads_video", "output_item",
    "references_allowed", "replace_video_groups", "segment_id", "segment_tool", "serve", "serve_segment",
    "tool_call_from_item", "video_id_for",
]
