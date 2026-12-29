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
The tool is never offered to a model as a function; a call that cannot be served is answered
with a short output string, as the vendor contract asks.

Ownership: there is no process-wide id registry. A ``video_id`` resolves only against the calling
conversation's own messages, and only a real group (label followed by the frames the core sampled)
counts, so a label typed by a user or echoed by a model never makes a file readable.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import hashlib
import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator, Optional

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
_MAX_SIDE = 2048
_MAX_RESULT_B64 = 40 * 1024 * 1024
# A read's soundtrack is 16 kHz mono 16-bit WAV: 32 000 bytes/s, base64 inflates by 4/3.
_AUDIO_B64_PER_SECOND = 32000 * 4 / 3
_MAX_AUDIO_SECONDS = 600.0
_TOO_LARGE = "That read is too large; use a shorter range, a lower fps or a smaller frame size."
_FFMPEG_TIMEOUT = 120.0
_UNAVAILABLE = "The video is no longer available to read."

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


def _group_path(text: str) -> Optional[str]:
    from agent.media_input import VIDEO_GROUP_LABEL_PREFIX

    if not text.startswith(VIDEO_GROUP_LABEL_PREFIX) or " | " not in text:
        return None
    return text[len(VIDEO_GROUP_LABEL_PREFIX):text.rindex(" | ")] or None


def _part_text(part: Any) -> Optional[str]:
    text = part.get("text") if isinstance(part, dict) and part.get("type") in ("text", "input_text") else None
    return text if isinstance(text, str) else None


def _real_group_path(content: list, index: int, digest_of: Any = None) -> Optional[str]:
    """Path of the video group whose label is ``content[index]``: the label must be followed by the
    frames ``agent.media_input.prepare_video`` sampled from that file. A label someone wrote is just text,
    also beside an image of their own: it must never open a file they did not attach."""
    from agent.media_input import frames_came_from

    path = _group_path(_part_text(content[index]) or "")
    return path if path and frames_came_from(path, content[index + 1:], digest_of) else None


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


def _run(cmd: list[str], timeout: float = _FFMPEG_TIMEOUT) -> subprocess.CompletedProcess:
    from terminal_backends.local import build_subprocess_env

    return subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                          env=build_subprocess_env())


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
            budget: int) -> tuple[list[float], list[str], str]:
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
        filters.append(f"scale='min({_MAX_SIDE},iw)':'min({_MAX_SIDE},ih)':force_original_aspect_ratio=decrease")
    proc = _run([ffmpeg, "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", path,
                 "-vf", ",".join(filters), "-q:v", "4", str(td / "f_%05d.jpg")])
    files = sorted(td.glob("f_*.jpg"))
    if proc.returncode != 0 and not files:
        raise LookupError("The frames for that range could not be decoded.")
    stamps = [round(start + i / fps, 3) for i in range(len(files))]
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
    "CALL_TYPES", "VIDEO_READ_MODELS", "VIDEO_READ_TOOL", "WIRE_TOOL", "call_item", "conversation_videos",
    "frames_only", "model_reads_video", "output_item", "references_allowed", "replace_video_groups", "serve",
    "tool_call_from_item", "video_id_for",
]
