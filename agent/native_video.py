"""The real video file on chat-completions routes whose model takes video (Gemini, Qwen, MiMo, Kimi, GLM...).

History always holds a video as its portable group (label, sampled frames, soundtrack; ``agent.media_input``),
the one shape every route accepts. For each request to a route that lists ``video`` input,
:func:`attach_native_videos` swaps a group for one ``video_url`` part carrying the file, so a model switch, a
fallback or a refusal needs nothing undone. GPT-6.3 Astra is not such a route: it reads video through its
``video_read`` tool (``agent.transports.video_read``).

Request bodies are capped (Nous Portal: 10 MB), so a clip over its share, or not an MP4, is re-encoded once to
fit. A clip that cannot fit at a watchable bitrate stays as frames, and so does an older clip once newer ones
have used up the request's share.
"""

from __future__ import annotations

import base64
import logging
import subprocess
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

from utils import base_url_host_matches

logger = logging.getLogger(__name__)

# Raw video bytes one request may carry: base64 adds a third, and text, tools and images need the rest.
_REQUEST_VIDEO_BYTES = 10 * 1024 * 1024
_NOUS_REQUEST_VIDEO_BYTES = 5 * 1024 * 1024  # the Portal answers 413 past a 10 MB body
_AUDIO_KBPS = 48
_MIN_VIDEO_KBPS = 60  # below this the picture is worse than the sampled frames
_MAX_VIDEO_KBPS = 2500
_ENCODE_TIMEOUT = 180.0
# HTTP statuses a route answers when it will not take the video part (or a body this large).
_REFUSAL_STATUSES = frozenset({400, 404, 413, 415, 422})

# (path, mtime_ns, size, cap) -> MP4 bytes, or None when the clip cannot fit; bounded by total bytes.
_ENCODED: OrderedDict[tuple, Optional[bytes]] = OrderedDict()
_ENCODED_MAX_BYTES = 48 * 1024 * 1024
_ENCODED_LOCK = threading.Lock()


def _route_key(agent: Any) -> tuple[str, str]:
    return (str(getattr(agent, "provider", "") or "").strip(), str(getattr(agent, "model", "") or "").strip())


def route_takes_video(agent: Any, cfg: Any) -> bool:
    """The active route sends ``video_url`` parts and its model lists video input (and has not refused one)."""
    from agent.media_input import lookup_supports_video

    if getattr(agent, "api_mode", "") != "chat_completions" or _route_key(agent) in (getattr(agent, "_video_refused_by", None) or ()):
        return False
    provider, model = _route_key(agent)
    return lookup_supports_video(provider, model, cfg, requested_provider=getattr(agent, "requested_provider", "") or "") is True


def attach_native_videos(agent: Any, api_messages: list, cfg: Any) -> list:
    """*api_messages* with video groups replaced by the file itself, newest message first until the
    request's share is spent. Input never mutated; returned unchanged on any other route."""
    from agent.transports.video_read import _real_group_path

    agent._native_video_sent = False
    if not route_takes_video(agent, cfg):
        return api_messages
    # By host, not provider name: the Portal is also reached as a custom endpoint.
    nous = base_url_host_matches(str(getattr(agent, "base_url", "") or ""), "nousresearch.com")
    left = _NOUS_REQUEST_VIDEO_BYTES if nous else _REQUEST_VIDEO_BYTES
    out = list(api_messages)
    for i in range(len(out) - 1, -1, -1):
        content = out[i].get("content") if isinstance(out[i], dict) and out[i].get("role") == "user" else None
        if not isinstance(content, list):
            continue
        groups = {j: path for j in range(len(content)) if (path := _real_group_path(content, j))}
        files: dict[int, bytes] = {}
        for n, j in enumerate(groups):
            data = _mp4_within(groups[j], left // (len(groups) - n))
            if data:
                files[j] = data
                left -= len(data)
        if files:
            out[i] = {**out[i], "content": _swap(content, groups, files)}
            agent._native_video_sent = True
    return out


def _swap(content: list, groups: dict[int, str], files: dict[int, bytes]) -> list:
    parts: list = []
    skipping = False
    for j, part in enumerate(content):
        if j in files:
            url = "data:video/mp4;base64," + base64.b64encode(files[j]).decode("ascii")
            parts += [{"type": "text", "text": f"[Video file with its soundtrack: {groups[j]}]"}, {"type": "video_url", "video_url": {"url": url}}]
            skipping = True
        elif isinstance(part, dict) and part.get("type") == "text":
            skipping = False
            parts.append(part)
        elif not skipping:
            parts.append(part)
    return parts


def _mp4_within(path: str, cap: int) -> Optional[bytes]:
    """The clip as an MP4 of at most *cap* bytes: the file itself when it already is one, else one
    re-encode. None when it is gone, unreadable, not a video, or too long to fit."""
    from agent.media_input import MediaUnavailable, _check_readable, _probe

    p = Path(path)
    try:
        _check_readable(p)
        stat = p.stat()
        key = (str(p), stat.st_mtime_ns, stat.st_size, cap)
        with _ENCODED_LOCK:
            if key in _ENCODED:
                _ENCODED.move_to_end(key)
                return _ENCODED[key]
        probe = _probe(p)
        if not probe.has_video:
            data = None
        elif p.suffix.lower() == ".mp4" and stat.st_size <= cap:
            data = p.read_bytes()
        else:
            data = _shrink(p, cap, probe.duration, probe.has_audio)
    except (MediaUnavailable, OSError, subprocess.SubprocessError) as exc:
        logger.info("video kept as frames: %s", type(exc).__name__)
        return None
    with _ENCODED_LOCK:
        _ENCODED[key] = data
        while len(_ENCODED) > 1 and sum(len(v or b"") for v in _ENCODED.values()) > _ENCODED_MAX_BYTES:
            _ENCODED.popitem(last=False)
    return data


def _shrink(p: Path, cap: int, duration: Optional[float], has_audio: bool) -> Optional[bytes]:
    from agent.media_input import _require_ffmpeg, _run

    if not duration:
        return None
    ffmpeg = _require_ffmpeg()
    kbps = min(int(cap * 8 * 0.9 / duration / 1000) - (_AUDIO_KBPS if has_audio else 0), _MAX_VIDEO_KBPS)
    with tempfile.TemporaryDirectory(prefix="hermes_video_") as td:
        out = Path(td) / "clip.mp4"
        for rate in (kbps, int(kbps * 0.7)):  # a single-pass encode can overshoot its target once
            if rate < _MIN_VIDEO_KBPS:
                return None
            side, fps = (1280, "30") if rate >= 1000 else (768, "15") if rate >= 250 else (512, "5")
            scale = f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
            proc = _run([ffmpeg, "-v", "error", "-y", "-i", str(p), "-map", "0:V:0", "-map", "0:a:0?", "-vf", scale,
                         "-fpsmax", fps, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                         "-b:v", f"{rate}k", "-maxrate", f"{int(rate * 1.5)}k", "-bufsize", f"{rate * 2}k",
                         "-c:a", "aac", "-ac", "1", "-b:a", f"{_AUDIO_KBPS}k", "-movflags", "+faststart", str(out)],
                        timeout=_ENCODE_TIMEOUT)
            if proc.returncode != 0 or not out.is_file():
                return None
            if out.stat().st_size <= cap:
                return out.read_bytes()
    return None


def recover_video_refused(agent: Any, api_error: Any) -> bool:
    """The route refused a request that carried a video file: send this model frames for the rest of the
    session and retry. Fires at most once per route, since the next request carries no video file."""
    if getattr(agent, "_native_video_sent", False) is not True or getattr(api_error, "status_code", None) not in _REFUSAL_STATUSES:
        return False
    agent._video_refused_by = {*(getattr(agent, "_video_refused_by", None) or ()), _route_key(agent)}
    agent._native_video_sent = False
    return True


__all__ = ["attach_native_videos", "recover_video_refused", "route_takes_video"]
