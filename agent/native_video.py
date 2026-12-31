"""The real video file on chat-completions routes whose model takes video (Gemini, Qwen, MiMo, Kimi, GLM...).

History always holds a video as its portable group (label, sampled frames, soundtrack; ``agent.media_input``),
the one shape every route accepts. For each request to a route that lists ``video`` input,
:func:`attach_native_videos` swaps a group for one ``video_url`` part carrying the file, so a model switch, a
fallback or a refusal needs nothing undone. GPT-6.3 Astra is not such a route: it reads video through its
``video_read`` tool (``agent.transports.video_read``).

What a clip was first sent as on a route (these exact bytes, or frames) is kept for the conversation, so later
requests repeat the same history and the provider's prompt cache holds. It changes once at most: when a new
clip needs the room and earlier ones hold over a quarter of it, those go back to frames together.

Request bodies are capped (Nous Portal: 10 MB), so a clip over its share, or not an MP4, is re-encoded once to
fit. A clip that cannot fit at a watchable bitrate stays as frames. The encode is kept beside the retained
attachment: encoding again gives other bytes, and an agent built for a later turn must repeat the first ones.
"""

from __future__ import annotations

import base64
import contextlib
import itertools
import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, Optional

from agent.media_input import MediaDigests
from utils import atomic_write_bytes, base_url_host_matches

logger = logging.getLogger(__name__)

# (video bytes one request may carry, whole request body) with room left for tools and the chat to grow.
_LIMITS = (10 * 1024 * 1024, 18_000_000)
_NOUS_LIMITS = (5 * 1024 * 1024, 9_500_000)  # the Portal answers 413 past a 10 MB body
_AUDIO_KBPS = 48
_MIN_VIDEO_KBPS = 60  # below this the picture is worse than the sampled frames
_MAX_VIDEO_KBPS = 2500
_ENCODE_TIMEOUT = 180.0
# A 400/422 has many causes; it is about the video only when it talks about the message's parts.
_ABOUT_MEDIA_RE = re.compile(r"video|content.?(?:part|type|block)|modalit|multimodal|media", re.IGNORECASE)


def _route_key(agent: Any) -> tuple[str, str, str]:
    return tuple(str(getattr(agent, a, "") or "").strip() for a in ("provider", "model", "base_url"))  # ty: ignore[invalid-return-type]


def route_takes_video(agent: Any, cfg: Any) -> bool:
    """The active route sends ``video_url`` parts and its model lists video input (and has not refused one)."""
    from agent.media_input import lookup_supports_video

    if getattr(agent, "api_mode", "") != "chat_completions" or _route_key(agent) in (getattr(agent, "_video_refused_by", None) or ()):
        return False
    provider, model, base_url = _route_key(agent)
    return lookup_supports_video(
        provider, model, cfg, requested_provider=getattr(agent, "requested_provider", "") or "",
        base_url=base_url or None) is True


class _Group(NamedTuple):
    message: int
    part: int
    path: str
    key: str  # path + the frames themselves: one clip, whatever position it moves to
    parts: list  # the frames and soundtrack the file stands in for

    @property
    def frames_size(self) -> int:
        return len(json.dumps(self.parts, default=str))


class _File(NamedTuple):
    size: int  # raw bytes
    url: str  # encoded once: every later request repeats it


def _video_groups(messages: list, digests: MediaDigests) -> list[_Group]:
    from agent.transports.video_read import _real_group_path

    found = []
    for i, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) and msg.get("role") == "user" else None
        if not isinstance(content, list):
            continue
        for j in range(len(content)):
            if path := _real_group_path(content, j, digests.frames):
                rest = itertools.takewhile(lambda p: isinstance(p, dict) and p.get("type") != "text", content[j + 1:])
                found.append(_Group(i, j, path, f"{path}|{digests.frames(content[j + 1:])}", list(rest)))
    return found


def attach_native_videos(agent: Any, api_messages: list, cfg: Any, digests: Optional[MediaDigests] = None) -> list:
    """*api_messages* with video groups replaced by the file itself, as first decided for each clip on this
    route. Input never mutated; returned unchanged on any other route."""
    if not route_takes_video(agent, cfg):
        return api_messages
    if not isinstance(getattr(agent, "_videos_sent", None), dict):
        agent._videos_sent = {}
    groups = _video_groups(api_messages, digests or MediaDigests())
    held = agent._videos_sent.get(_route_key(agent), {})
    sent: dict[str, Optional[_File]] = {g.key: held[g.key] for g in groups if g.key in held}
    agent._videos_sent[_route_key(agent)] = sent
    if any(g.key not in sent for g in groups):
        # By host, not provider name: the Portal is also reached as a custom endpoint.
        nous = base_url_host_matches(_route_key(agent)[2], "nousresearch.com")
        _place_new(groups, sent, len(json.dumps(api_messages, default=str)), _NOUS_LIMITS if nous else _LIMITS)
    out = list(api_messages)
    for i in {g.message for g in groups if sent[g.key]}:
        files = {g.part: (g.path, file.url) for g in groups if g.message == i and (file := sent[g.key])}
        out[i] = {**out[i], "content": _swap(out[i]["content"], files)}
        agent._native_video_sent = True
    return out


def _place_new(groups: list[_Group], sent: dict[str, Optional[_File]], body: int, limits: tuple[int, int]) -> None:
    """Decide what each clip not yet in *sent* goes out as, newest first. *body* is the request's size with
    every group as frames."""
    frames_size = [g.frames_size for g in groups]
    new = list({g.key: g for g in reversed(groups) if g.key not in sent}.values())

    def room() -> int:
        files = [(file.size, frames) for g, frames in zip(groups, frames_size) if (file := sent.get(g.key))]
        swapped = (body + sum(size * 4 // 3 - frames for size, frames in files)
                   - sum(frames for g, frames in zip(groups, frames_size) if g.key not in sent))
        return max(0, min(limits[0] - sum(size for size, _ in files), (limits[1] - swapped) * 3 // 4))

    earlier = sum(file.size for file in sent.values() if file)
    if earlier * 4 > limits[0] and sum(_size_wanted(g.path) for g in new) > room():
        sent.update(dict.fromkeys(sent))  # the newest clips matter most: earlier ones that crowd them make way, once
    for n, g in enumerate(new):
        data = _mp4_within(g.path, room() // (len(new) - n))
        sent[g.key] = _File(len(data), "data:video/mp4;base64," + base64.b64encode(data).decode("ascii")) if data else None


def _size_wanted(path: str) -> float:
    """Bytes the clip takes at full quality: untouched, or re-encoded at the best bitrate."""
    from agent.media_input import _probe

    encoded = (_probe(Path(path)).duration or float("inf")) * (_MAX_VIDEO_KBPS + _AUDIO_KBPS) * 125
    with contextlib.suppress(OSError):
        if path.lower().endswith(".mp4"):
            return min(encoded, Path(path).stat().st_size)
    return encoded


def _swap(content: list, files: dict[int, tuple[str, str]]) -> list:
    parts: list = []
    skipping = False
    for j, part in enumerate(content):
        if j in files:
            path, url = files[j]
            parts += [{"type": "text", "text": f"[Video file with its soundtrack: {path}]"}, {"type": "video_url", "video_url": {"url": url}}]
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
    from gateway.session_ingress_media import kept_encode_path

    p = Path(path)
    try:
        _check_readable(p)
        probe = _probe(p)
        if not probe.has_video:
            return None
        if p.suffix.lower() == ".mp4" and p.stat().st_size <= cap:
            return p.read_bytes()
        kept = kept_encode_path(p)
        if kept and kept.is_file() and kept.stat().st_size <= cap:
            return kept.read_bytes()
        data = _shrink(p, cap, probe.duration, probe.has_audio)
        if data and kept:
            with contextlib.suppress(OSError):
                atomic_write_bytes(kept, data, mode=0o600)
        return data
    except (MediaUnavailable, OSError, subprocess.SubprocessError) as exc:
        logger.info("video kept as frames: %s", type(exc).__name__)
        return None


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
    """The route refused a request because of the video file it carried: retry with frames. Too large (413)
    retires only the clips sent so far; a route that takes no video at all is remembered for the session."""
    status = getattr(api_error, "status_code", None)
    if getattr(agent, "_native_video_sent", False) is not True:
        return False
    if status == 413:
        sent = agent._videos_sent[_route_key(agent)]
        sent.update(dict.fromkeys(sent))
    elif status in (404, 415) or (status in (400, 422) and _ABOUT_MEDIA_RE.search(str(api_error))):
        agent._video_refused_by = {*(getattr(agent, "_video_refused_by", None) or ()), _route_key(agent)}
    else:
        return False
    agent._native_video_sent = False
    return True


def inherit_videos(fork: Any, parent: Any) -> None:
    """A fork replaying *parent*'s history sends the same clips the same way (same prompt-cache prefix)."""
    fork._videos_sent = {route: dict(sent) for route, sent in (getattr(parent, "_videos_sent", None) or {}).items()}
    fork._video_refused_by = set(getattr(parent, "_video_refused_by", None) or ())
    fork._clip_replay = dict(getattr(parent, "_clip_replay", None) or {})  # image_replay: clips of rebuilt rows


__all__ = ["attach_native_videos", "inherit_videos", "recover_video_refused", "route_takes_video"]
