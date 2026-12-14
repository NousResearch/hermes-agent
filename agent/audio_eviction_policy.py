"""Send-path audio policy: keep native audio legal for the route over a whole conversation.

Sibling of :mod:`agent.image_eviction_policy`, with the same cache reasoning. Every request
re-sends every earlier audio part, and OpenAI caps a request at 64 MiB of DECODED audio, earlier
turns and tool results included (error code ``audio_too_large``). Retiring a clip edits a message
the provider has already cached, so a keep-newest-N window would rewrite the prefix on every new
clip. Instead clips are held until the request would cross the limit, then the OLDEST are retired
in one batch, down to half the budget, so the next batch is another ~10 minutes of audio away.
The retired set is latched per session (like ``outbound_retired_image_ids``): a later request
never restores a clip an earlier one retired, which would rewrite the prefix back.

Decoded size is estimated from duration at 24 kHz 16-bit mono, 48,000 B/s: OpenAI's guide notes
two 15-minute clips can exceed the cap, which fits that rate. 20 minutes (~57.6 MB) leaves headroom
under 64 MiB (~23.3 minutes). The duration is the probed one (recorded when the clip was prepared, or
the turn's ``[Audio attached at: <path> | 8m00s]`` hint); only a clip with neither falls back to a
header-aware size estimate, and an estimate never retires the newest clip. When the budget is still
wrong, the one-shot ``audio_too_large`` recovery halves the session budget and retires again.

The same seam replaces audio with a text marker when the active route cannot take audio
(``decide_media_input_mode("audio", ...) != "native"``: a fallback provider, a model switch, a
resumed session on another model, an Anthropic/Bedrock wire) and collapses each video part group
to one marker when the route cannot take images. Every marker names the file so the model can
hand it to a tool. Nothing here mutates the caller's messages or their nested parts.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Iterable, NamedTuple, Optional

from agent.media_input import (
    AUDIO_PART_TYPES, VIDEO_GROUP_LABEL_PREFIX, audio_part_context_tokens, audio_part_seconds_estimate,
    audio_payload_digest, known_audio_part_seconds,
)

logger = logging.getLogger(__name__)

AUDIO_DECODED_BYTES_PER_SECOND = 48_000
OUTBOUND_AUDIO_LIMIT_BYTES = 64 * 1024 * 1024
OUTBOUND_AUDIO_BUDGET_SECONDS = 20 * 60
# A retire keeps at most this share of the budget, so retires come in batches, not per clip.
AUDIO_RETIRE_LOW_WATERMARK = 0.5

RETIRED = "an earlier clip was removed to stay under the request's audio limit"
UNSUPPORTED = "this model does not take audio input"
COMPACTED = "removed at context compaction"

_AUDIO_HINT_RE = re.compile(r"\[Audio attached at: (.+?) \| ([^\]\n]*)\]")
_MEDIA_HINT_RE = re.compile(r"\[(?:Audio|Video) attached at: (.+?) \| ([^\]\n]*)\]")
_DURATION_RE = re.compile(r"^(?:(\d+)m)?(\d+(?:\.\d+)?)s$")
_TEXT_TYPES = frozenset({"text", "input_text"})
_IMAGE_TYPES = frozenset({"image_url", "input_image", "image"})


def audio_marker(reason: str, path: Optional[str]) -> dict[str, str]:
    """``[audio omitted: <reason>; file at <path>]`` as a text part (the path clause only when known)."""
    where = f"; file at {path}" if path else ""
    return {"type": "text", "text": f"[audio omitted: {reason}{where}]"}


def video_marker(reason: str, path: str) -> dict[str, str]:
    return {"type": "text", "text": f"[video omitted: {reason}; file at {path}]"}


def _is_audio(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in AUDIO_PART_TYPES


def _text(part: Any) -> Optional[str]:
    if isinstance(part, str):
        return part
    if isinstance(part, dict) and part.get("type") in _TEXT_TYPES:
        return str(part.get("text") or "")
    return None


def _parts(msg: Any) -> Optional[list]:
    """The message's part list (unwrapping a ``_multimodal`` tool envelope), or None."""
    content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, dict) and content.get("_multimodal"):
        content = content.get("content")
    return content if isinstance(content, list) else None


def _with_parts(msg: dict, parts: list) -> dict:
    """Copy of ``msg`` carrying ``parts`` (inside the envelope when there is one); drops the
    ``api_content`` sidecar so a replay cannot resend the old bytes."""
    content = msg.get("content")
    new = {**msg, "content": {**content, "content": parts} if isinstance(content, dict) else parts}
    new.pop("api_content", None)
    return new


def video_group_path(part: Any) -> Optional[str]:
    text = _text(part)
    if text is None or not text.startswith(VIDEO_GROUP_LABEL_PREFIX):
        return None
    return text[len(VIDEO_GROUP_LABEL_PREFIX):].split(" | ", 1)[0].rstrip("]")


def audio_part_paths(parts: list) -> list[Optional[str]]:
    """Source path of each audio part, in order: a video's soundtrack names the video (its group
    label), a clip takes the next ``[Audio attached at: …]`` hint, anything else is None."""
    hints = [m.group(1) for p in parts if (t := _text(p)) for m in _AUDIO_HINT_RE.finditer(t)]
    paths: list[Optional[str]] = []
    group: Optional[str] = None
    for part in parts:
        if _text(part) is not None:
            group = video_group_path(part)
        elif _is_audio(part):
            paths.append(group if group else (hints.pop(0) if hints else None))
    return paths


def _hint_seconds(label: str) -> Optional[float]:
    """``3.1s`` / ``8m00s`` (the hint's duration label) in seconds; None for ``length unknown``."""
    m = _DURATION_RE.match(label.strip())
    return int(m.group(1) or 0) * 60 + float(m.group(2)) if m else None


class _Clip(NamedTuple):
    msg: int
    part: int
    key: str
    seconds: float
    known: bool  # a probed duration (recorded at prepare time or stated by the turn's hint), not a size estimate


def _clips(api_messages: list) -> list[_Clip]:
    """Every audio part, oldest first. The key is the whole-payload digest plus its occurrence
    number, so a re-sent identical clip is its own occurrence and distinct clips never collide."""
    seen: Counter[str] = Counter()
    clips: list[_Clip] = []
    for i, msg in enumerate(api_messages):
        parts = _parts(msg)
        if not parts or not any(_is_audio(p) for p in parts):
            continue
        hinted = {m.group(1): _hint_seconds(m.group(2))
                  for p in parts if (t := _text(p)) for m in _MEDIA_HINT_RE.finditer(t)}
        paths = iter(audio_part_paths(parts))
        for j, part in enumerate(parts):
            if not _is_audio(part):
                continue
            path = next(paths)
            digest = audio_payload_digest(part)
            seen[digest] += 1
            seconds = known_audio_part_seconds(part)
            if seconds is None and path is not None:
                seconds = hinted.get(path)
            known = seconds is not None
            clips.append(_Clip(i, j, f"{digest}#{seen[digest]}", seconds if known else audio_part_seconds_estimate(part), known))
    return clips


def audio_part_seconds(part: Any) -> float:
    """One part's length: its probed duration when recorded, else a header-aware size estimate."""
    return audio_part_seconds_estimate(part)


def decoded_audio_bytes(seconds: float) -> int:
    return int(seconds * AUDIO_DECODED_BYTES_PER_SECOND)


def outbound_retired_audio_keys(agent: Any) -> set[str]:
    """The session's latched set of retired audio payload keys (reset on a new session id)."""
    session_id = getattr(agent, "session_id", None)
    held = getattr(agent, "_outbound_retired_audio_keys", None)
    if not isinstance(held, tuple) or held[0] != session_id:
        held = (session_id, set())
        agent._outbound_retired_audio_keys = held
    return held[1]


def outbound_audio_budget_seconds(agent: Any) -> float:
    budget = getattr(agent, "_outbound_audio_budget_seconds", None)
    return float(budget) if isinstance(budget, (int, float)) and budget > 0 else float(OUTBOUND_AUDIO_BUDGET_SECONDS)


def _rewrite(messages: list, decide) -> tuple[list, int]:
    """Apply ``decide(msg_index, part_index, part, path) -> replacement | None`` to every audio part."""
    out = list(messages)
    changed = 0
    for i, msg in enumerate(messages):
        parts = _parts(msg)
        if not parts or not any(_is_audio(p) for p in parts):
            continue
        paths = iter(audio_part_paths(parts))
        new_parts = []
        for j, part in enumerate(parts):
            repl = decide(i, j, part, next(paths)) if _is_audio(part) else None
            new_parts.append(part if repl is None else repl)
            changed += repl is not None
        if any(a is not b for a, b in zip(new_parts, parts)):
            out[i] = _with_parts(msg, new_parts)
    return out, changed


def retire_outbound_audio(
    api_messages: list, retired: Optional[set[str]] = None, *, budget_seconds: float = OUTBOUND_AUDIO_BUDGET_SECONDS,
) -> tuple[list, int]:
    """Messages with the oldest audio parts replaced by the retired marker so the request's audio
    stays within ``budget_seconds``; ``(messages, retired_count)``. Latched retires stay retired;
    a new retire takes the oldest clips until the rest fit ``AUDIO_RETIRE_LOW_WATERMARK`` of the
    budget, one batch instead of one clip per turn. The newest clip is retired only when its
    probed duration alone is over the budget (it cannot be sent at all), never on a size estimate."""
    retired = set() if retired is None else retired
    clips = _clips(api_messages)
    live = [c for c in clips if c.key not in retired]
    if sum(c.seconds for c in live) > budget_seconds:
        keep_budget = budget_seconds * AUDIO_RETIRE_LOW_WATERMARK
        kept = 0.0
        keep: set[str] = set()
        for n, clip in enumerate(reversed(live)):
            if kept + clip.seconds > keep_budget and (n or (clip.known and clip.seconds > budget_seconds)):
                break
            kept += clip.seconds
            keep.add(clip.key)
        retired.update(c.key for c in live if c.key not in keep)
    gone = {(c.msg, c.part) for c in clips if c.key in retired}
    if not gone:
        return api_messages, 0
    return _rewrite(api_messages, lambda i, j, _part, path: audio_marker(RETIRED, path) if (i, j) in gone else None)


def strip_audio_parts(api_messages: list, reason: str = UNSUPPORTED) -> tuple[list, int]:
    """Every audio part replaced by a text marker naming its file."""
    return _rewrite(api_messages, lambda _i, _j, _part, path: audio_marker(reason, path))


def collapse_video_groups(api_messages: list, reason: str, only: Optional[Iterable[int]] = None) -> tuple[list, int]:
    """Each video part group (label, frames, soundtrack) replaced by one marker naming the video,
    in every message or only the indices in ``only``."""
    allowed = None if only is None else set(only)
    out = list(api_messages)
    changed = 0
    for i, msg in enumerate(api_messages):
        parts = _parts(msg)
        if not parts or (allowed is not None and i not in allowed):
            continue
        new_parts: list = []
        group = False
        for part in parts:
            path = video_group_path(part)
            if path is not None:
                new_parts.append(video_marker(reason, path))
                group, changed = True, changed + 1
            elif _text(part) is not None:
                group = False
                new_parts.append(part)
            elif not (group and (_is_audio(part) or (isinstance(part, dict) and part.get("type") in _IMAGE_TYPES))):
                new_parts.append(part)
        if len(new_parts) != len(parts):
            out[i] = _with_parts(msg, new_parts)
    return out, changed


def has_audio_or_video(api_messages: Any) -> bool:
    return isinstance(api_messages, list) and any(
        _is_audio(p) or video_group_path(p) is not None for m in api_messages for p in (_parts(m) or ())
    )


def prepare_audio_for_route(agent: Any, api_messages: list) -> list:
    """The send seam: strip audio (and, for a route without vision, video groups) when the active
    route cannot take them, else retire the oldest audio past the request budget. Fail-open."""
    if not has_audio_or_video(api_messages):
        return api_messages
    try:
        return _prepare_audio_for_route(agent, api_messages)
    except Exception:
        logger.warning("audio route preparation failed; sending messages unchanged", exc_info=True)
        return api_messages


def _prepare_audio_for_route(agent: Any, api_messages: list) -> list:
    from agent.media_input import decide_media_input_mode
    from hermes_cli.config import load_config

    cfg = load_config()
    route = dict(provider=(getattr(agent, "provider", "") or "").strip(), model=(getattr(agent, "model", "") or "").strip())
    if decide_media_input_mode("video", route["provider"], route["model"], cfg,
                               requested_provider=getattr(agent, "requested_provider", "") or "") != "native":
        api_messages, _ = collapse_video_groups(api_messages, "this model does not take video input")
    takes_audio = decide_media_input_mode(
        "audio", route["provider"], route["model"], cfg,
        requested_provider=getattr(agent, "requested_provider", "") or "", api_mode=getattr(agent, "api_mode", "") or "",
    ) == "native"
    if not takes_audio:
        return strip_audio_parts(api_messages)[0]
    return retire_outbound_audio(
        api_messages, outbound_retired_audio_keys(agent), budget_seconds=outbound_audio_budget_seconds(agent)
    )[0]


def is_audio_too_large_error(error: Any) -> bool:
    body = getattr(error, "body", None)
    err = body.get("error") if isinstance(body, dict) else None
    code = (err or body or {}).get("code") if isinstance(err or body, dict) else None
    text = str(error).lower()
    # Codex words it "The combined audio input is too large." with the code only in the body.
    return code == "audio_too_large" or "audio_too_large" in text or "audio input is too large" in text


def recover_audio_too_large(agent: Any, api_error: Any, api_messages: Any, retry_state: Any = None) -> bool:
    """One-shot ``audio_too_large`` recovery: halve the session's audio budget (the duration
    estimate undercounted) and retire the oldest clips in the per-call copy, in place. Spent once
    per turn via ``retry_state.audio_too_large_retry_attempted``."""
    if getattr(retry_state, "audio_too_large_retry_attempted", False) or not is_audio_too_large_error(api_error):
        return False
    if retry_state is not None:
        retry_state.audio_too_large_retry_attempted = True
    if not isinstance(api_messages, list):
        return False
    clips = [c.seconds for c in _clips(api_messages)]
    if not clips:
        return False
    budget = min(outbound_audio_budget_seconds(agent), sum(clips)) * AUDIO_RETIRE_LOW_WATERMARK
    agent._outbound_audio_budget_seconds = max(budget, 1.0)
    new, count = retire_outbound_audio(api_messages, outbound_retired_audio_keys(agent), budget_seconds=budget)
    api_messages[:] = new
    return count > 0


def strip_stale_audio_and_video(messages: list, spared: range = range(0)) -> list:
    """Compaction: audio parts and video groups before the newest user turn that carries media are
    replaced by markers (one per clip / per video, never one per frame). Input never mutated."""
    def _has_media(msg: Any) -> bool:
        return any(_is_audio(p) or video_group_path(p) is not None
                   or (isinstance(p, dict) and p.get("type") in _IMAGE_TYPES) for p in (_parts(msg) or ()))

    anchor = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user" and _has_media(m)),
                 default=-1)
    stale = [i for i in range(max(anchor, 0)) if i not in spared]
    if not stale:
        return messages
    out, _ = collapse_video_groups(messages, COMPACTED, only=stale)
    stale_set = set(stale)
    out, _ = _rewrite(out, lambda i, _j, _part, path: audio_marker(COMPACTED, path) if i in stale_set else None)
    return out


__all__ = [
    "AUDIO_DECODED_BYTES_PER_SECOND", "OUTBOUND_AUDIO_BUDGET_SECONDS", "OUTBOUND_AUDIO_LIMIT_BYTES",
    "audio_marker", "audio_part_context_tokens", "audio_part_paths", "audio_part_seconds", "collapse_video_groups",
    "decoded_audio_bytes",
    "has_audio_or_video", "is_audio_too_large_error", "outbound_audio_budget_seconds", "outbound_retired_audio_keys",
    "prepare_audio_for_route", "recover_audio_too_large", "retire_outbound_audio", "strip_audio_parts",
    "strip_stale_audio_and_video",
]
