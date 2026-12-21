"""Classify Buzz voice notes that arrive packaged as MP4 video.

Buzz uploads push-to-talk clips as ``video/mp4`` with a dummy 16x16 H.264
track plus AAC, because some relays reject ``audio/*``. ``cache_media_bytes``
then treats ``.mp4`` as video, the gateway skips STT, and the model burns
tokens trying to inspect a silent thumbnail. Real videos keep a picture
larger than that dummy frame.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from typing import Optional

from gateway.platforms.base import CachedMedia

_VOICE_NOTE_NAME_RE = re.compile(r"voice[-_ ]?note", re.IGNORECASE)
_VOICE_NOTE_CONTAINER_EXTS = frozenset({".mp4", ".mov", ".webm", ".m4v"})
_DUMMY_VIDEO_MAX_EDGE = 32


class BuzzCachedMedia(CachedMedia):
    """Cached Buzz attachment. ``voice_note`` marks clips that must enter STT as VOICE."""

    def __init__(
        self, path: str, media_type: str, kind: str, display_name: str, voice_note: bool = False,
    ) -> None:
        super().__init__(path, media_type, kind, display_name)
        self.voice_note = voice_note


def name_looks_like_buzz_voice_note(*parts: str) -> bool:
    """True when a filename, alt text, or caption uses Buzz's voice-note naming."""
    return any(_VOICE_NOTE_NAME_RE.search(part or "") for part in parts)


def probe_mp4_voice_note_layout(path: str) -> Optional[bool]:
    """Return True for audio with no real picture, False for a real video, None if unprobed."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path or not os.path.isfile(path):
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json", path],
            capture_output=True, timeout=5, check=False,
        )
        if proc.returncode != 0:
            return None
        payload = json.loads(proc.stdout.decode("utf-8", "replace") or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not isinstance(streams, list):
        return None
    has_audio = any(isinstance(stream, dict) and stream.get("codec_type") == "audio" for stream in streams)
    if not has_audio:
        return False
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        try:
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
        except (TypeError, ValueError):
            return False
        if width > _DUMMY_VIDEO_MAX_EDGE or height > _DUMMY_VIDEO_MAX_EDGE:
            return False
    return True


def is_buzz_voice_note_candidate(
    path: str, *, filename: str = "", message_text: str = "", media_type: str = "",
) -> bool:
    """Whether this cached object is worth a voice-note probe or name check."""
    ext = os.path.splitext(filename or path or "")[1].lower()
    mime = (media_type or "").lower()
    return bool(
        ext in _VOICE_NOTE_CONTAINER_EXTS
        or mime.startswith("video/")
        or mime in {"audio/mp4", "audio/m4a", "application/mp4"}
        or name_looks_like_buzz_voice_note(filename, message_text, os.path.basename(path or ""))
    )


def is_buzz_voice_note(cached: CachedMedia) -> bool:
    return isinstance(cached, BuzzCachedMedia) and cached.voice_note


def reclassify_buzz_voice_note(cached: CachedMedia, filename: str = "", message_text: str = "") -> CachedMedia:
    """Rewrite Buzz voice-note MP4s to audio so the gateway can run STT."""
    if cached.kind not in {"video", "audio", "document"}:
        return cached
    if not is_buzz_voice_note_candidate(
        cached.path, filename=filename or cached.display_name, message_text=message_text, media_type=cached.media_type,
    ):
        return cached
    probed = probe_mp4_voice_note_layout(cached.path)
    named = name_looks_like_buzz_voice_note(filename, cached.display_name, message_text)
    if probed is False or (probed is None and not named):
        return cached
    return BuzzCachedMedia(cached.path, "audio/mp4", "audio", cached.display_name, voice_note=True)


def attachments_are_voice_notes(attachments: list[CachedMedia]) -> bool:
    return bool(attachments) and all(is_buzz_voice_note(attachment) for attachment in attachments)
