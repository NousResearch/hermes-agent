"""Native attachment sends for cron's live-adapter lane, routed by file type."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Audio routing is centralized in gateway.platforms.base.should_send_media_as_audio().
_VIDEO_EXTS = frozenset({'.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'})
_IMAGE_EXTS = frozenset({'.jpg', '.jpeg', '.png', '.webp', '.gif'})

logger = logging.getLogger(__name__)


@dataclass
class MediaBatch:
    """What one target's sends say about its topic, collected beside the per-file error strings."""
    skipped: list = field(default_factory=list)  # errors of files that never reached the adapter
    topic_gone: list = field(default_factory=list)  # files the platform refused: thread not found


def _says_topic_gone(error) -> bool:
    return "thread not found" in str(error or "").lower()


def _notify_skipped_media(adapter, chat_id: str, metadata: dict | None, loop, job_id: str) -> bool:
    """One chat notice for attachments that never reached the adapter, which reports only its own
    failures. Best effort: the run status already names each file. True when the topic is gone."""
    from agent.async_utils import safe_schedule_threadsafe
    from cron.scheduler_delivery import _LIVE_SEND_CONFIRM_TIMEOUT_SECS
    from gateway.platforms.base import _media_failure_text
    future = None
    try:
        future = safe_schedule_threadsafe(
            adapter.emit_warning(chat_id, _media_failure_text("file"), metadata=metadata), loop)
        notice = None if future is None else future.result(timeout=_LIVE_SEND_CONFIRM_TIMEOUT_SECS)
        if notice is None or notice.success:  # None: warnings are hidden, or the loop is gone
            return False
        logger.warning("Job '%s': the skipped-attachment notice was refused: %s", job_id, notice.error)
        return _says_topic_gone(notice.error)
    except Exception as e:  # an escape would fail the whole target and send its text again
        if future is not None:
            future.cancel()
        logger.warning("Job '%s': could not send the skipped-attachment notice", job_id, exc_info=True)
        return _says_topic_gone(e)


def send_media_batch(
    media_files: list, send: Callable[[list, MediaBatch], list], notify: Callable[[], bool],
    recreate_topic: Callable[[int], bool],
) -> list:
    """``send`` one target's files, then ``notify`` the chat once if any were skipped; returns the
    per-file errors. A named topic that vanished is recreated at most once: when every file that
    was sent failed on it (only those are sent again), or no file was sent and the notice failed on
    it. A skipped file says nothing about the topic. ``recreate_topic`` takes the number of files
    waiting for it."""
    batch = MediaBatch()
    errors = send(media_files, batch)
    waiting, skipped = list(batch.topic_gone), list(batch.skipped)
    if waiting and len(waiting) + len(skipped) == len(media_files) and recreate_topic(len(waiting)):
        errors = skipped + send(waiting, batch)
    if batch.skipped and notify() and len(skipped) == len(media_files) and recreate_topic(0):
        notify()
    return errors


def _send_media_via_adapter(
    adapter, chat_id: str, media_files: list, metadata: dict | None, loop, job: dict, platform=None,
    *, force_document: bool = False, batch: MediaBatch | None = None,
) -> list:
    """Send MEDIA files as native attachments (routed by extension, as in
    _process_message_background). ``force_document`` (``[[as_document]]``) sends images as
    documents, unrecompressed, as the gateway does. Returns per-file error strings so a dropped
    attachment surfaces in run status, not just the gateway log. ``batch`` collects what
    ``send_media_batch`` decides on."""
    from cron.scheduler_delivery import _note_target_error
    from cron import scheduler_script as _script
    from gateway.platforms.base import (
        BasePlatformAdapter, should_send_media_as_audio, validate_media_delivery_path)
    from agent.async_utils import safe_schedule_threadsafe
    from gateway.platforms.docker_media_paths import send_pinned_media
    job_ref = {"id": job.get("id", "?")}
    errors: list = []
    requested = [(str(p), v) for p, v in (media_files or [])]
    media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
    # Report paths the safety filter dropped (missing file, denied prefix, strict-mode miss).
    kept = {p for p, _ in media_files}
    for raw_path, _v in requested:
        try:
            dropped = validate_media_delivery_path(raw_path) not in kept
        except Exception:
            dropped = True
        if dropped:
            errors.append(f"attachment dropped by media path policy: {raw_path}")

    batch = MediaBatch() if batch is None else batch
    route_platform = platform if platform is not None else getattr(adapter, "platform", None)
    for media_path, _is_voice in media_files:
        try:
            ext = Path(media_path).suffix.lower()
            if should_send_media_as_audio(route_platform, ext, is_voice=_is_voice):
                method, path_kw = "send_voice", "audio_path"
            elif ext in _VIDEO_EXTS:
                method, path_kw = "send_video", "video_path"
            elif ext in _IMAGE_EXTS and not force_document:
                method, path_kw = "send_image_file", "image_path"
            else:
                method, path_kw = "send_document", "file_path"
            # The voice sender decides bubble vs music-file from ``is_voice`` (Telegram
            # transcodes non-Opus only when it is set), matching the gateway dispatch
            # in BasePlatformAdapter._send_one.
            extra = {"is_voice": _is_voice} if method == "send_voice" else {}
            coro = send_pinned_media(getattr(adapter, method), (media_path, _is_voice), path_kw,
                                     chat_id=chat_id, metadata=metadata, **extra)
            future = safe_schedule_threadsafe(coro, loop)
            if future is None:
                _note_target_error(
                    job_ref, f"cannot send media {media_path}: gateway loop unavailable", errors)
                return errors
            try:
                # Large attachments can exceed 30s: _get_media_send_timeout(), widened by file size.
                result = future.result(timeout=_script._media_send_timeout_for(media_path))
            except TimeoutError:
                future.cancel()
                raise
            raw = getattr(result, "raw_response", None)
            if result and getattr(result, "success", False) and isinstance(raw, dict) and raw.get("ambiguous"):
                # Sent but the ack was lost: possibly delivered, so never an error (a re-run
                # would duplicate it); _live_send_media records the target as unverified.
                job["_media_ack_lost"] = True
            elif result and not getattr(result, "success", True):
                error = getattr(result, "error", "unknown")
                _note_target_error(job_ref, f"media send failed for {media_path}: {error}", errors)
                if isinstance(raw, dict) and raw.get("not_staged") is True:
                    batch.skipped.append(errors[-1])
                elif _says_topic_gone(error):
                    batch.topic_gone.append((media_path, _is_voice))
        except Exception as e:
            # TimeoutError etc. have an empty str(); fall back to the class name.
            _note_target_error(
                job_ref, f"failed to send media {media_path}: {str(e) or type(e).__name__}", errors)
            if _says_topic_gone(e):
                batch.topic_gone.append((media_path, _is_voice))
    return errors
