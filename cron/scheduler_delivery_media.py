"""Native attachment sends for cron's live-adapter lane: MEDIA files routed by type, and markdown
image URLs as photos."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cron.scheduler_delivery import _TargetDelivery

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")

# Audio routing is centralized in gateway.platforms.base.should_send_media_as_audio().
_VIDEO_EXTS = frozenset({'.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'})
_IMAGE_EXTS = frozenset({'.jpg', '.jpeg', '.png', '.webp', '.gif'})


def _send_media_via_adapter(
    adapter, chat_id: str, media_files: list, metadata: dict | None, loop, job: dict, platform=None,
    *, force_document: bool = False,
) -> list:
    """Send MEDIA files as native attachments (routed by extension, as in
    _process_message_background). ``force_document`` (``[[as_document]]``) sends images as
    documents, unrecompressed, as the gateway does. Returns per-file error strings so a dropped
    attachment surfaces in run status, not just the gateway log."""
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
                _note_target_error(
                    job_ref,
                    f"media send failed for {media_path}: {getattr(result, 'error', 'unknown')}",
                    errors,
                )
        except Exception as e:
            # TimeoutError etc. have an empty str(); fall back to the class name.
            _note_target_error(
                job_ref, f"failed to send media {media_path}: {str(e) or type(e).__name__}", errors)
    return errors


def _resolve_named_dm_topic(t: _TargetDelivery, topic_name: str, metadata: dict, delivery_errors: list,
                            n_media: int, *, refresh: bool) -> bool:
    """Resolve a named DM topic to its thread id through the router's resolver (cached by the
    adapter, so after a text send this is the id that send used), writing it to ``t.thread_id``
    (mirroring/seeding key on the numeric id) and ``metadata``. False = media dropped, never General."""
    from agent.async_utils import safe_schedule_threadsafe
    from gateway.delivery import _ensure_named_dm_topic
    future = safe_schedule_threadsafe(
        _ensure_named_dm_topic(t.runtime_adapter, str(t.chat_id), topic_name, refresh=refresh), t.loop)
    try:
        if future is None:
            raise RuntimeError("gateway loop unavailable")
        t.thread_id = future.result(timeout=30)
    except Exception as e:  # any resolver/adapter failure drops the media for this target
        logger.warning("Job '%s': named DM topic %r unresolved", t.job["id"], topic_name, exc_info=True)
        if n_media:
            delivery_errors.append(f"{n_media} media attachment(s) not delivered to {t.where}: {e}")
        return False
    metadata.update(thread_id=t.thread_id, telegram_dm_topic_created_for_send=True)
    return True


def _attachment_metadata(t: _TargetDelivery, media_metadata: dict) -> dict:
    """Routing metadata for every attachment kind: ``media_metadata`` plus, on relay, the logical
    platform and the home channel's owner."""
    routed = dict(media_metadata or {})
    if t.is_relay:
        routed["_relay_logical_platform"] = t.platform.value
        logical_home = t.config.get_home_channel(t.platform)
        if logical_home is not None and logical_home.chat_id == t.chat_id:
            if logical_home.user_id:
                routed["user_id"] = logical_home.user_id
            if logical_home.scope_id:
                routed["scope_id"] = logical_home.scope_id
    return routed


def _await_adapter_send(t: _TargetDelivery, coro):
    """Run an adapter coroutine on the gateway loop; ``TimeoutError`` = still in flight."""
    from agent.async_utils import safe_schedule_threadsafe
    future = safe_schedule_threadsafe(coro, t.loop)
    if future is None:
        raise RuntimeError("gateway loop unavailable")
    return future.result(timeout=60)


def _images_unverified(
    t: _TargetDelivery, n_images: int, why: str, delivery_errors: list, unverified_targets: list,
) -> bool:
    """Record a send that may still have landed. Always True: resending could duplicate it."""
    if t.where not in unverified_targets:
        unverified_targets.append(t.where)
    delivery_errors.append(f"{n_images} image(s) unverified on {t.where} ({why})")
    logger.warning("Job '%s': images to %s unverified (%s); not resent", t.job["id"], t.where, why)
    return True


def _deliver_image_urls(
    t: _TargetDelivery, media_metadata: dict, image_urls: Sequence[tuple[str, str]], delivery_errors: list,
    unverified_targets: list, *, skip_reason: str | None = None,
) -> bool:
    """Send ``(url, alt)`` images as native photos, or their URLs as one plain link when none landed.
    False = nothing reached the chat. The URLs were stripped from the text, so every definite loss
    names them in ``delivery_errors``. ``skip_reason`` records the loss without sending."""
    urls = [url for url, _alt in image_urls]
    lost = f"{len(urls)} image(s) not delivered to {t.where}"
    if skip_reason:
        delivery_errors.append(f"{lost} ({skip_reason}): {', '.join(urls)}")
        return False
    routed = _attachment_metadata(t, media_metadata) or None
    try:
        result = _await_adapter_send(
            t, t.runtime_adapter.send_multiple_images(str(t.chat_id), list(image_urls), metadata=routed))
    except TimeoutError:
        return _images_unverified(
            t, len(urls), "send confirmation timed out", delivery_errors, unverified_targets)
    except Exception as e:  # any adapter failure falls back to the link
        logger.exception("Job '%s': image send to %s failed", t.job["id"], t.where)
        reason = str(e)
    else:
        raw = getattr(result, "raw_response", None)
        if isinstance(raw, dict) and raw.get("ambiguous"):
            return _images_unverified(
                t, len(urls), "ambiguous delivery result", delivery_errors, unverified_targets)
        if getattr(result, "success", False):
            return True
        reason = getattr(result, "error", None) or "native image send failed"
        logger.error("Job '%s': images not delivered natively to %s: %s", t.job["id"], t.where, reason)
        if getattr(result, "link_fallback", False):
            delivery_errors.append(
                f"{len(urls)} image(s) not delivered natively to {t.where} ({reason}); "
                "the adapter's plain-link fallback reached the chat")
            return True
    return _send_image_links(t, routed, urls, f"{lost} ({reason})", delivery_errors, unverified_targets)


def _send_image_links(
    t: _TargetDelivery, routed: dict | None, urls: list, lost: str, delivery_errors: list,
    unverified_targets: list,
) -> bool:
    """Last resort when no photo landed and the adapter posted no link itself."""
    try:
        result = _await_adapter_send(t, t.runtime_adapter.send(
            chat_id=str(t.chat_id), content="\n".join(f"Image: {url}" for url in urls), metadata=routed))
    except TimeoutError:
        return _images_unverified(
            t, len(urls), "plain-link fallback unverified: confirmation timed out",
            delivery_errors, unverified_targets)
    except Exception as e:  # any adapter failure is a recorded loss
        logger.exception("Job '%s': image link fallback to %s failed", t.job["id"], t.where)
        delivery_errors.append(f"{lost}; plain-link fallback failed ({e}): {', '.join(urls)}")
        return False
    if not getattr(result, "success", False):
        delivery_errors.append(f"{lost}; plain-link fallback failed: {', '.join(urls)}")
        return False
    delivery_errors.append(f"{lost}; a plain link was sent instead")
    return True
