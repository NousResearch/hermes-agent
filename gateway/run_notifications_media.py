"""Post-stream media delivery and failure notices for GatewayRunner.

Split out of ``gateway/run_notifications.py``; ``GatewayNotificationsMixin`` inherits
``GatewayPostStreamMediaMixin``, so ``_deliver_media_from_response`` stays bound onto
``GatewayRunner`` through the MRO.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, cast
from urllib.parse import quote as _quote, unquote as _unquote

from gateway.platforms.base import BasePlatformAdapter, SendResult, should_send_media_as_audio
from gateway.platforms.event import MessageEvent
from gateway.run_shutdown import _log_suppressed
from gateway.runtime_footer import caption_landed, caption_with_footer

# Log-record parity with gateway/run.py and gateway/run_notifications.py.
logger = logging.getLogger("gateway.run")

_VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'}
_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}


def _url_filename(url: str) -> str:
    """Best-effort basename from an image URL without ``urlsplit`` (which raises on bad hosts)."""
    return url.split("#", 1)[0].split("?", 1)[0].rsplit("/", 1)[-1]


def _covered_batch_urls(raw: dict[str, Any]) -> set[str]:
    """URLs/local paths in *raw* already covered by flood deferral or a text-link fallback."""
    covered: set[str] = set()
    for url in (*(raw.get("deferred") or ()), *(raw.get("linked") or ())):
        text = str(url)
        covered.add(text)
        if text.startswith("file://"):
            covered.add(_unquote(text[7:]))
    return covered


def _is_url_covered(url: str, covered: set[str]) -> bool:
    return url in covered or (url.startswith("file://") and _unquote(url[7:]) in covered)


def _upload_failure_already_handled(
    result: Any, *, batch_images: Optional[list[tuple[str, str]]] = None,
) -> bool:
    """True when a failed upload already sent a user notice/link, queued a deferred re-upload,
    or may already have landed (so posting another notice would duplicate or contradict it)."""
    if getattr(result, "success", True) or getattr(result, "link_fallback", False):
        return True
    raw = getattr(result, "raw_response", None)
    if not isinstance(raw, dict):
        return False
    if raw.get("failure_notice_sent") or raw.get("delivery_uncertain") or raw.get("ambiguous"):
        return True
    if batch_images:
        covered = _covered_batch_urls(raw)
        if covered and all(_is_url_covered(url, covered) for url, _label in batch_images):
            return True
    return False


def _first_uncovered_batch_path(
    batch_items: list[tuple[str, str]], result: Any,
) -> str:
    """Pick the first image in *batch_items* not covered by ``deferred``/``linked``."""
    raw = getattr(result, "raw_response", None)
    covered = _covered_batch_urls(raw) if isinstance(raw, dict) else set()
    if covered:
        for url, display in batch_items:
            if not _is_url_covered(url, covered):
                return display
    return batch_items[0][1]


async def _notify_post_stream_upload_failure(
    adapter, chat_id: str, media_path: str, metadata: Optional[dict[str, Any]], result, *,
    is_voice: bool = False, batch_images: Optional[list[tuple[str, str]]] = None,
) -> None:
    """Tell the user when a post-stream ``MEDIA:`` upload did not land (#141585).

    ``_deliver_media_from_response`` uploads after streaming already delivered the text that
    announced the file, so a failed upload (``SendResult(success=False)``) or an exception is an
    otherwise silent drop — the adapter's own log line is the only trace. Mirrors the
    non-streaming ``BasePlatformAdapter._deliver_media_attachments`` contract (#66797), while
    respecting adapter-handled outcomes (``failure_notice_sent``, ``delivery_uncertain``,
    flood-``deferred`` re-uploads, and ``link_fallback`` / ``linked`` batches).
    """
    if _upload_failure_already_handled(result, batch_images=batch_images):
        return
    logger.warning(
        "[%s] Post-stream media delivery failed (%s): %s",
        getattr(adapter, "name", "?"), Path(media_path).name, getattr(result, "error", ""))
    notify = cast(Any, getattr(adapter, "_notify_media_delivery_failure", None))
    if callable(notify):
        await notify(chat_id, media_path, is_voice=is_voice, metadata=metadata)


class GatewayPostStreamMediaMixin:
    """Post-stream attachment delivery bound onto ``GatewayRunner`` via ``GatewayNotificationsMixin``."""

    async def _deliver_media_from_response(
        self, response: str, event: MessageEvent, adapter, thread_metadata: Optional[dict[str, Any]] = None,
        footer_line: str = "",
    ) -> bool:
        """Deliver explicit attachments from an already-streamed response (text already delivered).
        Returns True when ``footer_line`` rode the last photo's caption (``runtime_footer``, #74547).
        EXPLICIT-ONLY, unlike the non-streaming path in ``gateway/platforms/base.py``: a bare local
        path in a streamed reply is shown text or stale inspected content, and promoting it sent
        files the model never asked for. MEDIA tags are NOT deduped against prior turns (a final-reply
        directive is a deliberate attach); stale auto-appended tags are deduped upstream.

        Explicit means ``MEDIA:`` directives and markdown/HTML image tags — the two contracts the
        non-streaming chain turns into attachments. See #20834 and #141806.
        """
        captioned = False
        with _log_suppressed(logging.WARNING, "Post-stream media extraction failed: %s"):
            # Capture [[as_document]] before extract_media strips it: images then go via send_document.
            force_document_attachments = "[[as_document]]" in response
            media_files, cleaned = adapter.extract_media(response)
            media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
            from gateway.platforms.docker_media_paths import hand_back_unreadable_media
            await hand_back_unreadable_media([p for p, _ in media_files])
            # Strip image URLs (parity with the non-streaming chain); no extract_local_files here.
            # Do NOT deduplicate explicit MEDIA tags against prior turns here (#73771). This rescan is
            # already EXPLICIT-ONLY (see docstring): a MEDIA: directive in the final streamed reply is the
            # model deliberately attaching a file — including a user-requested resend. Stale auto-appended
            # tags are deduped upstream in _collect_auto_append_media_tags with history_media_paths. Mirrors
            # the same filter removal on the non-streaming path in gateway/platforms/base.py. Bare local
            # paths in an already-streamed reply are text the user has seen (or stale inspected content),
            # not an attachment request.
            # A markdown/HTML image tag IS an attachment request, though — the non-streaming chain turns it
            # into a native attachment, so post-stream it has to be delivered here too. Discarding the
            # extraction left a streamed reply that showed the tag as text and never sent the image
            # (#141806).
            url_images, _ = adapter.extract_images(cleaned)
            _thread_meta = (
                dict(thread_metadata)
                if thread_metadata is not None
                else self._thread_metadata_for_source(event.source, self._reply_anchor_for_event(event))
            )
            chat_id = event.source.chat_id
            # Images go out as one batch (e.g. Signal's multi-attachment RPC) unless [[as_document]].
            def _is_photo(media_path: str, is_voice: bool) -> bool:
                ext = Path(media_path).suffix.lower()
                return ext in _IMAGE_EXTS and not is_voice and not force_document_attachments

            image_paths = [p for p, v in media_files if _is_photo(p, v)]
            non_image_media = [(p, v) for p, v in media_files if not _is_photo(p, v)]
            # Local images and URL images go out in one batch so a platform that bundles native
            # multi-attachment sends (Signal) still gets a single call. ``[[as_document]]`` only
            # applies to local files: a URL has no file to hand to send_document.
            if image_paths or url_images:
                batch_items = (
                    [(f"file://{_quote(p)}", p) for p in image_paths]
                    + [(url, _url_filename(url)) for url, _alt in url_images]
                )
                try:
                    images = [(f"file://{_quote(p)}", "") for p in image_paths]
                    images, _ = caption_with_footer(adapter, [*images, *url_images], footer_line)
                    batch = await adapter.send_multiple_images(chat_id=chat_id, images=images, metadata=_thread_meta)
                    captioned = caption_landed(batch, images)  # only once the send confirmed it
                except Exception as e:
                    logger.warning("[%s] Post-stream image batch delivery failed: %s", adapter.name, e, exc_info=True)
                    batch = SendResult(success=False, error=str(e))
                batch_path = _first_uncovered_batch_path(batch_items, batch)
                await _notify_post_stream_upload_failure(
                    adapter, chat_id, batch_path, _thread_meta, batch, batch_images=batch_items)
            for media_path, is_voice in non_image_media:
                try:
                    ext = Path(media_path).suffix.lower()
                    if should_send_media_as_audio(event.source.platform, ext, is_voice=is_voice):
                        sent = await adapter.send_voice(
                            chat_id=chat_id, audio_path=media_path, metadata=_thread_meta, is_voice=is_voice,
                        )
                    elif ext in _VIDEO_EXTS:
                        sent = await adapter.send_video(chat_id=chat_id, video_path=media_path, metadata=_thread_meta)
                    else:
                        sent = await adapter.send_document(chat_id=chat_id, file_path=media_path, metadata=_thread_meta)
                except Exception as e:
                    logger.warning("[%s] Post-stream media delivery failed: %s", adapter.name, e, exc_info=True)
                    sent = SendResult(success=False, error=str(e))
                await _notify_post_stream_upload_failure(
                    adapter, chat_id, media_path, _thread_meta, sent, is_voice=is_voice)
        return captioned
