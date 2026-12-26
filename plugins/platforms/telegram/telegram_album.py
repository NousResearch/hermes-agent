"""Telegram photo albums (``sendMediaGroup``, 10 per chunk) for the gateway adapter and the
standalone sender.

Telegram's own 5xx JSON answer (Bad Gateway) resends the SAME ``sendMediaGroup`` with the text
lane's budget, never photo by photo. A chunk that may already be in the chat (a timeout, a 504, a
reset after the write, an HTML 5xx page, or a 5xx JSON answer once that budget is spent:
``telegram_send_errors``) is reported ambiguous and never resent. Any other failure (a Bot API
refusal, a flood wait, a connect/pool failure whose request never left, a local error) falls back
photo by photo. A stale forum topic ("thread not found") retries once without the topic.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from typing import Any, Optional
from urllib.parse import unquote

from gateway.platforms.base import SendResult
from plugins.platforms.telegram.telegram_dm_topic_send import thread_fallback_raw

logger = logging.getLogger(__name__)

ALBUM_LIMIT = 10  # Telegram's media-group cap


def reply_lost(error: Exception) -> bool:
    """True when the chunk may already be in the chat (``telegram_send_errors.may_have_delivered``:
    a timeout, a 504, a reset after the write, a 5xx answer left after its same-request retries).
    Only a refusal, a flood wait, a connect/pool failure (nothing left) or a local error falls back
    photo by photo."""
    from plugins.platforms.telegram.telegram_send_errors import may_have_delivered
    return may_have_delivered(error)


def _stale_topic(adapter: Any, error: Exception, metadata: Optional[dict]) -> bool:
    """A forum topic Telegram no longer knows; Hermes DM-topic lanes keep their own anchor retry."""
    return (adapter._is_bad_request_error(error) and adapter._is_thread_not_found_error(error)
            and adapter._metadata_thread_id(metadata) is not None and not adapter._dm_topic_fallback(metadata))


def _without_thread(metadata: Optional[dict]) -> dict:
    """Metadata without the dead topic route: its thread id, native DM-topic id and the reply
    anchor pointing into it (``dead_topic_retry_kwargs`` drops the same keys from a retried send)."""
    dead = ("thread_id", "message_thread_id", "direct_messages_topic_id",
            "telegram_direct_messages_topic_id", "telegram_reply_to_message_id")
    return {k: v for k, v in (metadata or {}).items() if k not in dead}


def _without_anchor(metadata: Optional[dict]) -> dict:
    """Metadata without the deleted DM-topic reply anchor (the live topic route itself stays)."""
    return {k: v for k, v in (metadata or {}).items() if k != "telegram_reply_to_message_id"}


def _local_path(url: str) -> Optional[str]:
    return unquote(url[7:]) if url.startswith("file://") else None


async def _send_one(adapter: Any, chat_id: str, url: str, alt: Optional[str], metadata: Optional[dict]) -> SendResult:
    path = _local_path(url)
    try:
        if path is not None:
            return await adapter.send_image_file(chat_id=chat_id, image_path=path, caption=alt or None, metadata=metadata)
        return await adapter.send_image(chat_id=chat_id, image_url=url, caption=alt or None, metadata=metadata)
    except Exception as exc:  # a per-photo failure is reported, never fatal to the batch
        from plugins.platforms.telegram.adapter import _redact_telegram_error_text
        logger.warning("[%s] Photo send failed: %s", adapter.name, _redact_telegram_error_text(exc), exc_info=True)
        return SendResult(success=False, error=_redact_telegram_error_text(exc))


def _uncertain(result: SendResult) -> bool:
    """The send may be in the chat though unconfirmed (a lost upload receipt): never a failure."""
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    return bool(raw.get("delivery_uncertain") or raw.get("ambiguous"))


async def send_animations(adapter: Any, chat_id: str, animations: list[tuple], metadata: Optional[dict],
                          human_delay: float, thread_fallback: Optional[dict] = None) -> tuple[bool, bool, list]:
    """GIFs one by one (``send_animation``: they cannot join a media group) -> ``(delivered, ambiguous, linked)``,
    with the photos' verdict: a GIF that may be in the chat counts as both, never as a failure; ``linked``
    = URLs that went out as text instead.

    A dead-topic fallback a GIF send reports is recorded in ``thread_fallback`` (when given) and
    applied to the metadata of the following GIFs so they land at the chat root directly."""
    delivered, ambiguous, linked = False, False, []
    route_metadata = metadata
    for image_url, alt_text in animations:
        if human_delay > 0:
            await asyncio.sleep(human_delay)
        try:
            result = await adapter.send_animation(
                chat_id=chat_id, animation_url=image_url, caption=alt_text or None, metadata=route_metadata)
        except Exception as exc:  # a per-GIF failure is reported, never fatal to the batch
            from plugins.platforms.telegram.adapter import _redact_telegram_error_text
            logger.error("[%s] Error sending image: %s", adapter.name, _redact_telegram_error_text(exc), exc_info=True)
            continue
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        if raw.get("thread_fallback"):
            requested = raw.get("requested_thread_id")
            if thread_fallback is not None:
                thread_fallback["thread_fallback"] = True
                thread_fallback.setdefault("requested_thread_id", requested)
                requested = thread_fallback.get("requested_thread_id")
            route_metadata = {**_without_thread(route_metadata), "thread_fallback": True,
                              "requested_thread_id": requested}
        elif raw.get("anchor_dropped"):
            if thread_fallback is not None:
                thread_fallback["anchor_dropped"] = True
            route_metadata = _without_anchor(route_metadata)
        uncertain = _uncertain(result)
        if not result.success and not uncertain:
            logger.error("[%s] Failed to send image: %s", adapter.name, result.error)
        ambiguous = ambiguous or uncertain
        delivered = delivered or (result.success and not result.link_fallback) or uncertain
        linked += [image_url] if result.success and result.link_fallback else []
    return delivered, ambiguous, linked


async def _send_each(adapter: Any, chat_id: str, photos: list[tuple], metadata: Optional[dict], human_delay: float,
                     failed: list, deferred: list, linked: list,
                     state: Optional[dict] = None) -> tuple[bool, bool]:
    """One upload per photo (``send_image_file``'s photo -> document fallbacks); failures land in
    ``failed``, and those a flood window deferred to a later re-upload also in ``deferred``; a photo
    sent as its URL (and caption) in text lands in ``linked``, not delivered (#160210).
    Returns ``(delivered, ambiguous)``: a photo that may be in the chat counts as both.
    A photo that discovers a dead topic records the cleaned metadata in ``state`` (when given), and
    the following photos use it so they go straight to the chat root."""
    delivered = ambiguous = False
    route_metadata = metadata
    for photo_idx, (image_url, alt_text) in enumerate(photos):
        if human_delay > 0 and photo_idx > 0:
            await asyncio.sleep(human_delay)
        result = await _send_one(adapter, chat_id, image_url, alt_text, route_metadata)
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        if raw.get("thread_fallback"):
            requested = raw.get("requested_thread_id")
            if route_metadata and route_metadata.get("requested_thread_id") is not None:
                requested = route_metadata.get("requested_thread_id")
            route_metadata = {**_without_thread(route_metadata), "thread_fallback": True,
                              "requested_thread_id": requested}
            if state is not None:
                state["metadata"] = route_metadata
        elif raw.get("anchor_dropped"):
            route_metadata = _without_anchor(route_metadata)
            if state is not None:
                state["metadata"] = route_metadata
        uncertain = _uncertain(result)
        ambiguous = ambiguous or uncertain
        delivered = delivered or (result.success and not result.link_fallback) or uncertain
        if result.success and result.link_fallback:
            linked.append(image_url)
        if not result.success and not uncertain:
            failed.append((_local_path(image_url) or image_url, result.error or "send failed"))
            if isinstance(result.raw_response, dict) and result.raw_response.get("deferred_upload"):
                deferred.append(image_url)  # flood control: re-uploaded later with its caption
    return delivered, ambiguous


def _open_chunk(adapter: Any, stack: contextlib.ExitStack, chunk: list[tuple], input_media: Any, failed: list):
    """``(media, opened files, (url, alt) sent)`` for one album chunk; unreadable files land in ``failed``."""
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text as redact
    media: list[Any] = []
    opened: list[Any] = []
    sent: list[tuple] = []
    for image_url, alt_text in chunk:
        source: Any = image_url
        if (local_path := _local_path(image_url)) is not None:
            if not os.path.exists(local_path):
                logger.warning("[%s] Skipping missing image in media group: %s", adapter.name, local_path)
                failed.append((local_path, "file not found"))
                continue
            # Pre-compress large rasters so the upload stays under media_write_timeout.
            if compressed := adapter._compress_image_to_jpeg(local_path):
                stack.callback(lambda p=compressed: os.path.exists(p) and os.remove(p))
                local_path = compressed
            try:
                source = stack.enter_context(open(local_path, "rb"))  # streamed to the upload
            except OSError as exc:
                failed.append((_local_path(image_url), redact(exc)))
                continue
            opened.append(source)
        media.append(input_media(media=source, caption=adapter._caption_1024(alt_text)))
        sent.append((image_url, alt_text))
    return media, opened, sent


async def _send_chunk(adapter: Any, chat_id: str, media: list, opened: list, metadata: Optional[dict],
                      state: Optional[dict] = None) -> Optional[dict]:
    """``sendMediaGroup``, the same request again on Telegram's 5xx JSON answer (the text lane's
    budget), plus one retry without a stale forum topic. Returns the metadata the rest of the batch
    should use; raises the send's error. ``state`` receives ``metadata`` whenever the ladder dropped
    a dead anchor or topic route, even when a later failure raises, so the caller's per-photo
    fallback does not replay the dead route."""
    from plugins.platforms.telegram import telegram_send_errors as kinds
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text as redact

    def reset() -> None:
        for fh in opened:
            with contextlib.suppress(Exception):
                fh.seek(0)

    route: dict = {}

    def record(meta: Optional[dict]) -> Optional[dict]:
        """Metadata with the dropped route cleaned, and a dead-topic marker when the topic fell back."""
        if route.get("thread_fallback") or route.get("requested_thread_id") is not None:
            meta = {**_without_thread(meta), "thread_fallback": True,
                    "requested_thread_id": route.get("requested_thread_id")}
        elif route.get("anchor_dropped"):
            meta = _without_anchor(meta)
        if state is not None and route:
            state["metadata"] = meta
        return meta

    async def send(meta: Optional[dict]) -> None:
        from plugins.platforms.telegram.adapter import _MEDIA_SEND_DEADLINE
        from plugins.platforms.telegram.telegram_media_budget import scaled_budgets
        _, kwargs = adapter._media_send_kwargs(chat_id, None, meta)
        budget, deadline = scaled_budgets(opened, _MEDIA_SEND_DEADLINE, kwargs["read_timeout"])  # the chunk's on-disk bytes
        for attempt in range(kinds.SAME_REQUEST_ATTEMPTS):
            try:
                await adapter._send_with_dm_topic_reply_anchor_retry(
                    adapter._bot.send_media_group, {**kwargs, **budget, "media": media}, meta, "media group",
                    reset_media=reset, deadline=deadline, thread_fallback=route)
                return
            except Exception as err:
                if (kinds.send_error_kind(err) != kinds.SERVER_ERROR
                        or attempt >= kinds.SAME_REQUEST_ATTEMPTS - 1):
                    raise
                delay = kinds.same_request_backoff(attempt)
                logger.warning("[%s] Telegram 5xx on media group (attempt %d/%d), resending it in %.1fs: %s",
                               adapter.name, attempt + 1, kinds.SAME_REQUEST_ATTEMPTS, delay, redact(err))
                await asyncio.sleep(delay)
                reset()

    try:
        await send(metadata)
    except Exception as err:
        metadata = record(metadata)
        if not _stale_topic(adapter, err, metadata):
            raise
        stale = adapter._metadata_thread_id(metadata)
        logger.warning("[%s] Thread %s not found for media group, retrying without message_thread_id", adapter.name, stale)
        route["thread_fallback"] = True
        route.setdefault("requested_thread_id", stale)
        adapter._prune_stale_dm_topic_binding(chat_id, stale, metadata=metadata)
        metadata = _without_thread(metadata)
        record(metadata)
        reset()
        try:
            await send(metadata)
        except Exception:
            record(metadata)
            raise
    return record(metadata)


async def send_photo_album(
    adapter: Any, chat_id: str, photos: list[tuple], metadata: Optional[dict] = None, human_delay: float = 0.0,
    *, delivered: bool = False, ambiguous: bool = False, per_photo_fallback: bool = True, linked: Optional[list] = None,
) -> SendResult:
    """Send ``(url, alt)`` photos as albums. ``success`` = at least one photo delivered or possibly
    delivered; ``raw_response`` carries ``failed`` (``[(photo, error)]``), ``deferred`` (the photo
    URLs among them a flood window queued for a later re-upload, caption included), ``linked`` (photo
    URLs sent as text with their caption in place of a refused upload), ``refused`` (when
    ``per_photo_fallback`` is off: the first refused chunk's photos and every later one, in order,
    for the caller to send its own way) and
    ``ambiguous`` (a chunk was sent but never confirmed) whenever any applies."""
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text as redact
    failed: list[tuple[str, str]] = []
    deferred: list[str] = []
    linked = list(linked or [])  # incl. GIF links sent before the album
    refused: list[tuple] = []
    try:
        from telegram import InputMediaPhoto
    except ImportError:  # SDK without media groups: every photo goes on its own
        logger.warning("[%s] InputMediaPhoto unavailable, sending photos one by one", adapter.name)
        InputMediaPhoto = None
    chunks = [photos[i:i + ALBUM_LIMIT] for i in range(0, len(photos), ALBUM_LIMIT)] if InputMediaPhoto else []
    for chunk_idx, chunk in enumerate(chunks):
        if human_delay > 0 and chunk_idx > 0:
            await asyncio.sleep(human_delay)
        with contextlib.ExitStack() as stack:
            media, opened, sent = _open_chunk(adapter, stack, chunk, InputMediaPhoto, failed)
            if not media:
                continue
            logger.info("[%s] Sending media group of %d photo(s) (chunk %d/%d)",
                        adapter.name, len(media), chunk_idx + 1, len(chunks))
            try:
                chunk_state: dict = {}
                metadata = await _send_chunk(adapter, chat_id, media, opened, metadata, state=chunk_state)
                delivered = True
                continue
            except Exception as err:
                metadata = chunk_state.get("metadata", metadata)
                if reply_lost(err):
                    logger.warning(
                        "[%s] send_media_group reply lost (chunk %d/%d); not resending, it may have been posted: %s",
                        adapter.name, chunk_idx + 1, len(chunks), redact(err), exc_info=True)
                    ambiguous = delivered = True
                    continue
                logger.warning("[%s] send_media_group refused (chunk %d/%d), falling back to per-image: %s",
                               adapter.name, chunk_idx + 1, len(chunks), redact(err), exc_info=True)
        if per_photo_fallback:
            each_state: dict = {}
            each_delivered, each_ambiguous = await _send_each(
                adapter, chat_id, sent, metadata, human_delay, failed, deferred, linked, state=each_state)
            metadata = each_state.get("metadata", metadata)
            delivered, ambiguous = delivered or each_delivered, ambiguous or each_ambiguous
        else:
            # The caller's per-file fallback runs after we return, so later albums would land
            # ahead of this chunk: hand back the rest of the batch too and keep the user's order.
            refused += sent + [photo for later in chunks[chunk_idx + 1:] for photo in later]
            break
    if not chunks:  # no media-group support
        if per_photo_fallback:
            each_state = {}
            each_delivered, each_ambiguous = await _send_each(
                adapter, chat_id, photos, metadata, human_delay, failed, deferred, linked, state=each_state)
            metadata = each_state.get("metadata", metadata)
            delivered, ambiguous = delivered or each_delivered, ambiguous or each_ambiguous
        else:
            refused = list(photos)
    detail = {"failed": failed, "deferred": deferred, "linked": linked, "refused": refused, "ambiguous": ambiguous}
    if metadata and metadata.get("thread_fallback"):
        detail.update(thread_fallback=True, requested_thread_id=metadata.get("requested_thread_id"))
    detail = detail if (failed or linked or refused or ambiguous or detail.get("thread_fallback")) else None
    error = None if delivered or refused else "all images failed to send" + (f": {failed[0][1]}" if failed else "")
    return SendResult(success=delivered, error=error, raw_response=detail)
