"""The delivery-ledger bracket around a final reply (``BasePlatformAdapter.send_final_ledgered`` and
``ledger_attempted_final``): record the obligation before the send, settle it from the result, so a
refused or unconfirmed final leaves a row the boot sweep / timed redelivery can act on.

Calls go through the adapter's ``_record_delivery_obligation`` / ``_finalize_delivery_obligation``
methods so a subclass (the local session adapter) can opt out of ledgering.
"""
import asyncio
import contextlib
import logging
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("gateway.platforms.base")


async def ledger_bracket(adapter: Any, event: Any, session_key: str, text_content: str,
                         send: Callable[[Any, Optional[str]], Awaitable[Any]], *,
                         is_ephemeral_response: bool = False, obligation_id: Optional[str] = None,
                         metadata: Optional[dict] = None, reply_to: Optional[str] = None) -> "tuple[Any, Any]":
    """Resolve the CURRENT delivery adapter, record, ``send(delivery_adapter, obligation_id)``, finalize.
    Returns the send result with the adapter that owns it."""
    delivery_adapter = adapter._final_delivery_adapter(event.source)
    if obligation_id is None:
        recorded = await adapter._record_delivery_obligation(
            event, session_key, text_content, delivery_adapter, is_ephemeral_response,
            metadata=metadata, reply_to=reply_to)
        if isinstance(recorded, tuple):
            obligation_id, already_owned = recorded
        else:
            obligation_id, already_owned = recorded, False
        if already_owned:
            from gateway.platforms.base import SendResult
            return SendResult(success=True), delivery_adapter
    result = await send(delivery_adapter, obligation_id)
    if obligation_id is not None:
        await adapter._finalize_delivery_obligation(obligation_id, result, event, delivery_adapter)
    return result, delivery_adapter


async def ledger_attempted(adapter: Any, event: Any, session_key: str, text: str, error: str) -> bool:
    """``BasePlatformAdapter.ledger_attempted_final``: ledger ``text`` on the CURRENT transport as a failed
    row instead of sending it again, so the timed redelivery sends it once more with the duplicate marker
    and a lost send is not silence. False when nothing was saved (ledger off, a refused reply)."""
    saved: list[str] = []

    async def _attempted(_delivery_adapter: Any, obligation_id: Optional[str]) -> Any:
        from gateway.platforms.base import SendResult
        if obligation_id:
            saved.append(obligation_id)
            logger.warning("Final for session %s may not have landed; the delivery ledger "
                           "redelivers it with the duplicate marker", session_key)
        return SendResult(success=False, error=error)
    await ledger_bracket(adapter, event, session_key, text, _attempted)
    return bool(saved)


def reply_is_private(adapter: Any, event: Any) -> bool:
    """True when *adapter* says *event*'s replies reach only its sender through a lane this process
    holds (Slack's native slash response_url, ``SlackAdapter.reply_is_private``). The delivery ledger
    and restart auto-resume deliver through the public lane, so both skip such a turn. An adapter
    without the hook answers False; a hook that raises answers True for that event (no recovery, the
    live send and the shutdown loop go on). ``event._reply_private`` (the runner's verdict on the turn
    a synthetic or chain-opening event stands for) wins over the hook."""
    override = getattr(event, "_reply_private", None)
    if isinstance(override, bool):
        return override
    try:
        check = getattr(adapter, "reply_is_private", None)
        return bool(check is not None and check(event))
    except Exception:
        logger.warning("%s.reply_is_private failed; this turn gets no restart recovery",
                       type(adapter).__name__, exc_info=True)
        return True


async def record_final_obligation(
    adapter: Any, event: Any, session_key: str, text_content: str,
    delivery_adapter: Any, is_ephemeral_response: bool, *,
    attachments: Optional[list] = None, metadata: Optional[dict] = None,
    reply_to: Optional[str] = None,
) -> tuple[Optional[str], bool]:
    """Ledger the final response BEFORE the send so a crash before platform ACK redelivers on
    next boot; best-effort, skips slash-command, private-reply, and ephemeral replies. Returns the
    obligation id and whether an existing outbound owner already transferred a durable inbound turn.
    A durable inbound identity takes precedence over regenerated response text."""
    event = getattr(event, "terminal_event", None) or event
    if is_ephemeral_response or reply_is_private(adapter, event) or str(event.text or "").lstrip().startswith(
        ("/", adapter.typed_command_prefix or "!")):
        return None, False
    try:
        from gateway.delivery_ledger import (
            compute_obligation_id, ledger_enabled, mark_attempting, record_obligation)
        from gateway.shutdown_flush import (
            acknowledge_durable_inbound_event, durable_inbound_obligation_id)
        if not await asyncio.to_thread(ledger_enabled):
            return None, False
        source = event.source
        inbound_id = durable_inbound_obligation_id(event)
        inbound_ids = [m["inbound_id"] for m in event.original_inputs() if m["inbound_id"]]
        # ``ledger_message_id`` wins when set: a queued chain's final answers the last message
        # of the chain, not the event that opened it (see ``MessageEvent.ledger_message_id``).
        _ledger_id = getattr(event, "ledger_message_id", None)
        if _ledger_id is None:
            _ledger_id = getattr(event, "message_id", "")
        obligation_id = compute_obligation_id(
            session_key, str(_ledger_id or ""), text_content,
            stable_inbound_id=inbound_id or None)
        created = await asyncio.to_thread(
            record_obligation, obligation_id=obligation_id, session_key=session_key,
            platform=str(getattr(source.platform, "value", source.platform)),
            chat_id=source.chat_id, thread_id=getattr(source, "thread_id", None),
            content=text_content,
            adapter_profile=getattr(delivery_adapter, "_owner_profile", None),
            preserve_existing=bool(inbound_id), inbound_ids=inbound_ids,
            output_payload={"version": 1, "attachments": attachments or [],
                            "text_complete": not bool(text_content),
                            "metadata": metadata or {}, "reply_to": reply_to,
                            "session_key": session_key})
        if inbound_id:
            if not created:
                return obligation_id, True
            acknowledge_durable_inbound_event(event)
        if created:
            await asyncio.to_thread(mark_attempting, obligation_id)
        return obligation_id, False
    except Exception:
        logger.debug("delivery ledger record failed", exc_info=True)
        if isinstance(getattr(event, "metadata", None), dict) and event.metadata.get("_hermes_durable_inbound_id"):
            # Never send an unowned response after a failed durable transfer.
            raise
        return None, False


def delivery_receipt_ids(result: Any) -> list[str]:
    """Extract every real platform message id from one send result."""
    raw = getattr(result, "raw_response", None)
    raw = raw if isinstance(raw, dict) else {}
    candidates = [getattr(result, "message_id", None), raw.get("last_message_id")]
    for values in (
        getattr(result, "continuation_message_ids", None),
        getattr(result, "delivered_message_ids", None),
        raw.get("message_ids"),
        raw.get("continuation_message_ids"),
        raw.get("delivered_message_ids"),
    ):
        if isinstance(values, (list, tuple)):
            candidates.extend(values)
    return list(dict.fromkeys(
        message_id for candidate in candidates
        if isinstance(candidate, (str, int))
        for message_id in (str(candidate),)
        if message_id and message_id != "__no_edit__"
    ))


def build_delivery_manifest(
    media_files: list, local_files: list, images: list, force_document: bool, image_exts: frozenset[str],
) -> list:
    """Persist dispatch units, not copies of the response. Missing files stay owed."""
    photos = [(p, v) for p, v in media_files
              if not v and not force_document and Path(p).suffix.lower() in image_exts]
    local_photos = [p for p in local_files
                    if not force_document and Path(p).suffix.lower() in image_exts]
    manifest = []
    if images or photos or local_photos:
        manifest.append({"images": images, "media_files": photos, "local_files": local_photos,
                         "force_document": force_document, "complete": False})
    for path, voice in media_files:
        if (path, voice) not in photos:
            manifest.append({"media_files": [[path, voice]], "local_files": [],
                             "force_document": force_document, "complete": False})
    for path in local_files:
        if path not in local_photos:
            manifest.append({"media_files": [], "local_files": [path],
                             "force_document": force_document, "complete": False})
    return manifest


def _validated_manifest_paths(
    item: dict, session_key: str, validate_path: Callable[..., Optional[str]],
) -> tuple[list, list, bool]:
    media = [
        (safe, voice) for path, voice in (item.get("media_files") or [])
        if (safe := validate_path(path, session_key, "MEDIA directive path"))
    ]
    local = [
        safe for path in (item.get("local_files") or [])
        if (safe := validate_path(path, session_key, "local attachment"))
    ]
    requested = len(item.get("media_files") or []) + len(item.get("local_files") or [])
    return media, local, len(media) + len(local) == requested


async def deliver_ledger_attachments(
    adapter: Any, obligation_id: str, event: Any, *,
    validate_path: Callable[..., Optional[str]], image_exts: frozenset[str],
    record_delivery: Optional[Callable] = None, delivery_state: Optional[dict] = None,
) -> bool:
    """Normal attachment dispatch, with durable per-component confirmation.

    Revalidate on recovery: retaining a path is not permission to bypass the
    media policy or upload a replaced symlink. A rejected path stays failed.
    """
    from urllib.parse import quote as _quote
    from gateway.delivery_ledger import mark_failed, output_payload, record_component_receipt
    from gateway.platforms.base import SendResult

    payload = await asyncio.to_thread(output_payload, obligation_id)
    if payload is None:
        return True
    for index, item in enumerate(payload["attachments"]):
        if item.get("complete"):
            continue
        results: list[Any] = []
        metadata = payload["metadata"]
        runtime_footer = str(item.get("runtime_footer") or "")
        footer_delivered = False
        media, local, all_valid = _validated_manifest_paths(item, payload["session_key"], validate_path)
        if not all_valid:
            results.append(SendResult(success=False, error="attachment unavailable or denied"))
        elif "images" in item:
            force_doc = bool(item.get("force_document"))
            photo_images = [
                (f"file://{_quote(path)}", "") for path, voice in media
                if not voice and not force_doc and Path(path).suffix.lower() in image_exts
            ] + [
                (f"file://{_quote(path)}", "") for path in local
                if not force_doc and Path(path).suffix.lower() in image_exts
            ]
            footer_delivered = await adapter._send_image_batch(
                event, [*photo_images, *(tuple(image) for image in item["images"])],
                metadata, 0, results.append,
                footer_line=runtime_footer, footer_fallback=not bool(runtime_footer))
        else:
            footer_delivered = await adapter._deliver_media_attachments(
                event, media, local, force_document_attachments=item["force_document"],
                human_delay=0, metadata=metadata, record_delivery=results.append,
                runtime_footer=runtime_footer, footer_fallback=not bool(runtime_footer))
        if delivery_state is not None and runtime_footer:
            delivery_state["footer_delivered"] = footer_delivered
        for result in results:
            if record_delivery:
                record_delivery(result)
        if not results or not all(getattr(result, "success", False) for result in results):
            error = next((str(getattr(r, "error", "") or "attachment send failed")
                          for r in results if not getattr(r, "success", False)), "attachment send failed")
            await asyncio.to_thread(mark_failed, obligation_id, error)
            logger.error("[%s] response_delivery_dropped: attachment dispatch failed (%s)",
                         adapter.name, error)
            return False
        receipts = [mid for result in results for mid in adapter._delivery_receipt_ids(result)]
        await asyncio.to_thread(record_component_receipt, obligation_id, index, receipts)
    return True


async def deliver_media_attachments(
    adapter: Any, event: Any, media_files: list, local_files: list, *,
    force_document_attachments: bool, human_delay: float, metadata: dict[str, Any],
    record_delivery: Callable, runtime_footer: str = "", footer_fallback: bool = True,
    image_exts: frozenset[str], video_exts: frozenset[str],
    should_send_audio_fn: Callable[..., bool],
) -> bool:
    """Deliver MEDIA-tag files and detected local files by type with per-component reporting."""
    from urllib.parse import quote as _quote
    from gateway.platforms.base import SendResult

    def _as_image(path: str) -> bool:
        return Path(path).suffix.lower() in image_exts and not force_document_attachments

    image_paths = [p for p, is_voice in media_files if not is_voice and _as_image(p)]
    image_paths += [p for p in local_files if _as_image(p)]
    footer_delivered = False
    if image_paths:
        footer_delivered = await adapter._send_image_batch(
            event, [(f"file://{_quote(p)}", "") for p in image_paths], metadata, human_delay,
            record_delivery, footer_line=runtime_footer, footer_fallback=footer_fallback)
    chat_id = event.source.chat_id

    async def _send_one(path: str, *, is_voice: bool, media_tag: bool) -> Any:
        ext = Path(path).suffix.lower()
        if media_tag and should_send_audio_fn(adapter.platform, ext, is_voice=is_voice):
            result = await adapter.send_voice(chat_id=chat_id, audio_path=path, metadata=metadata, is_voice=is_voice)
        elif ext in video_exts:
            if media_tag:
                logger.info("[%s] Sending video attachment (%s) to %s", adapter.name, ext, chat_id)
            result = await adapter.send_video(chat_id=chat_id, video_path=path, metadata=metadata)
        else:
            result = await adapter.send_document(chat_id=chat_id, file_path=path, metadata=metadata)
        if not result.success:
            logger.warning("[%s] Failed to send %s (%s): %s", adapter.name,
                           "media" if media_tag else "local file", ext, result.error)
            if not (isinstance(result.raw_response, dict) and result.raw_response.get("failure_notice_sent")):
                await adapter._notify_media_delivery_failure(chat_id, path, is_voice=is_voice, metadata=metadata)
        return result

    queue = [(p, v, True) for p, v in media_files if v or not _as_image(p)]
    if queue:
        logger.info("[%s] Delivering %d non-image MEDIA attachment(s)", adapter.name, len(queue))
    queue += [(p, False, False) for p in local_files if not _as_image(p)]
    for path, is_voice, media_tag in queue:
        if human_delay > 0:
            await asyncio.sleep(human_delay)
        try:
            record_delivery(await _send_one(path, is_voice=is_voice, media_tag=media_tag))
        except Exception as err:
            record_delivery(SendResult(success=False, error=str(err)))
            if media_tag:
                logger.warning("[%s] Error sending media: %s", adapter.name, err, exc_info=True)
            else:
                logger.error("[%s] Error sending local file %s: %s", adapter.name, path, err, exc_info=True)
    return footer_delivered


async def deliver_adapter_turn_response(
    adapter: Any, event: Any, session_key: str, response: str, *,
    is_ephemeral_response: bool, ephemeral_ttl: int,
    thread_metadata: Optional[dict[str, Any]], interrupt_event: asyncio.Event,
    record_delivery: Callable[[Any], None], anything_sent: Callable[[], bool],
    reply_anchor_fn: Callable[[Any], Optional[str]],
    mark_notify_fn: Callable[[Optional[dict[str, Any]]], dict[str, Any]],
) -> Optional[str]:
    """Extract, ledger, TTS, send final text, and deliver attachments for one adapter turn."""
    extracted = await adapter._extract_response_content(
        response, event, session_key, is_ephemeral_response=is_ephemeral_response)
    text_content, media_files = extracted.text_content, extracted.media_files
    final_meta = mark_notify_fn(thread_metadata)
    obligation_id, outbound_already_owned = await adapter._record_delivery_obligation(
        event, session_key, text_content, adapter, is_ephemeral_response,
        attachments=adapter._delivery_manifest(
            adapter.extract_media(response)[0], extracted.local_files, extracted.images,
            extracted.force_document_attachments),
        metadata=final_meta, reply_to=reply_anchor_fn(event))
    if outbound_already_owned:
        logger.info("[%s] Existing outbound obligation owns durable inbound turn for %s",
                    adapter.name, session_key)
        return None
    tts_paths, tts_requested_path = [], None
    if adapter._wants_auto_tts(event, session_key, interrupt_event, text_content, media_files):
        tts_paths, tts_requested_path = await adapter._synthesize_auto_tts(text_content, event.source)
    tts_caption_delivered = False
    for tts_index, tts_path in enumerate(tts_paths):
        try:
            tts_caption_delivered |= await adapter._play_tts_file(
                event, text_content, tts_path, tts_index == 0, final_meta,
                record_delivery, obligation_id)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tts_path)
    if not tts_paths and tts_requested_path is not None:
        with contextlib.suppress(OSError):
            os.remove(tts_requested_path)
    if (text_content or extracted.images or extracted.media_files or extracted.local_files
            or tts_paths or tts_caption_delivered):
        adapter.pause_typing_for_chat(event.source.chat_id)
    if text_content and not tts_caption_delivered:
        await adapter._send_final_text(
            event, session_key, text_content, final_meta,
            is_ephemeral_response, ephemeral_ttl, record_delivery, obligation_id)
    if obligation_id:
        await adapter._deliver_ledger_attachments(obligation_id, event, record_delivery)
        if not (text_content or extracted.images or extracted.local_files or media_files):
            await adapter._deliver_attachments(
                event, extracted, final_meta,
                anything_sent=anything_sent() or tts_caption_delivered,
                record_delivery=record_delivery)
    else:
        await adapter._deliver_attachments(
            event, extracted, final_meta,
            anything_sent=anything_sent() or tts_caption_delivered,
            record_delivery=record_delivery)
    return response


async def finalize_final_obligation(adapter: Any, obligation_id: str, result: Any, event: Any,
                              delivery_adapter: Any) -> None:
    """Mark the ledger row delivered/failed (best-effort). On ``send_path_degraded`` with a
    replacement adapter live, trigger another redelivery sweep (the watcher's may have run
    before this failure landed; atomic claiming keeps it idempotent). On any other rejection arm
    the runner's timed redelivery, so the reply goes out once the flood penalty or the retry
    backoff has passed instead of waiting for the next restart (#91653)."""
    try:
        from gateway.dead_targets import classify_dead_error
        from gateway.delivery_ledger import is_reconnect_only, mark_delivered, mark_failed
        if getattr(result, "success", False):
            await asyncio.to_thread(mark_delivered, obligation_id, delivery_receipt_ids(result))
            return
        error = str(getattr(result, "error", "") or "")
        await asyncio.to_thread(mark_failed, obligation_id, error)
        if is_reconnect_only(error):
            redeliver = getattr(
                adapter.gateway_runner, "_redeliver_failed_obligations_for_platform", None)
            live = adapter._final_delivery_adapter(event.source)
            if live is not delivery_adapter and callable(redeliver):
                await redeliver(event.source.platform,
                                profile=getattr(delivery_adapter, "_owner_profile", None))
        elif classify_dead_error(error) is None:  # a dead chat is never retried: no timer to wake
            schedule = getattr(adapter.gateway_runner, "_schedule_flood_redelivery", None)
            if callable(schedule):
                schedule(event.source.platform,
                         profile=getattr(delivery_adapter, "_owner_profile", None))
    except Exception:
        logger.debug("delivery ledger update failed", exc_info=True)
