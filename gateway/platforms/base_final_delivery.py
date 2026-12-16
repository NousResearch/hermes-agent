"""Final-response delivery: the text send plus the attachment delivery, or one combined send.

Adapters whose transport turns each send call into a separate message (email: one SMTP
message per call) set ``supports_combined_text_attachments`` and implement
``send_text_with_attachments``. For a reply with text and local files the gateway then
hands both to the adapter in one call instead of sending the text first and every
attachment afterwards (#74321). The delivery ledger brackets that send the same way it
brackets a text-only final.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote

from gateway.platforms.base_delivery_ledger import ledger_bracket
from hermes_cli.observability.shared_metrics_gateway import stop_reply_clock

logger = logging.getLogger(__name__)


def combined_attachment_paths(extracted: Any) -> Optional[list[str]]:
    """Local attachment paths that can ride the final text in ONE message, else None.

    A remote image URL or a captioned image is not a local attachment this lane can
    carry faithfully; those replies keep the normal text-then-attachments path.
    """
    paths: list[str] = []
    for url, alt in extracted.images:
        if alt or not url.startswith("file://"):
            return None
        paths.append(unquote(url[7:]))
    paths += [path for path, _is_voice in extracted.media_files]
    paths += list(extracted.local_files)
    paths = list(dict.fromkeys(paths))
    if not paths or any(not Path(path).is_file() for path in paths):
        return None
    return paths


async def _send_combined(adapter: Any, event: Any, session_key: str, text_content: str,
                         metadata: dict[str, Any], *, reply_to: Optional[str],
                         attachments: list[str], record_delivery: Callable) -> bool:
    """Ledger bracket around one adapter call carrying the final text and all attachments.

    A failed combined send (one oversized file, a dropped connection) sends the text on its
    own and returns False: the caller still owes the attachments. A timeout may already have
    been accepted, so it is not sent again.
    """
    attachments_owed = False

    async def _send(delivery_adapter: Any, obligation_id: Optional[str],
                    send_metadata: dict[str, Any]) -> Any:
        nonlocal attachments_owed
        logger.info("[%s] Sending response (%d chars) with %d attachment(s) to %s",
                    delivery_adapter.name, len(text_content), len(attachments),
                    event.source.chat_id)
        if obligation_id is not None:
            await adapter._release_turn_marker(event)  # the ledger now owns the crash recovery
        result = await delivery_adapter.send_text_with_attachments(
            chat_id=event.source.chat_id, content=text_content, file_paths=attachments,
            reply_to=reply_to, metadata=send_metadata)
        if not result.success:
            logger.warning("[%s] Combined final delivery failed: %s", adapter.name, result.error)
            if not adapter._is_timeout_error(result.error or ""):
                attachments_owed = True
                result = await delivery_adapter._send_with_retry(
                    chat_id=event.source.chat_id, content=text_content, reply_to=reply_to,
                    metadata=send_metadata)
        stop_reply_clock(delivery_adapter, event.source.chat_id, result)
        return result

    result, _delivery_adapter = await ledger_bracket(
        adapter, event, session_key, text_content, _send, metadata=metadata,
        is_ephemeral_response=False)
    record_delivery(result)
    return not attachments_owed


async def deliver_final_response(
    adapter: Any, event: Any, session_key: str, extracted: Any, text_content: str,
    metadata: dict[str, Any], reply_to: Optional[str], *, is_ephemeral_response: bool,
    ephemeral_ttl: int, tts_caption_delivered: bool, voice_only: bool,
    delivery_attempted: bool, record_delivery: Callable,
) -> None:
    """Deliver a reply's text and attachments: combined when the adapter opts in, else as before."""
    attachments = None
    if (text_content and not tts_caption_delivered and not voice_only
            and not is_ephemeral_response):
        attachments = combined_attachment_paths(extracted)
    if attachments:
        # Resolved only when there is something to combine: a text-only final leaves the
        # transport choice to the ledger bracket, which may see a reconnected adapter.
        live = adapter._final_delivery_adapter(event.source)
        if not (getattr(live, "supports_combined_text_attachments", False)
                and callable(getattr(live, "send_text_with_attachments", None))):
            attachments = None
    if attachments:
        logger.info("[%s] Sending final response with %d attachment(s) in one message",
                    adapter.name, len(attachments))
        if await _send_combined(
                adapter, event, session_key, text_content, metadata, reply_to=reply_to,
                attachments=attachments, record_delivery=record_delivery):
            return
        delivery_attempted = True
    elif text_content and not tts_caption_delivered and not voice_only:
        def _record_text(result: Any) -> None:
            nonlocal delivery_attempted
            delivery_attempted = delivery_attempted or result is not None
            record_delivery(result)

        await adapter._send_final_text(
            event, session_key, text_content, metadata,
            is_ephemeral_response, ephemeral_ttl, _record_text)
    await adapter._deliver_attachments(
        event, extracted, metadata,
        anything_sent=delivery_attempted or tts_caption_delivered or voice_only,
        record_delivery=record_delivery)
