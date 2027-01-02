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
from gateway.platforms.helpers import hash_for_log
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
                         attachments: list[str], record_delivery: Callable
                         ) -> tuple[bool, bool]:
    """Ledger bracket around one adapter call carrying the final text and all attachments.

    Returns ``(complete, timed_out)``. A failed combined send (one oversized file, a dropped
    connection) sends the text on its own and returns ``complete=False``: the caller still
    owes the attachments. A timeout may already have been accepted; the reply is not sent
    again (the ledger can only replay the text, so recovery would duplicate the body and
    still lose the files) and the recipient is told the attachments were not confirmed.
    """
    attachments_owed = False
    timed_out = False

    async def _send(delivery_adapter: Any, obligation_id: Optional[str],
                    send_metadata: dict[str, Any]) -> Any:
        nonlocal attachments_owed, timed_out
        logger.info("[%s] Sending response (%d chars) with %d attachment(s) to %s",
                    delivery_adapter.name, len(text_content), len(attachments),
                    hash_for_log(event.source.chat_id))
        if obligation_id is not None:
            await adapter._release_turn_marker(event)  # the ledger now owns the crash recovery
        result = await delivery_adapter.send_text_with_attachments(
            chat_id=event.source.chat_id, content=text_content, file_paths=attachments,
            reply_to=reply_to, metadata=send_metadata)
        if not result.success:
            logger.warning("[%s] Combined final delivery failed: %s", adapter.name, result.error)
            if adapter._is_timeout_error(result.error or ""):
                timed_out = True
                # The server may have accepted the mail. Do not resend the original reply;
                # the recipient still has to hear that the files could not be confirmed.
                await delivery_adapter._notify_media_delivery_failure(
                    event.source.chat_id, "", metadata=send_metadata)
            else:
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
    return not attachments_owed, timed_out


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
        complete, timed_out = await _send_combined(
            adapter, event, session_key, text_content, metadata, reply_to=reply_to,
            attachments=attachments, record_delivery=record_delivery)
        if complete:
            # A dropped staging copy means a surviving file went out without its sibling;
            # the normal path announces that, the combined return has to do it itself.
            if getattr(extracted, "staging_failed", False) and not timed_out:
                live = adapter._final_delivery_adapter(event.source)
                await live._notify_media_delivery_failure(
                    event.source.chat_id, "", metadata=metadata)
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
