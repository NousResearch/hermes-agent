"""Literal Telegram progress on the native chunk/retry path."""
import asyncio
import html
import logging

logger = logging.getLogger(__name__)

from typing import Any, Optional
from gateway.platforms.base import SendResult
from plugins.platforms.telegram.telegram_chat_migration import edit_refusal, sent_message_id
from plugins.platforms.telegram.telegram_split import quotable_text, split_reply_anchor
from plugins.platforms.telegram.telegram_send_errors import classify_send_exception


def classify_edit_failure(self, message_id, err_str, safe_error, exc):
    _transient_markers = (
        "connecterror", "connect error", "connection error", "networkerror", "network error", "timed out", "readtimeout",
        "writetimeout", "server disconnected", "temporarily unavailable", "temporary failure", "httpx")
    if any(m in err_str for m in _transient_markers):
        logger.warning("[%s] Transient network error editing message %s (will retry): %s", self.name, message_id, safe_error)
        return SendResult(success=False, error=safe_error, retryable=True)
    logger.error("[%s] Failed to edit Telegram message %s: %s", self.name, message_id, safe_error)
    return SendResult(success=False, error=safe_error, **edit_refusal(exc))


def interim_edit_skipped(adapter, chat_id, content, finalize):
    if not finalize and utf16_len(content) <= adapter.MAX_MESSAGE_LENGTH and adapter._chat_outbound_slot_remaining(chat_id) > 0:
        logger.debug("[%s] skipping interim edit for chat %s (shared send+edit budget: slot busy)", adapter.name, chat_id)
        return True
    return False


def is_literal(metadata):
    return bool(metadata and metadata.get("_literal_text"))


def format_literal_message(content):
    return "<pre>" + html.escape(content, quote=False) + "</pre>"


def utf16_len(text):
    return len(text.encode("utf-16-le")) // 2


def literal_chunks(adapter, text):
    chunks = []
    while text:
        lo, hi, best = 1, len(text), 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if utf16_len(format_literal_message(text[:mid])) <= adapter.MAX_MESSAGE_LENGTH:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if not best:
            raise ValueError("Telegram literal chunk cannot fit")
        chunks.append(format_literal_message(text[:best]))
        text = text[best:]
    return chunks


async def send_literal_locked(adapter, chat_id, content, reply_to, metadata):
    chunks = literal_chunks(adapter, content)
    delivered = []
    try:
        result = await adapter._send_chunks(chat_id, chunks, delivered, reply_to, metadata, adapter._telegram_error_types())
    except Exception as exc:
        logger.debug("Literal delivery failed", exc_info=True)
        classified = classify_send_exception(adapter, exc)
        result = adapter._with_partial_send(classified, chunks[len(delivered):], delivered, tail_certain=classified.retryable)
    result.raw_response = {**(result.raw_response or {}), "message_ids": list(delivered)}
    return result


async def edit_literal(adapter, chat_id, message_id, content):
    formatted = format_literal_message(content)
    if utf16_len(formatted) > adapter.MAX_MESSAGE_LENGTH:
        return SendResult(success=False, error="message_too_long", error_kind="too_long")
    cooldown = adapter._send_flood_cooldown_remaining(chat_id)
    if cooldown is not None:
        from plugins.platforms.telegram.adapter import _flood_cap_result
        return _flood_cap_result(cooldown)
    # Progress edits may be the last update of a turn, so use the send budget's wait
    # rather than returning a successful preview skip that loses the final entry.
    remaining = adapter._chat_outbound_slot_remaining(chat_id)
    if remaining > 0:
        await asyncio.sleep(remaining)
    adapter._hold_chat_outbound_slot(chat_id)
    try:
        await adapter._edit_text(chat_id, message_id, formatted, "HTML")
        return SendResult(success=True, message_id=message_id)
    except Exception as exc:
        logger.debug("Literal delivery failed", exc_info=True)
        if "not modified" in str(exc).lower():
            return SendResult(success=True, message_id=message_id)
        wait = getattr(exc, "retry_after", None)
        if wait is not None:
            return adapter._record_send_flood_cooldown(chat_id, float(wait))
        if refusal := edit_refusal(exc):
            return SendResult(success=False, error="chat migrated", retryable=False, **refusal)
        result = classify_send_exception(adapter, exc)
        # Edits are idempotent, including a transport failure after a request left.
        result.retryable = result.retryable or bool((result.raw_response or {}).get("delivery_uncertain"))
        return result


async def send_chunks(
    self, chat_id: str, chunks: list[str], delivered: list[str], reply_to: Optional[str],
    metadata: Optional[dict[str, Any]], error_types: tuple) -> SendResult:
    """Deliver ``chunks`` in order, appending landed ids to ``delivered`` (pre-seeded on resume: the
    routing chunk index continues). A mid-loop refusal returns the ``partial_overflow`` result."""
    thread_id, used_thread_fallback, prior = self._metadata_thread_id(metadata), False, len(delivered)
    requested_thread_id = self._message_thread_id_for_send(thread_id)
    reply_to = split_reply_anchor(self, chat_id, reply_to, metadata, prior + len(chunks))
    for chunk in chunks:
        outcome = await self._send_chunk_with_retries(
            chat_id, chunk, len(delivered), reply_to, metadata, thread_id, used_thread_fallback, error_types)
        if isinstance(outcome, SendResult):
            # Every SendResult returned here is a DEFINITE non-delivery (flood cap, DM-topic refusal);
            # ambiguous timeouts raise instead, so the remainder is safe to resume from.
            return self._with_partial_send(outcome, chunks[len(delivered) - prior:], delivered)
        msg, used_thread_fallback = outcome
        delivered.append(sent_message_id(msg))
        # Telegram echoes no body in ``reply_to_message``: a later quote-reply resolves only here.
        text = html.unescape(chunk[5:-6]) if is_literal(metadata) else quotable_text(chunk, mdv2=True)
        await self._record_sent_text(chat_id, delivered[-1], text)
    await self._retrigger_typing(chat_id, metadata)
    return SendResult(
        success=True, message_id=delivered[0] if delivered else None,
        raw_response={
            "message_ids": list(delivered), "requested_thread_id": requested_thread_id, "thread_fallback": used_thread_fallback})