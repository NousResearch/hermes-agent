"""Bot API ephemeral group whispers for busy acknowledgements.

Opt-in: ``telegram.extra.ephemeral_messages`` (default off). The gateway stamps
``metadata["ephemeral_for"]`` with the sender's user id for a group text busy-ack; this
module turns that into ``sendMessage``'s ``ephemeral_message_parameters`` so only the
sender sees the ack. Any failure is a final, non-retried result: falling back to a normal
send would leak the notice to the whole group.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from gateway.platforms.base import SendResult
from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

logger = logging.getLogger("gateway.telegram")


def _refusal(error: str) -> SendResult:
    """``ephemeral_refused`` marks the result retry-final (adapter._send_retry_is_final):
    neither ``_send_with_retry`` nor its plain-text fallback may re-send it."""
    return SendResult(
        success=False, error=error, retryable=False, raw_response={"ephemeral_refused": True})


async def maybe_send_ephemeral(adapter: Any, chat_id: str, content: str,
                               metadata: Optional[dict[str, Any]]) -> Optional[SendResult]:
    """Deliver *content* as a group-only whisper when asked; ``None`` = normal send.

    Raw ``do_api_request``: the pinned python-telegram-bot predates
    ``ephemeral_message_parameters``. DMs (and chats Telegram reports as private) need no
    whisper — they return ``None`` so the ordinary path sends the message as before.
    """
    if not getattr(adapter, "_ephemeral_messages_enabled", False):
        return None
    receiver = (metadata or {}).get("ephemeral_for")
    if not receiver:
        return None
    try:
        cid = normalize_telegram_chat_id(chat_id)
        if isinstance(cid, int) and cid > 0:
            return None  # DMs have nothing to hide — normal send
        payload: dict[str, Any] = {
            "chat_id": cid,
            "text": adapter.format_message(content),
            "parse_mode": "MarkdownV2",
            "ephemeral_message_parameters": {"receiver_user_id": int(receiver)},
        }
        thread_id = adapter._metadata_thread_id(metadata)
        if thread_id and thread_id.isdigit():
            payload["message_thread_id"] = int(thread_id)
    except (AttributeError, TypeError, ValueError):
        logger.debug("[Telegram] ephemeral payload build failed", exc_info=True)
        return _refusal("ephemeral_invalid")
    try:
        ok = bool(await adapter._bot.do_api_request("sendMessage", api_kwargs=payload))
    except Exception as exc:  # health: allow BLE001 -- any API failure is this whisper's refusal; it must never reach the group
        from plugins.platforms.telegram.adapter import _redact_telegram_error_text

        logger.debug("[Telegram] ephemeral send failed: %s",
                     _redact_telegram_error_text(exc), exc_info=True)
        return _refusal("ephemeral_failed")
    if ok:
        return SendResult(success=True, message_id=None)
    return _refusal("ephemeral_rejected")
