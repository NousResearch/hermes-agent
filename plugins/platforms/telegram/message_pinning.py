"""Optional Telegram message pinning; deliberately never re-pins on status updates."""
from gateway.platforms.base import SendResult
import logging

logger = logging.getLogger(__name__)


class TelegramMessagePinningMixin:
    supports_message_pinning = True

    async def pin_message(self, chat_id: str, message_id: str) -> SendResult:
        if self._bot is None:
            return SendResult(False, error="Telegram transport unavailable", error_kind="unknown")
        try:
            await self._bot.pin_chat_message(
                chat_id=chat_id, message_id=int(message_id), disable_notification=True,
                read_timeout=10, write_timeout=10, connect_timeout=10, pool_timeout=10,
            )
            return SendResult(True, message_id=message_id)
        except Exception:
            logger.debug("Telegram pin failed", exc_info=True)
            # The consumer falls back to transition notifications, never a replacement pin.
            return SendResult(False, error="Telegram pin unavailable", error_kind="unknown")
