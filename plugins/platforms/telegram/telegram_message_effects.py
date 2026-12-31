"""Telegram Bot API message effects (completion animations).

``sendMessage``/``sendRichMessage`` accept ``message_effect_id`` for private chats only.
The ids below are verified live against the Bot API — an unknown id is rejected
server-side, so this stays the verified set. ``❤`` is deliberately absent: it fires only
on paid-message sends (EFFECT_ID_INVALID on regular messages).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

logger = logging.getLogger("gateway.telegram")

MESSAGE_EFFECT_IDS: dict[str, str] = {
    "👍": "5107584321108051014",
    "👎": "5104858069142078462",
    "🔥": "5104841245755180586",
    "🎉": "5046509860389126442",
    "🎊": "5046589136895476101",
}


def message_effect_id_for(chat_id: str, metadata: Optional[dict[str, Any]]) -> Optional[str]:
    """``message_effect_id`` for a fresh send, from ``metadata['message_effect']``.

    The turn-final gate lives where the metadata is attached (the stream consumer only sets
    it on a final send of a long-enough turn); here the platform limits apply: private
    chats only (groups/channels reject the field), and the emoji must be a verified name
    or a numeric id Telegram issued for this bot. Anything else is skipped, never sent.
    """
    emoji = (metadata or {}).get("message_effect")
    if not emoji:
        return None
    effect_id = str(emoji) if str(emoji).isdigit() else MESSAGE_EFFECT_IDS.get(str(emoji))
    if not effect_id:
        logger.debug("[Telegram] Unknown message effect %r — skipping", emoji)
        return None
    try:
        cid = normalize_telegram_chat_id(chat_id)
    except (TypeError, ValueError):
        return None
    if not (isinstance(cid, int) and cid > 0):  # groups/channels: effect unsupported
        return None
    return effect_id
