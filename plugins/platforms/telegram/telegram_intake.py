"""Which inbound Telegram updates core treats as messages to the bot."""

from typing import Any, Optional


def is_bot_chat(adapter: Any, message: Any) -> bool:
    """Private topics can mirror a user's message into the bot's own chat, retaining the sender."""
    bot_id = getattr(getattr(adapter, "_bot", None), "id", None)
    return bot_id is not None and getattr(getattr(message, "chat", None), "id", None) == bot_id


def effective_update_message(update: Any) -> Optional[Any]:
    """Message-like payload for normal messages and channel posts (``update.channel_post``).

    Business updates (``business_message`` / ``edited_business_message``) are the owner's own chats
    with third parties, relayed because the bot is connected as a Telegram Business chatbot. They are
    never a DM to the bot: answering one as the owner's command sends the reply to the contact. Core
    drops them; a Business plugin claims them in an earlier handler group. Guest updates
    (``guest_message``) come from chats the bot is not in and are dropped the same way.
    """
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    if message is not None and any(
            message is getattr(update, field, None)
            for field in ("business_message", "edited_business_message", "guest_message")):
        return None
    return message
