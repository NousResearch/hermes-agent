"""Inbound Telegram dice (🎲 🎯 🏀 ⚽ 🎳 🎰): an animated emoji with a server-rolled value.

A dice message carries no text or media, so without its own handler PTB matched no filter
and the throw vanished. Same gate/observe path as a contact card: an observed throw keeps its roll.
"""

from __future__ import annotations

from gateway.platforms.event import MessageType
from gateway.platforms.helpers import authorization_ready


async def handle_dice_message(adapter, update, context) -> None:
    msg = adapter._effective_update_message(update)
    dice = getattr(msg, "dice", None) if msg else None
    if dice is None:
        return
    if not (await authorization_ready(adapter) and adapter._is_user_authorized_from_message(msg)):
        adapter._log_blocked_user(msg)
        return
    proceed = adapter._should_process_message(msg)
    if not proceed and not adapter._should_observe_unmentioned_group_message(msg):
        return
    event = adapter._build_message_event(msg, MessageType.TEXT, update_id=update.update_id)
    event.text = f"[The user sent a Telegram dice: {dice.emoji} rolled {dice.value}.]"
    if not proceed:  # observed chatter keeps the roll; the message itself has no text to save
        adapter._observe_unmentioned_group_message(msg, MessageType.TEXT, update_id=update.update_id, event=event)
        return
    await adapter.handle_message(adapter._apply_telegram_group_observe_attribution(event))
