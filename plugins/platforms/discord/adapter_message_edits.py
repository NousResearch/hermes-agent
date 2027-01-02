"""What a Discord ``MESSAGE_UPDATE`` does: tell plugin subscribers, then start the turn an edit asks for.

A message starts at most one turn. An edit that mentions the bot starts it when the message, as sent,
did not: it was not addressed to the bot, or a gate refused it. Correcting an answered message is not
a new turn.

``before`` cannot tell the two apart. discord.py copies it from the cached message, from which
``_handle_message`` strips the mention, and a channel may not have needed a mention when the message
came in. So ``_dispatch_discord_message`` records each message it hands over in ``_turn_message_ids``.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gateway.platforms.helpers import MessageDeduplicator


class DiscordMessageEditsMixin:
    _dedup: MessageDeduplicator
    _turn_message_ids: MessageDeduplicator
    _dispatch_discord_message: Callable[..., Any]
    _emit_platform_event: Callable[..., Any]
    _message_event_parts: Callable[..., Any]
    _self_is_explicitly_mentioned: Callable[..., bool]

    async def _on_message_edit(self, before: Any, after: Any) -> None:
        """Plugins first: a dispatched turn strips the mention from ``after``."""
        await self._on_platform_message_edit(before, after)
        await self._dispatch_edited_message(before, after)

    async def _dispatch_edited_message(self, before: Any, after: Any) -> bool:
        """Send an edit that mentions the bot through live ingress, unless its message had its turn."""
        message_id = str(after.id)
        if (
            # Discord's own updates (link preview, new thread) leave the edit timestamp alone.
            after.edited_at == before.edited_at
            or not self._self_is_explicitly_mentioned(after)
            or self._turn_message_ids.contains(message_id)
        ):
            return False
        self._dedup.discard(message_id)  # claimed by the original delivery
        return await self._dispatch_discord_message(after)

    async def _on_platform_message_edit(self, before: Any, after: Any) -> None:
        """Normalize ``on_message_edit`` into event_type ``message_edited``."""
        def _extra(message, author):
            text = getattr(message, "content", None)
            edited_at = getattr(message, "edited_at", None)
            return {
                "text": text[:8192] if isinstance(text, str) else None,
                "edited_at": (
                    str(edited_at.isoformat())[:64]
                    if edited_at is not None and hasattr(edited_at, "isoformat")
                    else None
                ),
            }
        message = after if after is not None else before
        await self._emit_platform_event("message_edited", lambda: self._message_event_parts(message, _extra))
