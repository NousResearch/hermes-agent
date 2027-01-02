"""Discord ``gateway_platform_event`` fire-sites: normalize SDK events into plain-dict envelopes.

``message_edited``, ``message_deleted``, ``thread_created``, ``thread_renamed`` and ``reaction``
are normalized here and handed to the gateway's post-auth boundary. Bot-authored events and events
missing ids drop (fail closed); no subscriber means no work (the ``has_hook`` fast path).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")


class DiscordPlatformEventsMixin:
    """Fire-sites for ``gateway_platform_event``; mixed into ``DiscordAdapter``."""

    name: str
    build_source: Any
    _platform_events_subscribed: Any
    _refresh_live_gates: Any
    _role_grants: Any

    def _thread_id_and_chat_for_channel(self, channel) -> tuple[Optional[str], Optional[str]]:
        """Return ``(thread_id, chat_id)``; for a thread chat_id is the thread id (dispatch session key)."""
        if channel is None:
            return None, None
        chan_id = getattr(channel, "id", None)
        if chan_id is None:
            return None, None
        from plugins.platforms.discord import adapter as _facade
        is_thread = isinstance(channel, getattr(_facade.discord, "Thread", ()))
        return (str(chan_id) if is_thread else None), str(chan_id)

    def _source_for_platform_event(
        self, *, chat_id: str, user_id: Optional[str], user_name: Optional[str],
        thread_id: Optional[str], guild_id: Optional[str], message_id: Optional[str] = None,
        chat_type: Optional[str] = None, role_authorized: bool = False,
    ):
        """Build the SessionSource the gateway authorizes against; missing identity raises (fail closed)."""
        if not user_id or not chat_id:
            raise ValueError("gateway_platform_event requires actor and chat identities")
        return self.build_source(
            chat_id=chat_id, chat_type=chat_type or ("thread" if thread_id else "group"), user_id=user_id,
            user_name=user_name, thread_id=thread_id, guild_id=guild_id, message_id=message_id,
            role_authorized=role_authorized,
        )

    async def _fire_platform_event(self, event: dict[str, Any], source) -> None:
        """Forward one envelope to the gateway boundary; no callback -> fail closed, errors never escape."""
        handler = getattr(self, "_platform_event_handler", None)
        if handler is None:
            return
        try:
            await handler(event, source)
        except Exception:
            logger.debug("[%s] gateway_platform_event dispatch error", self.name, exc_info=True)

    async def _emit_platform_event(self, event_type: str, build) -> None:
        """Normalize one event via ``build()`` -> ``(payload, source_kwargs)`` (None drops) and dispatch."""
        if not self._platform_events_subscribed():
            return
        try:
            built = build()
            if built is None:
                return
            payload, source_kwargs = built
            event = {"platform": "discord", "event_type": event_type, "payload": payload}
            source = self._source_for_platform_event(**source_kwargs)
        except Exception:
            logger.debug("[%s] %s normalize error", self.name, event_type, exc_info=True)
            return
        await self._fire_platform_event(event, source)

    def _message_event_parts(self, message, extra_payload):
        """Shared normalizer for message edit/delete: (payload, source kwargs) or None."""
        author = getattr(message, "author", None)
        from plugins.platforms.discord.adapter_authorization import is_automated_message
        if is_automated_message(message):
            return None  # bot's own progressive edits are noise, not user events
        thread_id, chat_id = self._thread_id_and_chat_for_channel(getattr(message, "channel", None))
        message_id = getattr(message, "id", None)
        if chat_id is None or message_id is None:
            return None
        guild = getattr(message, "guild", None)
        payload = {
            "chat_id": str(chat_id)[:128], "message_id": str(message_id)[:128],
            "thread_id": thread_id[:128] if thread_id else None, **extra_payload(message, author),
        }
        return payload, dict(
            chat_id=str(chat_id), user_id=str(getattr(author, "id", "") or "") or None,
            user_name=getattr(author, "display_name", None), thread_id=thread_id,
            guild_id=str(getattr(guild, "id", "")) if guild else None, message_id=str(message_id),
        )

    @staticmethod
    def _thread_event_parts(thread, extra_payload):
        """Shared normalizer for thread create/rename; the owner is the authorized actor
        because Discord's event carries none (same trade-off as ``message_deleted``)."""
        thread_id = getattr(thread, "id", None)
        owner_id = getattr(thread, "owner_id", None)
        if thread_id is None:
            return None
        parent_id = getattr(thread, "parent_id", None)
        guild = getattr(thread, "guild", None)
        payload = {
            "thread_id": str(thread_id)[:128],
            "parent_chat_id": str(parent_id)[:128] if parent_id is not None else None,
            **extra_payload(thread, owner_id),
        }
        return payload, dict(
            chat_id=str(thread_id), user_id=str(owner_id) if owner_id is not None else None,
            user_name=None, thread_id=str(thread_id),
            guild_id=str(getattr(guild, "id", "")) if guild else None,
        )

    async def _on_platform_message_edit(self, before, after) -> None:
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

    def _reaction_event_parts(self, payload):
        """``on_raw_reaction_add`` -> ``reaction`` parts, Telegram-shaped payload (emojis,
        custom_emoji_ids, chat_id, message_id, thread_id). The bot's own reactions drop;
        missing ids drop (fail closed)."""
        user_id = getattr(payload, "user_id", None)
        channel_id = getattr(payload, "channel_id", None)
        message_id = getattr(payload, "message_id", None)
        if user_id is None or channel_id is None or message_id is None:
            return None
        bot_id = getattr(getattr(getattr(self, "_client", None), "user", None), "id", None)
        if bot_id is not None and user_id == bot_id:
            return None
        member = getattr(payload, "member", None)
        if member is not None and getattr(member, "bot", False):
            return None
        client = getattr(self, "_client", None)
        channel = None
        get_channel = getattr(client, "get_channel", None)
        if callable(get_channel):
            try:
                channel = get_channel(channel_id)
            except (AttributeError, KeyError, TypeError, ValueError):
                channel = None  # cache miss/bad id: fall back to the payload's channel id
        thread_id, chat_id = self._thread_id_and_chat_for_channel(channel)
        chat_id = chat_id or str(channel_id)
        emoji = getattr(payload, "emoji", None)
        emojis, custom_emoji_ids = [], []
        if emoji is not None:
            custom_id = getattr(emoji, "id", None)
            if custom_id is not None:
                custom_emoji_ids.append(str(custom_id)[:128])
            else:
                name = getattr(emoji, "name", None) or str(emoji)
                if name:
                    emojis.append(str(name)[:64])
        guild_id = getattr(payload, "guild_id", None)
        author_id = getattr(payload, "message_author_id", None)
        event_payload = {
            "emojis": emojis, "custom_emoji_ids": custom_emoji_ids,
            "chat_id": str(chat_id)[:128], "message_id": str(message_id)[:128],
            "thread_id": thread_id[:128] if thread_id else None,
            "message_author_id": str(author_id)[:128] if author_id is not None else None,
        }
        return event_payload, dict(
            chat_id=str(chat_id), user_id=str(user_id),
            user_name=getattr(member, "display_name", None) if member is not None else None,
            thread_id=thread_id, guild_id=str(guild_id) if guild_id is not None else None,
            message_id=str(message_id),
            chat_type="dm" if guild_id is None else ("thread" if thread_id else "group"),
            role_authorized=self._reaction_role_authorized(user_id, member, guild_id),
        )

    def _reaction_role_authorized(self, user_id, member, guild_id) -> bool:
        """Reuse the guild-scoped message role check; reactions never mint DM role grants."""
        if guild_id is None:
            return False
        client = getattr(self, "_client", None)
        get_guild = getattr(client, "get_guild", None)
        guild = get_guild(guild_id) if callable(get_guild) else None
        if guild is None:
            return False
        self._refresh_live_gates()
        return self._role_grants(str(user_id), member, guild=guild, is_dm=False)

    async def _on_platform_reaction_add(self, payload) -> None:
        """Normalize ``on_raw_reaction_add`` into event_type ``reaction`` (raw = works on uncached messages)."""
        await self._emit_platform_event("reaction", lambda: self._reaction_event_parts(payload))

    async def _on_platform_message_delete(self, message) -> None:
        """Normalize ``on_message_delete`` into ``message_deleted``. Discord omits the
        deleter, so the author (the only cached identity) is the source; uncached deletions never fire."""
        def _extra(message, author):
            return {"author_id": str(getattr(author, "id", "") or "")[:128] or None}
        await self._emit_platform_event("message_deleted", lambda: self._message_event_parts(message, _extra))

    async def _on_platform_thread_create(self, thread) -> None:
        """Normalize ``on_thread_create`` into event_type ``thread_created``."""
        def _extra(thread, owner_id):
            name = getattr(thread, "name", None)
            return {
                "name": name[:256] if isinstance(name, str) else None,
                "owner_id": str(owner_id)[:128] if owner_id is not None else None,
            }
        await self._emit_platform_event("thread_created", lambda: self._thread_event_parts(thread, _extra))

    async def _on_platform_thread_update(self, before, after) -> None:
        """Normalize ``on_thread_update`` renames into ``thread_renamed``; non-rename updates are dropped."""
        def _build():
            old_name = getattr(before, "name", None)
            new_name = getattr(after, "name", None)
            if old_name == new_name or not isinstance(new_name, str):
                return None
            return self._thread_event_parts(after, lambda _t, _o: {
                "old_name": old_name[:256] if isinstance(old_name, str) else None,
                "new_name": new_name[:256],
            })
        await self._emit_platform_event("thread_renamed", _build)
