"""Opt-in Telegram reaction replies. Only a confirmed send establishes a target and topic."""
from __future__ import annotations

import asyncio
import logging
import time

from gateway import rich_sent_store
from gateway.platforms.event import MessageType
from gateway.platforms.reaction_triggers import parse_reaction_triggers, reaction_target
from plugins.platforms.telegram.telegram_live_gates import authorization_ready

logger = logging.getLogger(__name__)
_MARKER = "telegram_reaction_target"


_MEDIA = {"voice": "a voice message", "photo": "a photo", "media": "a photo", "document": "a document",
          "video": "a video", "audio": "an audio file", "animation": "an animation"}


async def remember_media(adapter, result, kwargs):
    if kind := next((k for k in _MEDIA if k in kwargs), None):
        await remember(adapter, result, kind)


def _emoji_key(emoji):
    return emoji.replace("\ufe0f", "")  # Presentation selector: Telegram sends ❤ even for ❤️.


def _triggers(adapter):
    raw = (adapter.config.extra or {}).get("reaction_triggers")
    if isinstance(raw, list):
        raw = [_emoji_key(e) for e in raw if isinstance(e, str)]
    return parse_reaction_triggers(raw)


def _remember(bot_id, messages, media):
    for msg in messages:
        data = (msg.get("result") or msg) if isinstance(msg, dict) else msg.to_dict()
        chat, mid = data.get("chat") or {}, data.get("message_id")
        if not chat.get("id") or not mid:
            continue
        thread = data.get("message_thread_id") if data.get("is_topic_message") or chat.get("is_forum") else None
        if data.get("is_topic_message") and not thread:
            continue  # An incomplete topic receipt is not evidence of General.
        if chat.get("is_forum") and chat.get("type") in ("group", "supergroup") and thread is None:
            thread = 1  # As for typed messages, only a confirmed forum receipt establishes General.
        if media:
            body = data.get("caption") or _MEDIA[media]
            if not rich_sent_store.record(chat["id"], mid, body):
                continue
        rich_sent_store.record_marker(chat["id"], [mid], _MARKER, f"{bot_id}:{thread or 0}:{int(time.time())}")


async def remember(adapter, result, media=None):
    """Use the returned message, not the requested route: Telegram may have retried elsewhere."""
    try:
        if _triggers(adapter) is not None:
            messages = result if isinstance(result, (tuple, list)) else (result,)
            await asyncio.to_thread(_remember, adapter._bot.id, messages, media)
    except Exception:
        logger.debug("Could not index a Telegram reaction target", exc_info=True)


def _target(bot_id, chat, mid):
    marker = rich_sent_store.lookup_marker(chat.id, mid, _MARKER)
    if marker:
        try:
            owner, thread, stamp = map(int, marker.split(":"))
        except ValueError:
            return None, None
        if owner == bot_id and 0 <= time.time() - stamp < 48 * 3600 and thread >= 0 and (thread or not chat.is_forum or chat.type == "private"):
            return thread or None, rich_sent_store.lookup(chat.id, mid)
    return None, None


async def dispatch(adapter, update, message_cls):
    mr = update.message_reaction
    if (allowed := _triggers(adapter)) is None or bool(mr.user) == bool(mr.actor_chat):
        return
    if mr.user and (not mr.user.id or mr.user.is_bot or mr.user.id == adapter._bot.id):
        return
    old = {_emoji_key(e) for r in mr.old_reaction if (e := getattr(r, "emoji", None))}
    added = [e for r in mr.new_reaction if (e := getattr(r, "emoji", None)) and (key := _emoji_key(e))
             and key not in old and reaction_target(allowed, key) == "own"]
    if not added or not await authorization_ready(adapter):
        return
    thread, body = await asyncio.to_thread(_target, adapter._bot.id, mr.chat, mr.message_id)
    if not body:
        logger.debug("Ignoring Telegram reaction: unknown target or topic")
        return
    target = message_cls(mr.message_id, mr.date, mr.chat, from_user=adapter._bot.bot, text=body)
    msg = message_cls(None, mr.date, mr.chat, from_user=mr.user, sender_chat=mr.actor_chat, text=" ".join(added),
                      message_thread_id=thread, is_topic_message=bool(thread), reply_to_message=target)
    if not adapter._is_user_authorized_from_message(msg) or not adapter._should_process_message(msg):
        return
    if not mr.user:
        source = adapter._source_from_message_for_auth(msg)
        if adapter._is_sender_authorized(source.user_id, source.chat_type, source.chat_id, thread_id=source.thread_id) is not True:
            return
    event = adapter._build_message_event(msg, MessageType.TEXT, update_id=update.update_id)
    event.allow_gateway_control = False  # A reaction is a reply, never a gateway approval or denial.
    # A reaction has no message to reply to or decorate with lifecycle reactions.
    event.message_id = event.source.message_id = None
    if not mr.user:
        event.user_id = event.source.user_id = str(mr.actor_chat.id)
        event.user_name = event.source.user_name = mr.actor_chat.title
    adapter._enqueue_text_event(adapter._apply_telegram_group_observe_attribution(event))
