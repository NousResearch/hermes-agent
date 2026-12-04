"""Which Discord threads and mentions reach this bot without an explicit user @mention.

Two persistent sets answer "may this bot answer here unmentioned?": ``_threads`` (threads the bot
has taken part in) and ``_owned_threads`` (threads the bot created). Every thread the bot creates,
whatever the live adapter path (``/thread``, auto-thread, session handoff, forum post), is recorded by
:func:`register_created_thread`. Threads created outside the adapter (such as by the Discord
tool or a standalone forum send) are recognized from Discord's creator metadata. With
``discord.thread_owner_routing`` on, only owned threads
skip the mention gate: answering one mention in somebody else's thread does not claim it.

A mention counts when it names the bot itself or one of the bot's own roles (``<@&ROLE_ID>``), so a
role ping works in multi-bot servers where users address a bot through its role.
"""
from __future__ import annotations

import logging
import re
from typing import Any

try:
    import discord
except ImportError:  # the adapter does not start without discord.py
    discord = None

logger = logging.getLogger(__name__)

_USER_MENTION = re.compile(r"<@!?(\d+)>")
_ROLE_MENTION = re.compile(r"<@&(\d+)>")


async def register_created_thread(thread_id: Any, trackers: tuple, adapter_name: str) -> None:
    """Record a thread this bot just created. The caller supplies the ownership tracker and adds the
    participation tracker only for creation paths that did so before owner routing."""
    thread_id = str(thread_id or "")
    if not thread_id:
        return
    for tracker in trackers:
        try:
            await tracker.mark_async(thread_id)
        except OSError as exc:
            # The in-memory mark holds until restart; a failed write must not fail the creation
            # (create_handoff_thread would otherwise fall back and open a second thread).
            logger.warning("[%s] Could not persist thread %s: %s", adapter_name, thread_id, exc)

def owns_thread(channel: Any, owned_threads: Any, client: Any) -> bool:
    if str(channel.id) in owned_threads:
        return True
    # REST-created threads have no live adapter to register them. Discord supplies
    # the creator user ID on every thread, independently of its parent being cached.
    bot_id = getattr(getattr(client, "user", None), "id", None)
    return (
        discord is not None
        and isinstance(channel, discord.Thread)
        and bot_id is not None
        and getattr(channel, "owner_id", None) == bot_id
    )

def _raw_mentioned_user_ids(message: Any) -> set[str]:
    """Extract user-mention IDs (``<@ID>`` and legacy ``<@!ID>``) from raw content,
    since ``message.mentions`` isn't always populated (mobile/edited/relayed)."""
    return set(_USER_MENTION.findall(getattr(message, "content", "") or ""))

def _self_role_ids(client: Any, message: Any) -> set[str]:
    """IDs of this bot's own roles in the message's guild (empty outside a guild). The default
    guild role (``@everyone``, whose ID is the guild's) is held by every member, so it never
    addresses this bot."""
    channel = getattr(message, "channel", None)
    guild = getattr(message, "guild", None) or getattr(channel, "guild", None)
    if guild is None or not client or not client.user:
        return set()
    get_member = getattr(guild, "get_member", None)
    member = get_member(client.user.id) if callable(get_member) else None
    member = member or getattr(guild, "me", None)
    role_ids = {str(role.id) for role in (getattr(member, "roles", None) or []) if getattr(role, "id", None)}
    role_ids.discard(str(getattr(guild, "id", "") or ""))
    return role_ids

def self_is_explicitly_mentioned(client: Any, message: Any) -> bool:
    """True when the bot is in ``message.mentions`` or raw-mentioned (itself or one of its
    roles) in the content. Role pings are read from the raw ``<@&ROLE_ID>`` token, which is
    present even when Discord does not hydrate ``message.role_mentions``."""
    if not client or not client.user:
        return False
    if client.user in getattr(message, "mentions", []):
        return True
    return self_is_raw_mentioned(client, message)

def self_is_raw_mentioned(client: Any, message: Any) -> bool:
    """True only for a literal ``<@bot>`` or ``<@&bot_role>`` token: reply-pings add us to
    ``message.mentions`` without one, and the bot admission gate must tell those apart."""
    if not client or not client.user:
        return False
    if str(client.user.id) in _raw_mentioned_user_ids(message):
        return True
    raw_roles = set(_ROLE_MENTION.findall(getattr(message, "content", "") or ""))
    return bool(raw_roles and _self_role_ids(client, message) & raw_roles)

def strip_self_mentions(client: Any, message: Any, content: str) -> str:
    """Remove this bot's own user and role mention tokens from ``content``."""
    tokens = [f"<@{client.user.id}>", f"<@!{client.user.id}>"] if client.user else []
    if "<@&" in content:
        tokens += [f"<@&{role_id}>" for role_id in _self_role_ids(client, message)]
    for token in tokens:
        content = content.replace(token, "").strip()
    return content


def empty_turn_text(message: Any, *, bare_mention: bool, owner_routing: bool,
                    owned_threads: Any, client: Any) -> str | None:
    """Keep a bare mention only when it invites the bot into a foreign thread."""
    if not bare_mention:
        return "(The user sent a message with no text content)"
    if (discord is not None and isinstance(message.channel, discord.Thread) and owner_routing
            and not owns_thread(message.channel, owned_threads, client)):
        return "(The user explicitly mentioned you to join this thread)"
    return None
