"""Message-less Discord handoff threads that stay visible to the channel.

discord.py's ``TextChannel.create_thread`` turns an omitted ``type`` into
``private_thread`` when no starter message is given, so handoff and continuable
cron threads came out bot-only (#95670). ``ForumChannel.create_thread`` has no
``type`` parameter (forum posts are always public) and gets none.
"""
from __future__ import annotations

from typing import Any


async def create_public_thread(parent: Any, is_forum: bool, **kwargs: Any) -> Any:
    """``parent.create_thread(**kwargs)``, requesting a public thread on text channels."""
    if not is_forum:
        import discord  # resolved per call: the adapter can lazy-install discord.py after import

        kwargs["type"] = discord.ChannelType.public_thread
    return await parent.create_thread(**kwargs)
