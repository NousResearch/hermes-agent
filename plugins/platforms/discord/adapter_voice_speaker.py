"""Who an unmapped voice SSRC belongs to when Discord has not sent SPEAKING for it."""
from __future__ import annotations

from typing import Any


def sole_allowed_speaker(voice_client: Any, allowed_user_ids: set) -> int:
    """User ID of the only other participant in the bot's voice channel, or 0.

    Only that participant can be the source: exactly one ID besides this bot in
    ``voice_states`` (every connected user) and the same one in ``members``
    (which omits users without a cached Member), not a bot (another bot is an
    audio source too), and listed in *allowed_user_ids* when that is set.
    """
    try:
        channel = voice_client.channel
        bot_id = voice_client.user.id if voice_client.user else 0
        present = [int(uid) for uid in channel.voice_states if int(uid) != bot_id]
        members = [m for m in channel.members if m.id != bot_id]
    except (AttributeError, TypeError, ValueError, RuntimeError):  # no channel yet, or a roster mid-update
        return 0
    if len(present) != 1 or [m.id for m in members] != present:
        return 0
    member = members[0]
    if getattr(member, "bot", False) or (allowed_user_ids and str(member.id) not in allowed_user_ids):
        return 0
    return member.id
