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


def note_capture_start(receiver: Any, ssrc: int) -> None:
    """Before an unmapped SSRC's buffer takes its first PCM, record who the roster names then;
    the drain attributes that buffer only if the roster still names the same user."""
    if not receiver._buffers[ssrc] and ssrc not in receiver._ssrc_to_user:
        receiver._capture_speaker[ssrc] = sole_allowed_speaker(receiver._vc, receiver._allowed_user_ids)


def infer_for_packet(receiver: Any, ssrc: int) -> int:
    """Infer the speaker for one incoming packet (lock held). PCM already pending for the SSRC
    whose capture-time answer names someone else (or no one) is dropped before the mapping is
    cached, so the inferred user is credited only with audio from this packet on."""
    uid = receiver._infer_user_for_ssrc(ssrc)
    if uid and receiver._capture_speaker.get(ssrc, uid) != uid:
        receiver._buffers.pop(ssrc, None)
        receiver._last_packet_time.pop(ssrc, None)
        receiver._capture_speaker.pop(ssrc, None)
    return uid
