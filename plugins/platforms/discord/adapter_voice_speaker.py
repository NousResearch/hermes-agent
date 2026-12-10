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


def packet_speaker(receiver: Any, ssrc: int, infer: bool) -> int:
    """The roster decision for one packet on arrival, before decode (lock held): the mapped
    user, else packet-time inference when *infer* (DAVE, which needs a user to decrypt), else
    the sole allowed speaker without caching it. 0 means nobody."""
    uid = receiver._ssrc_to_user.get(ssrc, 0)
    if uid:
        return uid
    return infer_for_packet(receiver, ssrc) if infer else sole_allowed_speaker(receiver._vc, receiver._allowed_user_ids)


def note_capture_start(receiver: Any, ssrc: int, packet_uid: int) -> None:
    """Before an unmapped SSRC's buffer takes PCM, fold in *packet_uid*, the packet's
    arrival-time roster decision (never a fresh roster read, which may have changed during
    decode). The first packet records it; any later packet with a different decision sets the
    record to 0 for the rest of the buffer, so the drain attributes the buffer only if every
    packet in it named the same user and the roster still does."""
    if ssrc in receiver._ssrc_to_user:
        return
    if not receiver._buffers[ssrc]:
        receiver._capture_speaker[ssrc] = packet_uid
    elif receiver._capture_speaker.get(ssrc) != packet_uid:
        receiver._capture_speaker[ssrc] = 0


def infer_for_packet(receiver: Any, ssrc: int) -> int:
    """Infer the speaker for one incoming packet (lock held). When the inferred user differs
    from the capture-time answer for PCM already pending on the SSRC (someone else, or no one),
    that PCM is dropped in the same critical section that caches the mapping, so neither drain
    nor SPEAKING sees one without the other and the user is credited only from this packet on."""
    uid = receiver._infer_user_for_ssrc(ssrc)
    if uid and receiver._capture_speaker.get(ssrc, uid) != uid:
        receiver._buffers.pop(ssrc, None)
        receiver._last_packet_time.pop(ssrc, None)
        receiver._capture_speaker.pop(ssrc, None)
    return uid
