"""VoiceReceiver speaker inference for SSRCs with no SPEAKING mapping yet.

After a bot rejoin Discord may not resend SPEAKING, so the receiver infers the
speaker when the channel holds exactly one human who is allowed. With more than
one human present the speaker is unknown: the audio stays unattributed (and the
SSRC uncached) until SPEAKING maps it.
"""

import time
from types import SimpleNamespace

from plugins.platforms.discord.adapter import VoiceReceiver

BOT_ID = 9999


def _member(uid, bot=False):
    return SimpleNamespace(id=uid, bot=bot)


def _receiver(members, allowed=None):
    conn = SimpleNamespace(
        secret_key=bytes(32), dave_session=None, dave_protocol_version=0,
        dave_downgraded=False, dave_pending_transitions={}, ssrc=BOT_ID,
        hook=None, ws=None,
        add_socket_listener=lambda cb: None, remove_socket_listener=lambda cb: None,
    )
    vc = SimpleNamespace(
        _connection=conn,
        channel=SimpleNamespace(members=list(members)),
        user=SimpleNamespace(id=BOT_ID),
    )
    receiver = VoiceReceiver(vc, allowed_user_ids=allowed)
    receiver.start()
    return receiver


def _speech(receiver, ssrc, age_s=3.0):
    """One second of buffered PCM (48 kHz stereo 16-bit), silent for age_s."""
    receiver._buffers[ssrc] = bytearray(192000)
    receiver._last_packet_time[ssrc] = time.monotonic() - age_s


def _speakers(utterances):
    return [uid for uid, _ in utterances]


def test_unmapped_audio_not_attributed_when_another_human_is_present():
    members = [_member(BOT_ID, bot=True), _member(42), _member(77)]
    receiver = _receiver(members, allowed={"42"})

    _speech(receiver, 100)
    assert receiver.check_silence() == []
    _speech(receiver, 100, age_s=0.0)
    assert receiver.flush_pending() == []
    assert 100 not in receiver._ssrc_to_user

    # SPEAKING arrives: the audio goes to the real speaker.
    receiver.map_ssrc(100, 77)
    _speech(receiver, 100)
    assert _speakers(receiver.check_silence()) == [77]


def test_sole_allowed_human_is_inferred_alongside_bots():
    members = [_member(BOT_ID, bot=True), _member(5555, bot=True), _member(42)]
    receiver = _receiver(members, allowed={"42"})

    _speech(receiver, 100)
    assert _speakers(receiver.check_silence()) == [42]
    _speech(receiver, 100)
    assert _speakers(receiver.check_silence()) == [42]


def test_sole_human_not_on_allowlist_is_not_inferred():
    receiver = _receiver([_member(BOT_ID, bot=True), _member(77)], allowed={"42"})

    _speech(receiver, 100)
    assert receiver.check_silence() == []
    assert 100 not in receiver._ssrc_to_user


def test_sole_human_inferred_when_no_allowlist_is_set():
    receiver = _receiver([_member(BOT_ID, bot=True), _member(77)])

    _speech(receiver, 100)
    assert _speakers(receiver.check_silence()) == [77]
