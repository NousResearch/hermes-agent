"""VoiceReceiver speaker inference for SSRCs with no SPEAKING mapping yet.

After a bot rejoin Discord may not resend SPEAKING, so the receiver infers the
speaker when the voice channel holds exactly one other participant: a human
who is allowed. Every other case leaves the audio unattributed (and the SSRC
uncached) until SPEAKING maps it: more than one participant, another bot
(also an audio source), or a participant in ``voice_states`` that
``members`` does not list.
"""

import struct
import sys
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from plugins.platforms.discord.adapter import VoiceReceiver

BOT_ID = 9999


@pytest.fixture(autouse=True)
def _transport_decrypt(monkeypatch):
    """Route the receiver's in-function ``import nacl.secret`` to a pass-through Aead."""
    secret = types.ModuleType("nacl.secret")
    secret.Aead = lambda key: SimpleNamespace(decrypt=lambda data, aad, nonce: b"\xf8\xff\xfe")
    nacl = types.ModuleType("nacl")
    nacl.secret = secret
    monkeypatch.setitem(sys.modules, "nacl", nacl)
    monkeypatch.setitem(sys.modules, "nacl.secret", secret)


def _member(uid, bot=False):
    return SimpleNamespace(id=uid, bot=bot)


def _receiver(members, allowed=None, voice_states=None):
    conn = SimpleNamespace(
        secret_key=bytes(32), dave_session=None, dave_protocol_version=0,
        dave_downgraded=False, dave_pending_transitions={}, ssrc=BOT_ID,
        hook=None, ws=None,
        add_socket_listener=lambda cb: None, remove_socket_listener=lambda cb: None,
    )
    if voice_states is None:
        voice_states = [m.id for m in members]
    channel = SimpleNamespace(
        members=list(members), voice_states={uid: SimpleNamespace() for uid in voice_states}
    )
    vc = SimpleNamespace(_connection=conn, channel=channel, user=SimpleNamespace(id=BOT_ID))
    receiver = VoiceReceiver(vc, allowed_user_ids=allowed)
    receiver.start()
    return receiver


def _capture(receiver, ssrc, age_s=3.0):
    """One RTP packet through _on_packet decoding to one second of PCM, then silent for age_s."""
    decoder = MagicMock()
    decoder.decode.return_value = bytes(192000)
    receiver._decoders[ssrc] = decoder
    packet = struct.pack(">BBHII", 0x80, 0x78, 1, 960, ssrc) + bytes(20) + b"\x00\x00\x00\x01"
    receiver._on_packet(packet)
    receiver._last_packet_time[ssrc] = time.monotonic() - age_s


def _speakers(utterances):
    return [uid for uid, _ in utterances]


def test_unmapped_audio_not_attributed_when_another_human_is_present():
    members = [_member(BOT_ID, bot=True), _member(42), _member(77)]
    receiver = _receiver(members, allowed={"42"})

    _capture(receiver, 100)
    assert receiver.check_silence() == []
    _capture(receiver, 100, age_s=0.0)
    assert receiver.flush_pending() == []
    assert 100 not in receiver._ssrc_to_user

    # SPEAKING arrives: later audio goes to the real speaker.
    receiver.map_ssrc(100, 77)
    _capture(receiver, 100)
    assert _speakers(receiver.check_silence()) == [77]


def test_sole_allowed_human_is_inferred():
    receiver = _receiver([_member(BOT_ID, bot=True), _member(42)], allowed={"42"})

    _capture(receiver, 100)
    assert _speakers(receiver.check_silence()) == [42]
    _capture(receiver, 100)
    assert _speakers(receiver.check_silence()) == [42]


def test_sole_human_not_on_allowlist_is_not_inferred():
    receiver = _receiver([_member(BOT_ID, bot=True), _member(77)], allowed={"42"})

    _capture(receiver, 100)
    assert receiver.check_silence() == []
    assert 100 not in receiver._ssrc_to_user


def test_sole_human_inferred_when_no_allowlist_is_set():
    receiver = _receiver([_member(BOT_ID, bot=True), _member(77)])

    _capture(receiver, 100)
    assert _speakers(receiver.check_silence()) == [77]


@pytest.mark.parametrize("allowed", [{"42"}, None])
def test_another_bot_in_the_channel_blocks_inference(allowed):
    members = [_member(BOT_ID, bot=True), _member(5555, bot=True), _member(42)]
    receiver = _receiver(members, allowed=allowed)

    _capture(receiver, 100)
    assert receiver.check_silence() == []
    _capture(receiver, 100, age_s=0.0)
    assert receiver.flush_pending() == []
    assert 100 not in receiver._ssrc_to_user


@pytest.mark.parametrize("allowed", [{"5555"}, None])
def test_another_bot_alone_with_hermes_is_not_inferred(allowed):
    receiver = _receiver([_member(BOT_ID, bot=True), _member(5555, bot=True)], allowed=allowed)

    _capture(receiver, 100)
    assert receiver.check_silence() == []
    assert 100 not in receiver._ssrc_to_user


def test_participant_without_a_cached_member_blocks_inference():
    # voice_states lists 42 and 77; the member cache only has 42.
    receiver = _receiver(
        [_member(BOT_ID, bot=True), _member(42)], allowed={"42"},
        voice_states=[BOT_ID, 42, 77],
    )

    _capture(receiver, 100)
    assert receiver.check_silence() == []
    _capture(receiver, 100, age_s=0.0)
    assert receiver.flush_pending() == []
    assert 100 not in receiver._ssrc_to_user
