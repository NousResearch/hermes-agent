"""VoiceReceiver speaker inference for SSRCs with no SPEAKING mapping yet.

After a bot rejoin Discord may not resend SPEAKING, so the receiver infers the
speaker of each packet on arrival when the voice channel holds exactly one other
participant: a human who is allowed. A buffer is attributed by inference only
when every packet in it named the same user, and an inferred speaker is never
stored as an SSRC mapping. Every other case leaves the audio unattributed until
SPEAKING maps it: more than one participant, another bot (also an audio source),
a participant in ``voice_states`` that ``members`` does not list, or a roster
that only became unambiguous after the audio began.
"""

import struct
import sys
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from plugins.platforms.discord.voice.receiver import VoiceReceiver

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


def _set_roster(receiver, members):
    receiver._vc.channel.members = list(members)
    receiver._vc.channel.voice_states = {m.id: SimpleNamespace() for m in members}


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


@pytest.mark.parametrize("drain", ["check_silence", "flush_pending"])
def test_roster_that_settles_after_capture_does_not_claim_the_audio(drain):
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, alice, bob], allowed={"42"})

    _capture(receiver, 100, age_s=3.0 if drain == "check_silence" else 0.0)
    _set_roster(receiver, [bot, alice])  # bob leaves before the buffer drains
    assert getattr(receiver, drain)() == []
    assert 100 not in receiver._ssrc_to_user

    # The next utterance starts with alice alone, so it is hers.
    _capture(receiver, 100)
    assert _speakers(receiver.check_silence()) == [42]


def test_audio_goes_to_whoever_was_alone_when_it_arrived_not_to_the_drain_time_roster():
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, bob])

    _capture(receiver, 100)
    _set_roster(receiver, [bot, alice])  # bob leaves, alice joins before the drain
    assert _speakers(receiver.check_silence()) == [77]
    assert 100 not in receiver._ssrc_to_user


def _enable_dave(receiver, monkeypatch):
    """A DAVE session at protocol 0 (plaintext passes through) whose decrypt returns the frame."""
    davey = types.ModuleType("davey")
    davey.MediaType = SimpleNamespace(audio="audio")
    monkeypatch.setitem(sys.modules, "davey", davey)
    receiver._vc._connection.dave_session = SimpleNamespace(decrypt=lambda uid, kind, data: data)
    receiver.refresh_credentials("test")


@pytest.mark.parametrize("drain", ["check_silence", "flush_pending"])
@pytest.mark.parametrize("dave_from_start", [True, False], ids=["roster-ambiguous", "other-speaker"])
def test_packet_time_inference_does_not_claim_audio_already_pending(monkeypatch, drain, dave_from_start):
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    # Pending audio began with alice and bob both present, or (before DAVE) with bob alone.
    receiver = _receiver([bot, alice, bob] if dave_from_start else [bot, bob])
    if dave_from_start:
        _enable_dave(receiver, monkeypatch)
    _capture(receiver, 100, age_s=0.0)
    assert 100 not in receiver._ssrc_to_user

    _set_roster(receiver, [bot, alice])  # bob leaves; alice is now the only participant
    _enable_dave(receiver, monkeypatch)
    _capture(receiver, 100, age_s=3.0 if drain == "check_silence" else 0.0)

    # The buffer mixes audio from before and after bob left, so none of it is attributed.
    assert getattr(receiver, drain)() == []
    assert not receiver._capture_speaker
    assert 100 not in receiver._ssrc_to_user


@pytest.mark.parametrize("drain", ["check_silence", "flush_pending"])
@pytest.mark.parametrize("dave", [True, False], ids=["dave", "no-dave"])
def test_roster_that_settles_while_a_packet_decodes_does_not_claim_it(monkeypatch, drain, dave):
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, alice, bob], allowed={"42"})
    if dave:
        _enable_dave(receiver, monkeypatch)

    def decode(_data):
        _set_roster(receiver, [bot, alice])  # bob leaves while this packet is decoded
        return bytes(192000)

    receiver._decoders[100] = MagicMock()
    receiver._decoders[100].decode.side_effect = decode
    receiver._on_packet(struct.pack(">BBHII", 0x80, 0x78, 1, 960, 100) + bytes(24))
    receiver._last_packet_time[100] -= 3 if drain == "check_silence" else 0

    assert getattr(receiver, drain)() == []
    assert 100 not in receiver._ssrc_to_user


@pytest.mark.parametrize("drain", ["check_silence", "flush_pending"])
@pytest.mark.parametrize("dave", [True, False], ids=["dave", "no-dave"])
def test_audio_received_while_another_listener_was_present_is_not_inferred(monkeypatch, drain, dave):
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, alice])
    _capture(receiver, 100, age_s=0.0)  # alice alone: the buffer starts as hers
    assert 100 not in receiver._ssrc_to_user

    if dave:
        _enable_dave(receiver, monkeypatch)
    _set_roster(receiver, [bot, alice, bob])  # bob joins mid-utterance
    _capture(receiver, 100, age_s=0.0)
    _set_roster(receiver, [bot, alice])  # and leaves before the drain
    if dave:
        _capture(receiver, 100, age_s=0.0)  # a packet with alice alone again

    receiver._last_packet_time[100] -= 3 if drain == "check_silence" else 0
    # Part of the buffer arrived while bob was present, so none of it is attributed.
    assert getattr(receiver, drain)() == []


def test_inferred_speaker_is_not_reused_once_another_listener_joins():
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, alice])
    _capture(receiver, 100)
    assert _speakers(receiver.check_silence()) == [42]

    _set_roster(receiver, [bot, alice, bob])  # bob joins; the next utterance could be his
    _capture(receiver, 100)
    assert receiver.check_silence() == []
    assert 100 not in receiver._ssrc_to_user


@pytest.mark.parametrize("drain", ["check_silence", "flush_pending"])
@pytest.mark.parametrize("dave", [True, False], ids=["dave", "no-dave"])
def test_a_drain_while_a_packet_decodes_does_not_claim_that_packet(monkeypatch, drain, dave):
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, alice])
    if dave:
        _enable_dave(receiver, monkeypatch)
    _capture(receiver, 100)  # alice alone: her utterance, already silent
    _set_roster(receiver, [bot, alice, bob])  # bob joins before the next packet arrives
    drained_meanwhile = []

    def decode(_data):
        _set_roster(receiver, [bot, alice])  # bob leaves while the packet is decoded
        drained_meanwhile.extend(receiver.check_silence())  # the periodic drain runs now
        return bytes(192000)

    receiver._decoders[100].decode.side_effect = decode
    receiver._on_packet(struct.pack(">BBHII", 0x80, 0x78, 2, 1920, 100) + bytes(24))
    receiver._last_packet_time[100] -= 3 if drain == "check_silence" else 0

    assert _speakers(drained_meanwhile) == [42]
    assert getattr(receiver, drain)() == []  # the packet arrived while bob was present
    assert 100 not in receiver._ssrc_to_user


@pytest.mark.parametrize("drain", ["check_silence", "flush_pending"])
@pytest.mark.parametrize("dave", [True, False], ids=["dave", "no-dave"])
def test_roster_that_settles_during_transport_decrypt_does_not_claim_the_packet(monkeypatch, drain, dave):
    bot, alice, bob = _member(BOT_ID, bot=True), _member(42), _member(77)
    receiver = _receiver([bot, alice, bob], allowed={"42"})
    if dave:
        _enable_dave(receiver, monkeypatch)
    receiver._decoders[100] = SimpleNamespace(decode=lambda _data: bytes(192000))

    def transport_decrypt(_data, _aad, _nonce):
        _set_roster(receiver, [bot, alice])  # bob leaves while the packet is decrypted
        return b"\xf8\xff\xfe"

    monkeypatch.setattr(sys.modules["nacl.secret"], "Aead", lambda key: SimpleNamespace(decrypt=transport_decrypt))
    receiver._on_packet(struct.pack(">BBHII", 0x80, 0x78, 1, 960, 100) + bytes(24))
    receiver._last_packet_time[100] -= 3 if drain == "check_silence" else 0

    assert getattr(receiver, drain)() == []  # the packet arrived while bob was present
    assert 100 not in receiver._ssrc_to_user
