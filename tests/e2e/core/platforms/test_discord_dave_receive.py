"""Voice receive with a DAVE session whose decryptor for a speaker is not ready yet.

The real ``davey`` session raises ``Failed to decrypt: NoDecryptorForUser`` for every frame
from a speaker it has no key for. Plain Opus from that speaker must still be heard, while a
DAVE protocol frame (ciphertext ending in the 0xFAFA magic marker) must never reach the Opus
decoder, where it would play as full-scale noise. Real PyNaCl transport crypto, real davey,
real libopus; ``tests/gateway`` cannot run this (the Discord extra is outside the unit lane).
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

discord = pytest.importorskip("discord")
davey = pytest.importorskip("davey")
nacl_secret = pytest.importorskip("nacl.secret")

from plugins.platforms.discord.voice.receiver import VoiceReceiver
from plugins.platforms.discord.adapter_opus import load_opus_codec

SSRC, SPEAKER, BOT = 100, 42, 9999
KEY = bytes(range(32))


def _receiver() -> VoiceReceiver:
    vc = MagicMock()
    vc._connection.secret_key = list(KEY)
    # A real session that has not finished its MLS handshake: no decryptor for anyone yet.
    vc._connection.dave_session = davey.DaveSession(1, BOT, 222)
    vc._connection.dave_protocol_version = 1
    vc._connection.ssrc = BOT
    vc._connection.hook = None
    vc.user = SimpleNamespace(id=BOT)
    vc.channel.members = []
    receiver = VoiceReceiver(vc)
    receiver.start()
    receiver.map_ssrc(SSRC, SPEAKER)
    return receiver


def _rtp(payload: bytes, seq: int) -> bytes:
    """An aead_xchacha20_poly1305_rtpsize packet, sealed the way Discord seals it."""
    header = struct.pack(">BBHII", 0x80, 0x78, seq, seq * 960, SSRC)
    counter = struct.pack(">I", seq)
    sealed = nacl_secret.Aead(KEY).encrypt(payload, header, counter + bytes(20)).ciphertext
    return header + sealed + counter


def _opus_tone() -> bytes:
    pcm = b"".join(struct.pack("<hh", s, s) for s in
                   (int(8000 * math.sin(2 * math.pi * 440 * i / 48000)) for i in range(960)))
    return discord.opus.Encoder().encode(pcm, 960)


@pytest.fixture(autouse=True)
def _opus():
    load_opus_codec()
    if not discord.opus.is_loaded():
        pytest.skip("libopus not available")


def test_plain_opus_from_a_speaker_without_a_dave_key_is_heard():
    receiver = _receiver()
    for seq in range(1, 4):
        receiver._on_packet(_rtp(_opus_tone(), seq))
    assert len(receiver._buffers.get(SSRC, b"")) > 0


def test_undecryptable_dave_protocol_frame_never_reaches_opus():
    receiver = _receiver()
    for seq in range(1, 4):
        receiver._on_packet(_rtp(bytes(range(1, 60)) + b"\xfa\xfa", seq))
    assert len(receiver._buffers.get(SSRC, b"")) == 0
