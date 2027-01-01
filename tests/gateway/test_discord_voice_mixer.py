"""Tests for the Discord continuous voice mixer (ambient + ducked speech)
and the verbal-ack-before-tool-calls hook.

The mixer (plugins/platforms/discord/voice_mixer.py) is pure-PCM and has no
discord.py dependency, so its core is tested directly.  The adapter
integration (install on join, play routing, ack) is tested with the standard
``object.__new__(DiscordAdapter)`` helper used elsewhere in the voice suite.
"""

import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# numpy ships only in the optional "audio-io" extra (not [all,dev]); the mixer
# math needs it, so skip this whole module when it isn't installed.
np = pytest.importorskip("numpy")

# voice_mixer lives inside the discord plugin package dir; import by path the
# same way the adapter does.
_DISCORD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "plugins", "platforms", "discord",
)
if _DISCORD_DIR not in sys.path:
    sys.path.insert(0, _DISCORD_DIR)

import voice_mixer as vm


# =====================================================================
# Pure mixer unit tests
# =====================================================================

class TestVoiceMixerCore:

    def test_empty_mixer_returns_silence_frames(self):
        mx = vm.VoiceMixer()
        for _ in range(5):
            frame = mx.read()
            assert len(frame) == vm.FRAME_SIZE
            assert frame == vm.SILENCE_FRAME

    def test_is_opus_false(self):
        # discord.py sends raw PCM when is_opus() is False.
        assert vm.VoiceMixer().is_opus() is False

    def test_ambient_loops_and_is_quiet(self):
        mx = vm.VoiceMixer(ambient_gain=0.2)
        amb = vm.synth_ambient_pcm(seconds=0.5)
        assert len(amb) % vm.FRAME_SIZE == 0  # frame-aligned for seamless loop
        mx.set_ambient(amb)
        peaks = [int(np.max(np.abs(np.frombuffer(mx.read(), dtype=np.int16))))
                 for _ in range(100)]  # 2s >> 0.5s loop
        # Produces audio after the fade-in and stays under the configured gain.
        assert any(p > 0 for p in peaks[10:])
        assert max(peaks) < int(32767 * 0.5)


# =====================================================================
# Adapter integration
# =====================================================================

def _make_adapter(fx_cfg=None):
    from plugins.platforms.discord.adapter import DiscordAdapter
    from gateway.config import Platform, PlatformConfig
    config = PlatformConfig(enabled=True, extra={})
    config.token = "fake-token"
    adapter = object.__new__(DiscordAdapter)
    adapter.platform = Platform.DISCORD
    adapter.config = config
    adapter._client = MagicMock()
    adapter._voice_clients = {}
    adapter._voice_locks = {}
    adapter._voice_text_channels = {}
    adapter._voice_sources = {}
    adapter._voice_timeout_tasks = {}
    adapter._voice_receivers = {}
    adapter._voice_listen_tasks = {}
    adapter._voice_mixers = {}
    adapter._ambient_pcm_cache = None
    adapter._voice_fx_cfg = fx_cfg if fx_cfg is not None else {
        "enabled": True, "ambient_enabled": True, "ambient_path": "",
        "ambient_gain": 0.18, "duck_gain": 0.06, "speech_gain": 1.0,
        "ack_enabled": True, "ack_phrases": ["One moment."],
    }
    return adapter




class TestPlayInVoiceChannelMixerPath:
    @pytest.mark.asyncio
    async def test_routes_through_mixer_when_present(self):
        adapter = _make_adapter()
        vc = MagicMock()
        vc.is_connected.return_value = True
        adapter._voice_clients[111] = vc

        # speech_active returns True once (so play_speech is observed) then
        # False so the wait loop exits promptly.
        class _Mixer:
            def __init__(self):
                self._polls = 0
                self.play_speech = MagicMock()

            @property
            def speech_active(self):
                self._polls += 1
                return self._polls <= 1

        mixer = _Mixer()
        adapter._voice_mixers[111] = mixer
        adapter._reset_voice_timeout = MagicMock()

        fake_pcm = b"\x00" * vm.FRAME_SIZE
        with patch.object(vm, "decode_to_pcm", return_value=fake_pcm):
            ok = await adapter.play_in_voice_channel(111, "/tmp/x.mp3")
        assert ok is True
        mixer.play_speech.assert_called_once()
        adapter._reset_voice_timeout.assert_called_once_with(111)
        # Legacy path must NOT have been used.
        vc.play.assert_not_called()

    @pytest.mark.asyncio
    async def test_mixer_path_pauses_receiver_while_speaking(self):
        # Echo prevention: the receiver must be paused before play_speech and
        # resumed once the speech drains, mirroring the legacy one-shot path.
        adapter = _make_adapter()
        vc = MagicMock()
        vc.is_connected.return_value = True
        adapter._voice_clients[111] = vc
        adapter._reset_voice_timeout = MagicMock()
        adapter._playback_timeout_for_audio = AsyncMock(return_value=5.0)

        receiver = MagicMock()
        adapter._voice_receivers[111] = receiver

        class _Mixer:
            def __init__(self):
                self._polls = 0
                self.play_speech = MagicMock()

            @property
            def speech_active(self):
                self._polls += 1
                return self._polls <= 1

        mixer = _Mixer()
        adapter._voice_mixers[111] = mixer

        order = []
        receiver.pause.side_effect = lambda: order.append("pause")
        mixer.play_speech.side_effect = lambda *a, **k: order.append("play_speech")
        receiver.resume.side_effect = lambda: order.append("resume")

        fake_pcm = b"\x00" * vm.FRAME_SIZE
        with patch.object(vm, "decode_to_pcm", return_value=fake_pcm):
            assert await adapter.play_in_voice_channel(111, "x.mp3") is True

        assert order == ["pause", "play_speech", "resume"]
        vc.play.assert_not_called()

    @pytest.mark.asyncio
    async def test_mixer_path_resumes_receiver_after_playback_timeout(self):
        # The drain loop can time out and break; resume must still happen.
        adapter = _make_adapter()
        vc = MagicMock()
        vc.is_connected.return_value = True
        adapter._voice_clients[111] = vc
        adapter._reset_voice_timeout = MagicMock()
        adapter._playback_timeout_for_audio = AsyncMock(return_value=0.0)

        receiver = MagicMock()
        adapter._voice_receivers[111] = receiver

        class _StuckMixer:
            speech_active = True
            stop_speech = MagicMock()
            play_speech = MagicMock()

        mixer = _StuckMixer()
        adapter._voice_mixers[111] = mixer

        fake_pcm = b"\x00" * vm.FRAME_SIZE
        with patch.object(vm, "decode_to_pcm", return_value=fake_pcm):
            assert await adapter.play_in_voice_channel(111, "x.mp3") is True

        receiver.pause.assert_called_once()
        receiver.resume.assert_called_once()
        mixer.stop_speech.assert_called_once()


class TestLeadSilence:
    """Warm-up lead silence prepended to speech so the first word isn't clipped
    (issue #66827)."""

    def test_bytes_empty_when_unset(self):
        adapter = _make_adapter()  # default cfg has no lead_silence_ms
        assert adapter._lead_silence_bytes() == b""


    def test_bytes_length_matches_ms(self):
        adapter = _make_adapter({"lead_silence_ms": 200})
        lead = adapter._lead_silence_bytes()
        assert lead == b"\x00" * (vm.BYTES_PER_MS * 200)
        assert len(lead) == 200 * 192  # 48kHz stereo s16 -> 192 bytes/ms


class TestPlayAckInVoice:
    @pytest.mark.asyncio
    async def test_noop_when_ack_disabled(self):
        adapter = _make_adapter({"ack_enabled": False})
        adapter._voice_mixers[111] = MagicMock()
        assert await adapter.play_ack_in_voice(111) is False



    @pytest.mark.asyncio
    async def test_ack_pauses_receiver_until_its_speech_drains(self, tmp_path):
        """An ack is bot speech too: the receiver must not hear it and start another turn."""
        adapter = _make_adapter()
        adapter._reset_voice_timeout = MagicMock()
        adapter._playback_timeout_for_audio = AsyncMock(return_value=5.0)
        receiver = MagicMock()
        adapter._voice_receivers[111] = receiver
        order = []

        class _Mixer:
            def __init__(self):
                self._polls = 0

            def play_speech(self, *a, **k):
                order.append("play_speech")

            @property
            def speech_active(self):
                self._polls += 1
                order.append("poll")
                return self._polls <= 1

        adapter._voice_mixers[111] = _Mixer()
        receiver.pause.side_effect = lambda: order.append("pause")
        receiver.resume.side_effect = lambda: order.append("resume")

        def _fake_tts(text, output_path):
            with open(output_path, "wb") as fh:
                fh.write(b"mp3")
            return json.dumps({"success": True, "file_path": output_path})

        with patch("tools.tts_tool.text_to_speech_tool", _fake_tts), \
                patch.object(vm, "decode_to_pcm", return_value=b"\x00" * vm.FRAME_SIZE), \
                patch("tempfile.gettempdir", return_value=str(tmp_path)):
            assert await adapter.play_ack_in_voice(111) is True

        assert order == ["pause", "play_speech", "poll", "poll", "resume"]

