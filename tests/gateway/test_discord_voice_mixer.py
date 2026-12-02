"""Tests for the Discord continuous voice mixer (ambient + ducked speech)
and the verbal-ack-before-tool-calls hook.

The mixer (plugins/platforms/discord/voice_mixer.py) is pure-PCM and has no
discord.py dependency, so its core is tested directly.  The adapter
integration (install on join, play routing, ack) is tested with the standard
``object.__new__(DiscordAdapter)`` helper used elsewhere in the voice suite.
"""

import os
import sys
from unittest.mock import MagicMock, patch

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

        # The returned clip handle reports finished after one observation so the
        # wait loop exits promptly.
        class _Clip:
            def __init__(self):
                self._polls = 0

            @property
            def finished(self):
                self._polls += 1
                return self._polls > 1

        class _Mixer:
            def __init__(self):
                self.play_speech = MagicMock(return_value=_Clip())
                self.cancel = MagicMock()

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



# =====================================================================
# Mixer lifecycle hardening: closed-mixer leak, queue caps, per-clip cancel
# =====================================================================

class TestMixerLifecycleHardening:

    def test_play_speech_rejected_after_cleanup(self):
        mx = vm.VoiceMixer()
        loud = np.full(vm.SAMPLES_PER_FRAME * vm.CHANNELS, 1000, dtype=np.int16).tobytes()
        assert mx.play_speech(loud) is not None   # accepted while live
        mx.cleanup()
        assert mx.play_speech(loud) is None       # closed mixer must reject
        mx.set_ambient(loud)                      # no-op, must not resurrect
        for _ in range(3):
            assert mx.read() == vm.SILENCE_FRAME

    def test_cleanup_releases_queued_pcm(self):
        mx = vm.VoiceMixer()
        clips = [mx.play_speech(b"\x01" * (vm.FRAME_SIZE * 4)) for _ in range(3)]
        mx.cleanup()
        assert mx._speech == [] and mx._queued_bytes == 0
        assert all(c.nbytes == 0 and c._pcm == b"" for c in clips)

    def test_queue_cap_drops_oldest(self):
        mx = vm.VoiceMixer(max_speech_children=3)
        loud = np.full(vm.SAMPLES_PER_FRAME * vm.CHANNELS, 1000, dtype=np.int16).tobytes()
        first = mx.play_speech(loud)
        for _ in range(4):
            mx.play_speech(loud)
        # Only the newest 3 survive; the oldest are discarded with memory freed.
        assert len(mx._speech) == 3
        assert first.finished and first.nbytes == 0
        assert mx._queued_bytes == sum(c.nbytes for c in mx._speech)

    def test_byte_budget_evicts_until_fits(self):
        mx = vm.VoiceMixer(max_speech_children=100, max_speech_bytes=vm.FRAME_SIZE * 3)
        pcm = b"\x01" * (vm.FRAME_SIZE * 2)
        c1 = mx.play_speech(pcm)
        assert len(mx._speech) == 1
        c2 = mx.play_speech(pcm)
        assert len(mx._speech) == 1 and c1.finished and c1.nbytes == 0
        assert mx._queued_bytes == c2.nbytes

    def test_cancel_removes_only_that_clip(self):
        mx = vm.VoiceMixer()
        loud = np.full(vm.SAMPLES_PER_FRAME * vm.CHANNELS, 1000, dtype=np.int16).tobytes()
        first = mx.play_speech(loud)
        mx.play_speech(b"\x00" * vm.FRAME_SIZE)   # one quiet-frame sibling
        assert mx.cancel(first) is True
        assert mx.cancel(first) is False            # idempotent
        assert mx.speech_active                     # the sibling stays queued
        frames = [mx.read() for _ in range(2)]      # 1: quiet frame plays, 2: drained
        assert frames[0] == vm.SILENCE_FRAME and frames[1] == vm.SILENCE_FRAME
        assert mx.speech_active is False            # quiet sibling drained -> duck release

    def test_stop_speech_discards_all_pcm(self):
        mx = vm.VoiceMixer()
        clips = [mx.play_speech(b"\x01" * (vm.FRAME_SIZE * 2)) for _ in range(2)]
        mx.stop_speech()
        assert mx._speech == [] and mx._queued_bytes == 0
        assert all(c.finished and c.nbytes == 0 for c in clips)


# =====================================================================
# VoiceReceiver capture bounds: utterance cap + idle-SSRC state eviction
# =====================================================================

class TestReceiverCaptureBounds:

    def _receiver(self):
        from plugins.platforms.discord.adapter import VoiceReceiver
        return VoiceReceiver(MagicMock(), set())

    def test_overlong_utterance_flushes_at_cap(self):
        import time as _time
        rc = self._receiver()
        rc.MAX_UTTERANCE_SECONDS = 1.0              # shrink the cap for a fast test
        rc.map_ssrc(123, 42)
        rc._buffers[123] = bytearray(int(192000 * 1.5))   # 1.5 s of audio
        rc._last_packet_time[123] = _time.monotonic()    # NO silence yet
        completed = rc.check_silence()
        assert [uid for uid, _ in completed] == [42]
        assert len(completed[0][1]) == int(192000 * 1.5)
        assert not rc._buffers.get(123)

    def test_short_utterance_without_silence_is_not_flushed(self):
        import time as _time
        rc = self._receiver()
        rc.map_ssrc(123, 42)
        rc._buffers[123] = bytearray(int(192000 * 0.8))  # below MIN_SPEECH + silence
        rc._last_packet_time[123] = _time.monotonic()
        assert rc.check_silence() == []

    def test_idle_ssrc_state_is_evicted(self):
        import time as _time
        from plugins.platforms.discord.adapter import VoiceReceiver
        rc = self._receiver()
        now = _time.monotonic()
        rc.map_ssrc(9, 5)
        rc._decoders[9] = object()
        rc._last_seen[9] = now - (VoiceReceiver._SSRC_IDLE_EVICT_S + 1)
        rc.map_ssrc(7, 6)                          # active user must stay
        rc._decoders[7] = object()
        rc._last_seen[7] = now
        rc.check_silence()
        assert 9 not in rc._decoders and 9 not in rc._ssrc_to_user and 9 not in rc._last_seen
        assert 7 in rc._decoders and 7 in rc._ssrc_to_user and 7 in rc._last_seen


# =====================================================================
# Mixer watchdog: revive a silently-dead stream, throttled
# =====================================================================

class TestMixerWatchdog:
    @pytest.mark.asyncio
    async def test_dead_stream_revived_then_throttled(self):
        adapter = _make_adapter()
        vc = MagicMock()
        vc.is_connected.return_value = True
        vc.is_playing.return_value = False
        adapter._voice_clients[111] = vc
        adapter._voice_mixers[111] = MagicMock()   # stale (closed) mixer entry
        installed = []

        async def _fake_install(guild_id, voice_client):
            installed.append(guild_id)
            adapter._voice_mixers[guild_id] = MagicMock()   # fresh mixer live again

        adapter._install_voice_mixer = _fake_install
        assert await adapter._maybe_revive_mixer(111) is True
        assert installed == [111]
        vc.is_playing.return_value = True
        assert await adapter._maybe_revive_mixer(111) is False   # healthy again
        vc.is_playing.return_value = False
        # A second death right away is throttled (no install spin).
        assert await adapter._maybe_revive_mixer(111) is False
        assert installed == [111]

    @pytest.mark.asyncio
    async def test_no_mixer_is_noop(self):
        adapter = _make_adapter()
        assert await adapter._maybe_revive_mixer(999) is False


# =====================================================================
# Adapter mixer path: per-clip timeout + closed-mixer fallback
# =====================================================================

class TestMixerPathTimeoutAndFallback:
    @pytest.mark.asyncio
    async def test_stuck_clip_times_out_and_is_cancelled_alone(self):
        adapter = _make_adapter()
        vc = MagicMock()
        vc.is_connected.return_value = True
        adapter._voice_clients[111] = vc

        class _NeverDone:
            finished = False

        clip = _NeverDone()
        mixer = MagicMock()
        mixer.play_speech.return_value = clip
        adapter._voice_mixers[111] = mixer
        adapter._reset_voice_timeout = MagicMock()
        # Short effective timeout: 1 s floor, no padding.
        adapter._playback_timeout_seconds = 1
        adapter.PLAYBACK_TIMEOUT_PADDING = 0

        fake_pcm = b"\x00" * vm.FRAME_SIZE
        with patch.object(vm, "decode_to_pcm", return_value=fake_pcm):
            ok = await adapter.play_in_voice_channel(111, "/tmp/x.mp3")
        assert ok is False                          # honest failure, not silent success
        mixer.cancel.assert_called_once_with(clip)  # only this clip dies
        mixer.stop_speech.assert_not_called()       # siblings untouched
        vc.play.assert_not_called()

    @pytest.mark.asyncio
    async def test_closed_mixer_falls_back_to_legacy(self):
        adapter = _make_adapter()
        vc = MagicMock()
        vc.is_connected.return_value = True
        vc.is_playing.return_value = False
        adapter._voice_clients[111] = vc
        mixer = MagicMock()
        mixer.play_speech.return_value = None       # stream closed -> rejected
        adapter._voice_mixers[111] = mixer
        adapter._reset_voice_timeout = MagicMock()
        adapter._playback_timeout_seconds = 1
        adapter.PLAYBACK_TIMEOUT_PADDING = 0

        fake_pcm = b"\x00" * vm.FRAME_SIZE
        with patch.object(vm, "decode_to_pcm", return_value=fake_pcm), \
             patch("discord.FFmpegPCMAudio"), patch("discord.PCMVolumeTransformer"):
            ok = await adapter.play_in_voice_channel(111, "/tmp/x.mp3")
        assert ok is True
        vc.play.assert_called_once()                # legacy one-shot took over
