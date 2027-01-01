"""The Discord side of a Grok Voice call (``gateway/voice_realtime/calls.py`` owns the session).

The gateway injects ``GrokVoiceCalls`` into the adapter as ``_voice_live_calls`` and drives it
through this transport: the channel's mixed receive stream as the voice's microphone, the guild's
voice mixer as its speaker, the call roster for the wake-name gate, and the bound text channel for
status lines. No voice-engine import here: the plugin only moves audio and answers questions about
the call.

From Jaaneek's Discord realtime voice in #163685, moved out of ``adapter.py``.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the audio bridges pull in discord.py; the adapter imports this module at top
    from plugins.platforms.discord.voice.grok_audio import DiscordMicBridge, MixerPlayoutSink

logger = logging.getLogger(__name__)


class DiscordVoiceCallTransport:
    """Audio in/out and call facts for one Discord adapter's Grok Voice calls."""

    def __init__(self, adapter: Any):
        self._adapter = adapter
        self._mics: dict[int, DiscordMicBridge] = {}
        self.last_speaker: dict[int, int] = {}  # guild -> user who contributed the most audio
        # guild -> {user: bytes} since the current utterance started (fed on the loop, read on the
        # session thread at speech_stopped).
        self._utterance_audio: dict[int, dict[int, int]] = {}
        self._audio_lock = threading.Lock()
        self._drain_errors: set[int] = set()  # once-per-guild latch: the listen loop ticks at 20 Hz

    def open_mic(self, guild_id: int, on_frame) -> DiscordMicBridge:
        from plugins.platforms.discord.voice.grok_audio import DiscordMicBridge

        bridge = DiscordMicBridge(on_frame)
        self._mics[guild_id] = bridge
        return bridge

    def open_speaker(self, guild_id: int) -> MixerPlayoutSink:
        from plugins.platforms.discord.voice.grok_audio import MixerPlayoutSink

        adapter = self._adapter
        return MixerPlayoutSink(lambda: adapter._voice_mixers.get(guild_id),
                                gain=float(adapter._voice_fx_cfg.get("speech_gain", 1.0)))

    def forget(self, guild_id: int) -> None:
        self._mics.pop(guild_id, None)
        self.last_speaker.pop(guild_id, None)
        with self._audio_lock:
            self._utterance_audio.pop(guild_id, None)
        self._drain_errors.discard(guild_id)

    def feed(self, guild_id: int, receiver: Any) -> None:
        """Drain the receiver's allowed speakers into the session's microphone."""
        bridge = self._mics.get(guild_id)
        if bridge is None:
            return
        adapter = self._adapter
        try:
            client = getattr(adapter, "_client", None)
            guild = client.get_guild(guild_id) if client is not None else None
            allow_speaker = getattr(adapter, "_is_allowed_voice_speaker", None)
            if callable(allow_speaker):
                drained = [(user_id, pcm) for user_id, pcm in receiver.drain_pending()
                           if allow_speaker(user_id, guild=guild)]
            else:
                drained = [(user_id, pcm) for user_id, pcm in receiver.drain_pending()
                           if adapter._is_allowed_user(str(user_id), guild=guild, is_dm=False)]
            if not drained:
                return
            # One chunk per speaker for the same window; the bridge sums them. Attribution follows
            # whoever contributed the most audio this drain.
            self.last_speaker[guild_id] = max(drained, key=lambda item: len(item[1]))[0]
            with self._audio_lock:
                counts = self._utterance_audio.setdefault(guild_id, {})
                for user_id, pcm in drained:
                    counts[user_id] = counts.get(user_id, 0) + len(pcm)
            bridge.feed([pcm for _, pcm in drained])
        except Exception:
            if guild_id not in self._drain_errors:
                self._drain_errors.add(guild_id)
                logger.warning("Grok Voice drain failed (guild=%d); keep listening", guild_id, exc_info=True)

    def utterance_started(self, guild_id: int) -> None:
        with self._audio_lock:
            self._utterance_audio[guild_id] = {}

    def utterance_speaker(self, guild_id: int) -> int:
        """Who spoke most since the current utterance started, else the latest speaker."""
        with self._audio_lock:
            counts = dict(self._utterance_audio.get(guild_id) or {})
        return max(counts, key=lambda user: counts[user]) if counts else self.speaker_id(guild_id)

    def speaker_id(self, guild_id: int) -> int:
        """The latest speaker, else whoever ran ``/voice join``."""
        user_id = self.last_speaker.get(guild_id) or 0
        if user_id:
            return int(user_id)
        try:
            return int((self._adapter._voice_sources.get(guild_id) or {}).get("user_id") or 0)
        except (TypeError, ValueError):
            return 0

    def human_count(self, guild_id: int) -> int:
        """Humans in the bot's current call (bots, including this one, do not count)."""
        info = self._adapter.get_voice_channel_info(guild_id)
        return sum(1 for m in (info or {}).get("members") or [] if not m.get("is_bot"))

    def bot_name(self) -> str:
        client = getattr(self._adapter, "_client", None)
        bot = client.user if client else None
        return (getattr(bot, "display_name", None) or getattr(bot, "name", None) or "") if bot else ""

    def touch(self, guild_id: int) -> None:
        self._adapter._reset_voice_timeout(guild_id)

    async def post_line(self, guild_id: int, text: str) -> None:
        """Best-effort post to the guild's bound text channel."""
        adapter = self._adapter
        channel_id = adapter._voice_text_channels.get(guild_id)
        client = getattr(adapter, "_client", None)
        if not channel_id or client is None:
            return
        try:
            channel = client.get_channel(channel_id)
            if channel:
                await channel.send(text.replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")[:2000])
        except Exception:
            logger.debug("Grok Voice line post failed", exc_info=True)


__all__ = ["DiscordVoiceCallTransport"]
