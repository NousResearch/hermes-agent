"""Grok Voice in Discord voice channels: one live session per guild, owned by the adapter.

With ``voice.grok_live.discord: true``, ``/voice join`` starts a ``GrokVoiceSession``
(``speech.voice.grok_live_client``) whose microphone is the channel's mixed receive stream and whose
speaker is the guild's voice mixer. The voice converses in the channel; its hand-off tool calls go
to the gateway (``adapter._voice_function_call_callback``), which runs them as turns in the bound
text channel's session. In a crowded channel (2+ humans by default) a hand-off counts only when the
utterance that caused it started or ended with a wake name (``speech.voice.wake_gate``).

From Jaaneek's Discord realtime voice in #163685, moved out of ``adapter.py``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from typing import Any, Optional

from agent.i18n import t
from speech.voice.live_delegation import ASK_TOOL
from speech.voice.wake_gate import apply_wake_gate, default_wake_names, wake_gate_active

logger = logging.getLogger(__name__)

# How long a transcript's wake-name decision stays valid for the hand-off it caused.
WAKE_DECISION_TTL_S = 5.0
# How long a hand-off waits for its utterance's transcript before judging its own request text.
WAKE_DECISION_WAIT_S = 2.0
_NOT_ADDRESSED = {"status": "ignored", "note": "The user was not addressing you. Do not speak or hand off."}


def load_discord_config(voice_cfg: Any):
    """The surface config when Grok Voice is on for Discord voice channels, else None.

    Two overrides: ``full_duplex`` (the receive path never carries the bot's own audio, so there is
    no echo to gate and users can barge in naturally) and no idle pause (the channel inactivity
    timeout already disconnects idle calls; a silent disarm would look like a deaf bot).
    """
    from speech.voice.grok_live_client import load_surface_config

    cfg = load_surface_config(voice_cfg)
    return replace(cfg, full_duplex=True, idle_pause_seconds=0.0) if cfg.discord else None


class DiscordGrokVoice:
    """Per-guild Grok Voice sessions for one Discord adapter (one bot under multiplexing)."""

    def __init__(self, adapter: Any):
        self._adapter = adapter
        self._sessions: dict[int, Any] = {}
        self._mics: dict[int, Any] = {}
        self.last_speaker: dict[int, int] = {}  # guild -> user who contributed the most audio
        self.last_transcribed: dict[int, int] = {}  # guild -> speaker of the last accepted utterance
        self._wake_last: dict[int, tuple[bool, float]] = {}  # guild -> (accepted, when)
        self._pending_asks: dict[int, tuple[str, str, str]] = {}  # guild -> held (name, call_id, args)
        self._drain_errors: set[int] = set()  # once-per-guild latch: the listen loop ticks at 20 Hz

    def session(self, guild_id: int):
        session = self._sessions.get(guild_id)
        return session if session is not None and session.alive else None

    def has_session(self, guild_id: int) -> bool:
        return guild_id in self._sessions

    def start(self, guild_id: int, cfg) -> bool:
        """Start a session wired to this guild's call. Best-effort: a failure logs and returns
        False so the classic silence-detection + STT pipeline keeps working."""
        from plugins.platforms.discord.voice.grok_audio import DiscordMicBridge, MixerPlayoutSink
        from speech.voice.grok_live_client import GrokVoiceSession

        adapter = self._adapter
        try:
            loop = asyncio.get_running_loop()
            # A re-join after the VoiceClient dropped replaces the session; stop the old one first
            # or its threads, socket and callbacks keep running for this guild.
            if guild_id in self._sessions:
                self.stop(guild_id)

            def _mic_factory(on_frame):
                bridge = DiscordMicBridge(on_frame)
                self._mics[guild_id] = bridge
                return bridge

            session = GrokVoiceSession(
                cfg,
                on_transcript=lambda text: asyncio.run_coroutine_threadsafe(
                    self._on_transcript(guild_id, text), loop),
                on_speech_started=lambda: loop.call_soon_threadsafe(adapter._reset_voice_timeout, guild_id),
                on_state=lambda state, detail: self._on_state(guild_id, state, detail, loop),
                on_function_call=lambda name, call_id, args: self._gate_function_call(
                    guild_id, name, call_id, args, loop),
                mic_factory=_mic_factory,
                playout_sink_factory=lambda: MixerPlayoutSink(
                    lambda: adapter._voice_mixers.get(guild_id),
                    gain=float(adapter._voice_fx_cfg.get("speech_gain", 1.0))),
                require_local_audio=False,
            )
            self._sessions[guild_id] = session
            session.start()
            session.set_armed(True)
            logger.info("Grok Voice session started (guild=%d)", guild_id)
            return True
        except Exception:
            logger.warning("Grok Voice failed to start (guild=%d)", guild_id, exc_info=True)
            self.stop(guild_id)
            return False

    def stop(self, guild_id: int) -> None:
        """Tear down the guild's session (idempotent; joins threads, so keep it off the loop)."""
        session = self._sessions.pop(guild_id, None)
        self._mics.pop(guild_id, None)
        self.last_speaker.pop(guild_id, None)
        self.last_transcribed.pop(guild_id, None)
        self._wake_last.pop(guild_id, None)
        self._drain_errors.discard(guild_id)
        pending = self._pending_asks.pop(guild_id, None)
        if pending is not None:
            self._ignore(guild_id, pending[1])
        if session is not None:
            try:
                session.stop()
            except Exception:
                logger.debug("Grok Voice session stop failed", exc_info=True)

    def feed(self, guild_id: int, receiver: Any) -> None:
        """Drain the receiver's allowed speakers into the session's microphone."""
        bridge = self._mics.get(guild_id)
        if bridge is None:
            return
        adapter = self._adapter
        try:
            client = getattr(adapter, "_client", None)
            guild = client.get_guild(guild_id) if client is not None else None
            drained = [(user_id, pcm) for user_id, pcm in receiver.drain_pending()
                       if adapter._is_allowed_user(str(user_id), guild=guild, is_dm=False)]
            if not drained:
                return
            # One chunk per speaker for the same window; the bridge sums them. Attribution follows
            # whoever contributed the most audio this drain.
            self.last_speaker[guild_id] = max(drained, key=lambda item: len(item[1]))[0]
            bridge.feed([pcm for _, pcm in drained])
        except Exception:
            if guild_id not in self._drain_errors:
                self._drain_errors.add(guild_id)
                logger.warning("Grok Voice drain failed (guild=%d); keep listening", guild_id, exc_info=True)

    # -- callbacks from the session threads --------------------------------

    def _on_state(self, guild_id: int, state: str, detail: str, loop) -> None:
        if state != "dead":
            logger.info("Grok Voice %s (guild=%d) %s", state, guild_id, detail)
            return
        logger.warning("Grok Voice session died (guild=%d): %s; falling back to classic transcription",
                       guild_id, detail)
        asyncio.run_coroutine_threadsafe(self._post_line(guild_id, t("platform.discord.voice.realtime_lost")), loop)

    def _human_count(self, guild_id: int) -> int:
        """Humans in the bot's current call (bots, including this one, do not count)."""
        info = self._adapter.get_voice_channel_info(guild_id)
        return sum(1 for m in (info or {}).get("members") or [] if not m.get("is_bot"))

    def _policy(self, guild_id: int) -> str:
        session = self.session(guild_id)
        return session.config.require_wake_name if session is not None else "auto"

    def _wake_names(self, guild_id: int) -> list[str]:
        session = self.session(guild_id)
        extras = list(session.config.wake_names) if session is not None else []
        client = getattr(self._adapter, "_client", None)
        bot = client.user if client else None
        if bot is not None:
            extras.append(getattr(bot, "display_name", None) or getattr(bot, "name", None) or "")
        return default_wake_names(*extras)

    def _wake_gate(self, guild_id: int, text: str) -> bool:
        accepted, _rest = apply_wake_gate(text, policy=self._policy(guild_id),
                                          human_count=self._human_count(guild_id), names=self._wake_names(guild_id))
        return accepted

    def _ignore(self, guild_id: int, call_id: str) -> None:
        """Complete a hand-off the room was not addressing, without a spoken follow-up."""
        session = self._sessions.get(guild_id)
        if session is not None:
            session.send_function_output(call_id, _NOT_ADDRESSED, respond=False)
            session.cancel_response()

    def _fire(self, guild_id: int, name: str, call_id: str, args_json: str) -> None:
        callback = getattr(self._adapter, "_voice_function_call_callback", None)
        if callback is None:
            session = self._sessions.get(guild_id)
            if session is not None:
                session.send_function_output(call_id, {"error": "Hermes is not attached to this voice call."})
            return
        try:
            callback(guild_id, name, call_id, args_json)
        except Exception:
            logger.warning("Grok Voice hand-off dispatch failed", exc_info=True)

    def _gate_function_call(self, guild_id: int, name: str, call_id: str, args_json: str, loop) -> None:
        """Drop crowded-room hand-offs nobody addressed to the bot. Steer and cancel pass through;
        an ask waits briefly for its utterance's wake-name decision when that is not in yet."""
        if name != ASK_TOOL or not wake_gate_active(self._policy(guild_id), self._human_count(guild_id)):
            self._fire(guild_id, name, call_id, args_json)
            return
        last = self._wake_last.get(guild_id)
        if last is not None and time.monotonic() - last[1] <= WAKE_DECISION_TTL_S:
            if last[0]:
                self._fire(guild_id, name, call_id, args_json)
            else:
                self._ignore(guild_id, call_id)
            return
        previous = self._pending_asks.get(guild_id)
        if previous is not None:
            self._ignore(guild_id, previous[1])
        self._pending_asks[guild_id] = (name, call_id, args_json)

        def _timeout() -> None:
            held = self._pending_asks.pop(guild_id, None)
            if held is None:
                return
            # The transcript never arrived: judge the request text itself.
            try:
                args = json.loads(held[2] or "") or {}
            except (ValueError, TypeError):
                args = {}
            if self._wake_gate(guild_id, str(args.get("request") or "")):
                self._fire(guild_id, *held)
            else:
                self._ignore(guild_id, held[1])

        loop.call_soon_threadsafe(loop.call_later, WAKE_DECISION_WAIT_S, _timeout)

    async def _on_transcript(self, guild_id: int, transcript: str) -> None:
        """A finished utterance. The voice already heard it and answered or handed off; the
        transcript decides the wake-name gate and who a hand-off's turn is attributed to."""
        transcript = (transcript or "").strip()
        if not transcript:
            return
        accepted = self._wake_gate(guild_id, transcript)
        self._wake_last[guild_id] = (accepted, time.monotonic())
        pending = self._pending_asks.pop(guild_id, None)
        if not accepted:
            logger.info("Grok Voice ignored an utterance without a wake name (guild=%d, %d chars)",
                        guild_id, len(transcript))
            session = self.session(guild_id)
            if session is not None:
                session.cancel_response()
            if pending is not None:
                self._ignore(guild_id, pending[1])
            return
        user_id = self.last_speaker.get(guild_id) or 0
        if not user_id:
            try:
                user_id = int((self._adapter._voice_sources.get(guild_id) or {}).get("user_id") or 0)
            except (TypeError, ValueError):
                user_id = 0
        if user_id:
            self.last_transcribed[guild_id] = int(user_id)
        if pending is not None:
            self._fire(guild_id, *pending)

    async def _post_line(self, guild_id: int, text: str) -> None:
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


__all__ = ["DiscordGrokVoice", "load_discord_config"]
