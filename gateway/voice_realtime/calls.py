"""Grok Voice calls in a platform's voice channels: one live session per guild, per adapter.

The gateway injects a ``GrokVoiceCalls`` into each adapter that offers a ``voice_call_transport``
(``_bind_voice_input_callback``), so the platform plugin never imports the voice engine. The
transport is the platform's side of the call (Discord: ``plugins/platforms/discord/voice/
grok_voice.py``) and provides:

- ``open_mic(guild_id, on_frame)``: a microphone (``close()``) the adapter feeds with the channel's
  mixed receive stream; ``open_speaker(guild_id)``: a playout sink on the guild's mixer.
- ``utterance_started(guild_id)`` / ``utterance_speaker(guild_id)``: reset, then read, who spoke
  most in the current utterance (read at its speech_stopped: a hand-off is credited to the person
  whose utterance caused it); ``speaker_id(guild_id)``: the latest speaker (else whoever joined).
- ``human_count(guild_id)``, ``bot_name()``, ``touch(guild_id)`` (reset the inactivity timeout,
  on the loop), ``post_line(guild_id, text)`` (coroutine: the bound text channel), ``forget(guild_id)``.

With ``voice.grok_live.discord: true`` the adapter's ``/voice join`` starts a ``GrokVoiceSession``
on it. The voice converses in the channel; its hand-off tool calls go to the gateway, which runs
them as turns in the bound text channel's session (``mixin.py``). In a crowded channel (2+ humans
by default) a hand-off counts only when the utterance that caused it started or ended with a wake
name (``speech.voice.wake_gate``).

From Jaaneek's Discord realtime voice in #163685.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from typing import Any, Callable, Optional

from agent.i18n import t
from hermes_cli.config import load_config_readonly
from speech.voice.grok_live_client import GrokVoiceSession, GrokVoiceSurfaceConfig, load_surface_config
from speech.voice.live_delegation import ASK_TOOL
from speech.voice.wake_gate import apply_wake_gate, default_wake_names, wake_gate_active

logger = logging.getLogger(__name__)

# How long a transcript's wake-name decision stays valid for the hand-off it caused.
WAKE_DECISION_TTL_S = 5.0
# How long a hand-off waits for its utterance's transcript before judging its own request text.
WAKE_DECISION_WAIT_S = 2.0
_NOT_ADDRESSED = {"status": "ignored", "note": "The user was not addressing you. Do not speak or hand off."}

FunctionCallSink = Callable[[int, str, str, str], None]


def voice_channel_config(voice_cfg: Any) -> Optional[GrokVoiceSurfaceConfig]:
    """The surface config when Grok Voice is on for voice channels, else None.

    Two overrides: ``full_duplex`` (the receive path never carries the bot's own audio, so there is
    no echo to gate and users can barge in naturally) and no idle pause (the channel inactivity
    timeout already disconnects idle calls; a silent disarm would look like a deaf bot).
    """
    cfg = load_surface_config(voice_cfg)
    return replace(cfg, full_duplex=True, idle_pause_seconds=0.0) if cfg.discord else None


class GrokVoiceCalls:
    """Per-guild Grok Voice sessions for one adapter (one bot under multiplexing)."""

    def __init__(self, transport: Any, on_function_call: FunctionCallSink):
        self.transport = transport
        self._on_function_call = on_function_call
        self._sessions: dict[int, Any] = {}
        # guild -> who spoke the utterance that ended last (snapshotted at its speech_stopped, on
        # the session thread, so it is in order with the hand-off that utterance causes).
        self._utterance_speaker: dict[int, int] = {}
        self._dispatch_speaker: dict[int, int] = {}  # guild -> speaker of the hand-off being dispatched
        self._wake_last: dict[int, tuple[bool, float]] = {}  # guild -> (accepted, when)
        self._pending_asks: dict[int, tuple[str, str, str, int]] = {}  # guild -> held (name, call_id, args, speaker)

    @staticmethod
    def load_config() -> Optional[GrokVoiceSurfaceConfig]:
        """This profile's effective voice-channel config (managed layer and ``${VAR}`` expansion
        included), or None when Grok Voice is off there (file I/O: call it off the event loop)."""
        return voice_channel_config((load_config_readonly() or {}).get("voice"))

    def session(self, guild_id: int):
        session = self._sessions.get(guild_id)
        return session if session is not None and session.alive else None

    def has_session(self, guild_id: int) -> bool:
        return guild_id in self._sessions

    def start(self, guild_id: int, cfg: GrokVoiceSurfaceConfig) -> bool:
        """Start a session wired to this guild's call (on the event loop). Best-effort: a failure
        logs and returns False so the classic silence-detection + STT pipeline keeps working."""
        transport = self.transport
        try:
            loop = asyncio.get_running_loop()
            # A re-join after the voice client dropped replaces the session; stop the old one
            # first or its threads, socket and callbacks keep running for this guild.
            if guild_id in self._sessions:
                self.stop(guild_id)
            session = GrokVoiceSession(
                cfg,
                on_transcript=lambda text: asyncio.run_coroutine_threadsafe(
                    self._on_transcript(guild_id, text), loop),
                on_speech_started=lambda: self._on_speech_started(guild_id, loop),
                on_speech_stopped=lambda: self._on_speech_stopped(guild_id),
                on_state=lambda state, detail: self._on_state(guild_id, state, detail, loop),
                on_function_call=lambda name, call_id, args: self._gate_function_call(
                    guild_id, name, call_id, args, loop),
                mic_factory=lambda on_frame: transport.open_mic(guild_id, on_frame),
                playout_sink_factory=lambda: transport.open_speaker(guild_id),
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
        self.transport.forget(guild_id)
        self._utterance_speaker.pop(guild_id, None)
        self._dispatch_speaker.pop(guild_id, None)
        self._wake_last.pop(guild_id, None)
        pending = self._pending_asks.pop(guild_id, None)
        if pending is not None and session is not None:
            self._ignore_on(session, pending[1])
        if session is not None:
            try:
                session.stop()
            except Exception:
                logger.debug("Grok Voice session stop failed", exc_info=True)

    def speaker_id(self, guild_id: int) -> int:
        """Who a hand-off's turn is attributed to: the speaker of the utterance that caused it
        (captured when its tool call arrived), else the last utterance's, else the transport's
        latest speaker. Never a later transcript: that runs on the loop, out of order."""
        return int(self._dispatch_speaker.get(guild_id) or self._utterance_speaker.get(guild_id)
                   or self.transport.speaker_id(guild_id) or 0)

    # -- callbacks from the session threads --------------------------------

    def _on_speech_started(self, guild_id: int, loop) -> None:
        # A new utterance: the previous one's wake-name decision must not judge its hand-off.
        self._wake_last.pop(guild_id, None)
        self.transport.utterance_started(guild_id)
        loop.call_soon_threadsafe(self.transport.touch, guild_id)

    def _on_speech_stopped(self, guild_id: int) -> None:
        self._utterance_speaker[guild_id] = self.transport.utterance_speaker(guild_id)

    def _on_state(self, guild_id: int, state: str, detail: str, loop) -> None:
        if state != "dead":
            logger.info("Grok Voice %s (guild=%d) %s", state, guild_id, detail)
            return
        logger.warning("Grok Voice session died (guild=%d): %s; falling back to classic transcription",
                       guild_id, detail)
        asyncio.run_coroutine_threadsafe(
            self.transport.post_line(guild_id, t("platform.discord.voice.realtime_lost")), loop)

    def _policy(self, guild_id: int) -> str:
        session = self.session(guild_id)
        return session.config.require_wake_name if session is not None else "auto"

    def _wake_names(self, guild_id: int) -> list[str]:
        session = self.session(guild_id)
        extras = list(session.config.wake_names) if session is not None else []
        return default_wake_names(*extras, self.transport.bot_name())

    def _wake_gate(self, guild_id: int, text: str) -> bool:
        accepted, _rest = apply_wake_gate(text, policy=self._policy(guild_id),
                                          human_count=self.transport.human_count(guild_id),
                                          names=self._wake_names(guild_id))
        return accepted

    @staticmethod
    def _ignore_on(session: Any, call_id: str) -> None:
        """Complete a hand-off the room was not addressing, without a spoken follow-up."""
        session.send_function_output(call_id, _NOT_ADDRESSED, respond=False)
        session.cancel_response()

    def _ignore(self, guild_id: int, call_id: str) -> None:
        session = self._sessions.get(guild_id)
        if session is not None:
            self._ignore_on(session, call_id)

    def _fire(self, guild_id: int, name: str, call_id: str, args_json: str, speaker: int = 0) -> None:
        """Dispatch a hand-off; its turn (submitted synchronously below) is attributed to
        ``speaker``, the person whose utterance caused it."""
        if speaker:
            self._dispatch_speaker[guild_id] = speaker
        try:
            self._on_function_call(guild_id, name, call_id, args_json)
        except Exception:
            logger.warning("Grok Voice hand-off dispatch failed", exc_info=True)
        finally:
            self._dispatch_speaker.pop(guild_id, None)

    def _gate_function_call(self, guild_id: int, name: str, call_id: str, args_json: str, loop) -> None:
        """Drop crowded-room hand-offs nobody addressed to the bot. Steer and cancel pass through;
        an ask waits briefly for its utterance's wake-name decision when that is not in yet. Runs
        on the session thread, right after the utterance's speech_stopped: its speaker is taken
        here and travels with the hand-off, held or not."""
        speaker = self._utterance_speaker.get(guild_id, 0)
        if name != ASK_TOOL or not wake_gate_active(self._policy(guild_id), self.transport.human_count(guild_id)):
            self._fire(guild_id, name, call_id, args_json, speaker)
            return
        last = self._wake_last.get(guild_id)
        if last is not None and time.monotonic() - last[1] <= WAKE_DECISION_TTL_S:
            if last[0]:
                self._fire(guild_id, name, call_id, args_json, speaker)
            else:
                self._ignore(guild_id, call_id)
            return
        previous = self._pending_asks.get(guild_id)
        if previous is not None:
            self._ignore(guild_id, previous[1])
        self._pending_asks[guild_id] = (name, call_id, args_json, speaker)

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
        transcript decides the wake-name gate (attribution was fixed at its speech_stopped)."""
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
        if pending is not None:
            self._fire(guild_id, *pending)


__all__ = ["GrokVoiceCalls", "voice_channel_config"]
