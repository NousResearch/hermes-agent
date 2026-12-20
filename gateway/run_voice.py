"""Voice-channel / auto-TTS methods for GatewayRunner (split out of ``gateway/run.py``; bound via
the MRO). ``gateway.run`` internals are imported lazily inside method bodies (import cycle), so
``patch("gateway.run.X")`` keeps intercepting them at call time."""

from __future__ import annotations

from pm import install_hint
import asyncio
import functools
import json
import logging
import os
import re
import time
import weakref
from contextlib import suppress
from difflib import SequenceMatcher
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.base import build_auto_tts_output_path
from gateway.platforms.base_auto_tts import report_voice_reply
from gateway.platforms.event import FINAL_TEXT_DELIVERED_ATTR, MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.voice_realtime.calls import GrokVoiceCalls
from gateway.voice_realtime.mixin import GatewayVoiceRealtimeMixin, _voice_controller_key

logger = logging.getLogger("gateway.run")  # log-record parity with the origin module

# Adapter-side per-chat auto-TTS override sets (``/voice off`` vs explicit ``/voice on``/``tts``).
_OFF_SET, _ON_SET = "_auto_tts_disabled_chats", "_auto_tts_enabled_chats"
_VOICE_MODES = {"off", "voice_only", "all"}


def _is_platform_name(segment: str) -> bool:
    try:
        Platform(segment)
    except ValueError:
        return False
    return True


def _is_legacy_voice_key(key: str) -> bool:
    """True for a pre-#12542 bare ``chat_id`` key. Chat ids may contain ``:`` themselves (Matrix
    ``!room:server``, Signal and SimpleX ``group:<id>``), so a key is prefixed only when it starts
    with ``<platform>:`` or ``<profile>:<platform>:``, never merely because it has a colon."""
    parts = key.split(":", 2)
    return not (_is_platform_name(parts[0]) or (len(parts) == 3 and _is_platform_name(parts[1])))


def _owner_voice_config(owner_profile: Optional[str]) -> dict:
    """The ``voice`` block of the adapter OWNER's config. Secondary startup and reconnect sync after
    leaving ``_profile_runtime_scope``, so an ambient read would copy the launch profile's settings."""
    from hermes_cli.config import load_config  # lazy: no gateway -> hermes_cli module dep

    if not isinstance(owner_profile, str):  # primary adapter (None): the launch profile IS the owner
        return load_config().get("voice") or {}
    from gateway.run import _profile_runtime_scope
    from hermes_cli.profiles import get_profile_dir

    with _profile_runtime_scope(get_profile_dir(owner_profile), hydrate_secrets=False):
        return load_config().get("voice") or {}


class GatewayVoiceMixin(GatewayVoiceRealtimeMixin):
    def _voice_key(self, platform: Platform, chat_id: str, profile: Optional[str] = None) -> str:
        """``<profile>:<platform>:<chat_id>`` under multiplexing (else two bots in one channel
        share a key and one ``/voice`` flips the other's); default keeps ``<platform>:<chat>``.

        Under multiplexing the key is additionally namespaced by the profile whose bot speaks in the chat
        (``<profile>:<platform>:<chat_id>``); the default profile keeps the historical
        ``<platform>:<chat_id>`` shape so persisted state stays valid. See #75198.
        """
        base = f"{platform.value}:{chat_id}"
        profile = profile.strip() if isinstance(profile, str) else ""
        return base if not profile or profile == "default" else f"{profile}:{base}"

    def _voice_key_for_source(self, source: SessionSource) -> str:
        """Voice mode belongs to the (bot, chat) pair: namespace is the profile that OWNS the
        receiving adapter, not the routed profile."""
        profile = self._adapter_profile_for_source(source)
        return self._voice_key(source.platform, source.chat_id, profile=profile)

    def _bind_voice_input_callback(self, adapter) -> None:
        """Route voice transcripts back through the adapter that captured them."""
        if hasattr(adapter, "_voice_input_callback"):
            adapter._voice_input_callback = functools.partial(
                self._handle_voice_channel_input, adapter=adapter)
        # Grok Voice calls: the adapter offers its side (audio, roster, text channel) as a
        # transport; the session owner lives here in core. Bound once, so a re-bind keeps the calls.
        transport = getattr(adapter, "voice_call_transport", None)
        if transport is not None and getattr(adapter, "_voice_live_calls", None) is None:
            adapter._voice_live_calls = GrokVoiceCalls(transport, functools.partial(
                self._handle_voice_channel_function_call, adapter=adapter))

    def _load_voice_modes(self) -> dict[str, str]:
        try:
            data = json.loads(self._VOICE_MODE_PATH.read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}
        if not isinstance(data, dict):
            return {}
        items = {str(k): m for k, m in data.items() if m in _VOICE_MODES}
        # Only a colon-free key is certainly legacy here: a plugin platform that only a named profile
        # installs is not registered yet at load time, so its ``<profile>:<platform>:`` key must stay.
        # A colon-bearing legacy key (Matrix ``!room:server``) is kept as is and read in the sync.
        for key, mode in [(k, m) for k, m in items.items() if ":" not in k]:
            # Legacy pre-#12542 key (no platform). Keep ``off``, so a saved ``/voice off`` still
            # suppresses auto-TTS after the upgrade (#14025); drop voice_only/all, which would
            # speak on a platform the user never turned voice on for.
            if mode == "off":
                logger.info(
                    "Keeping legacy unprefixed voice mode key %r (off) as an auto-TTS suppression "
                    "fallback; any /voice command on that chat writes a prefixed entry that wins.", key)
                continue
            del items[key]
            logger.warning(
                "Skipping legacy unprefixed voice mode key %r (mode=%s) during migration. "
                "Re-enable voice mode on that chat to rebuild the prefixed key.", key, mode)
        return items

    def _save_voice_modes(self) -> None:
        try:
            self._VOICE_MODE_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self._voice_mode, indent=2)
            self._VOICE_MODE_PATH.write_text(payload, encoding="utf-8")
        except OSError as e:
            logger.warning("Failed to save voice modes: %s", e)

    @staticmethod
    def _toggle_adapter_auto_tts_set(adapter, chat_id: str, on: bool, *, enable: bool) -> None:
        """Add/discard ``chat_id`` in the adapter's enabled (``enable=True``) or disabled set;
        adding also clears the other set (``/voice off`` and ``/voice on``/``tts`` override)."""
        add_to, clear_from = (_ON_SET, _OFF_SET) if enable else (_OFF_SET, _ON_SET)
        if not isinstance(target := getattr(adapter, add_to, None), set):
            return
        if not on:
            target.discard(chat_id)
            return
        target.add(chat_id)
        if isinstance(other := getattr(adapter, clear_from, None), set):
            other.discard(chat_id)

    def _set_adapter_auto_tts_disabled(self, adapter, chat_id: str, disabled: bool) -> None:
        self._toggle_adapter_auto_tts_set(adapter, chat_id, disabled, enable=False)

    def _set_adapter_auto_tts_enabled(self, adapter, chat_id: str, enabled: bool) -> None:
        self._toggle_adapter_auto_tts_set(adapter, chat_id, enabled, enable=True)

    def _apply_voice_mode(self, adapter, voice_key: str, chat_id: str, mode: str) -> None:
        """Record+persist ``mode``; mirror into adapter sets (``off`` -> disabled, else enabled)."""
        self._voice_mode[voice_key] = mode
        self._save_voice_modes()
        self._toggle_adapter_auto_tts_set(adapter, chat_id, True, enable=mode != "off")

    def _sync_voice_mode_state_to_adapter(self, adapter) -> None:
        """Restore persisted /voice state into a live adapter: ``_auto_tts_default`` from
        ``voice.auto_tts`` and scope from ``voice.auto_tts_mode``; enabled (voice_only/all) /
        disabled (off) sets from ``_voice_mode``."""
        platform = getattr(adapter, "platform", None)
        if not isinstance(platform, Platform):
            return
        chat_sets = [
            (chats, modes)
            for name, modes in ((_OFF_SET, {"off"}), (_ON_SET, {"voice_only", "all"}))
            if isinstance(chats := getattr(adapter, name, None), set)
        ]
        if not chat_sets:
            return
        try:
            voice_cfg = _owner_voice_config(getattr(adapter, "_owner_profile", None))
            auto_tts_default = bool(voice_cfg.get("auto_tts", False))
            auto_tts_mode = str(voice_cfg.get("auto_tts_mode", "all")).strip().lower()
            if auto_tts_mode not in {"all", "voice_only"}:
                logger.warning("Invalid voice.auto_tts_mode=%r; falling back to 'all'", auto_tts_mode)
                auto_tts_mode = "all"
        except Exception:
            logger.warning("Failed to load global voice settings", exc_info=True)
            auto_tts_default = False
            auto_tts_mode = "all"
        if hasattr(adapter, "_auto_tts_default"):
            # A2A never inherits the global speak default. The flag is written by
            # Desktop "Read replies aloud" / voice.auto_tts and is meant for human
            # chat surfaces; an agent peer's replies must stay text (its adapter has
            # no native send_voice, so auto-TTS would synthesize an MP3 and then
            # fail delivery) — /voice scoped modes never applied to A2A anyway.
            if platform.value == "a2a":
                adapter._auto_tts_default = False
            else:
                adapter._auto_tts_default = auto_tts_default
        if hasattr(adapter, "_auto_tts_mode"):
            adapter._auto_tts_mode = auto_tts_mode
        prefix = self._voice_key(platform, "", profile=getattr(adapter, "_owner_profile", None))
        explicit = {key[len(prefix):] for key in self._voice_mode if key.startswith(prefix)}
        # A legacy unprefixed ``off`` row predates platform and profile keys, so it can only have
        # come from the default profile's bots; it suppresses where no explicit entry exists.
        legacy_off = set() if prefix != f"{platform.value}:" else {
            key for key, mode in self._voice_mode.items()
            if mode == "off" and _is_legacy_voice_key(key) and key not in explicit}
        for chats, modes in chat_sets:
            chats.clear()
            chats.update(key[len(prefix):] for key, mode in self._voice_mode.items()
                         if mode in modes and key.startswith(prefix))
            if "off" in modes:
                chats.update(legacy_off)

    @staticmethod
    def _raw_guild_id(event: MessageEvent) -> Optional[int]:
        """Guild named by the live Discord object (message, interaction, or voice-input stand-in)."""
        raw = getattr(event, "raw_message", None)
        if getattr(raw, "guild_id", None):  # slash command interaction
            return int(raw.guild_id)
        return guild.id if (guild := getattr(raw, "guild", None)) else None  # regular message

    @classmethod
    def _get_guild_id(cls, event: MessageEvent) -> Optional[int]:
        """The event's guild, for guild-scoped commands (/voice join, leave, status).

        An event rebuilt without its platform object (native-admission restore) still names its guild
        on the source. That says where the chat lives, not who is listening to a call: audience
        decisions go through ``_voice_call_guild_for``."""
        if (guild_id := cls._raw_guild_id(event)) is not None:
            return guild_id
        source = getattr(event, "source", None)
        scope = str(getattr(source, "scope_id", None) or "")
        return int(scope) if getattr(source, "platform", None) == Platform.DISCORD and scope.isdigit() else None

    def _voice_call_guild_for(self, event: MessageEvent, source: SessionSource, adapter) -> Optional[int]:
        """Guild whose voice call is this turn's audience: its speech plays there, and the agent is
        told about that call.

        The live Discord object proves the guild. Without it (background completion, native-admission
        restore) only the call's binding does: the guild whose bound text channel is this chat, or the
        parent of this thread. A guild alone is not enough, since a call bound to channel A must not
        speak a reply that belongs to channel B of the same server."""
        if (guild_id := self._raw_guild_id(event)) is not None:
            return guild_id
        bindings = getattr(adapter, "_voice_text_channels", None)
        if source.platform != Platform.DISCORD or not isinstance(bindings, dict):
            return None
        chats = {str(c) for c in (source.chat_id, source.parent_chat_id) if c}
        return next((int(gid) for gid, text_ch_id in list(bindings.items())
                     if str(text_ch_id) in chats), None)

    async def _handle_voice_channel_join(self, event: MessageEvent) -> str:
        adapter = self._delivery_adapter_for(event.source)
        if not hasattr(adapter, "join_voice_channel"):
            return t("gateway.voice.channel_unsupported")
        guild_id = self._get_guild_id(event)
        if not guild_id:
            return t("gateway.voice.channel_guild_only")
        voice_channel = await adapter.get_user_voice_channel(guild_id, event.source.user_id)
        if not voice_channel:
            return t("gateway.voice.channel_not_in_voice")
        # Wire callbacks BEFORE join so voice input arriving right after connection is not lost.
        self._bind_voice_input_callback(adapter)
        voice_profile = self._adapter_profile_for_source(event.source)
        if hasattr(adapter, "_on_voice_disconnect"):
            adapter._on_voice_disconnect = functools.partial(
                self._handle_voice_timeout_cleanup, adapter=adapter)
        # Let the adapter's inactivity timer see the live voice-reply mode so it doesn't
        # disconnect a deliberately text-only (/voice off) session.
        if hasattr(adapter, "_voice_mode_getter"):
            adapter._voice_mode_getter = lambda chat_id: self._voice_mode.get(
                self._voice_key(Platform.DISCORD, str(chat_id), profile=voice_profile), "off")
        try:
            success = await adapter.join_voice_channel(voice_channel)
        except Exception as e:
            logger.warning("Failed to join voice channel: %s", e)
            adapter._voice_input_callback = None
            if not any(tok in str(e).lower() for tok in ("pynacl", "nacl", "davey")):
                return t("gateway.voice.channel_join_failed", error=e)
            return t("gateway.voice.channel_deps_missing", hint=install_hint("discord"))
        if not success:
            adapter._voice_input_callback = None
            return t("gateway.voice.channel_join_permissions")
        text_channel_id = int(event.source.chat_id)
        # Moving to another text channel drops speech buffered for the old one (a same-channel rejoin
        # keeps it); nothing awaits between this and the binding write, so no poll sees the gap.
        previous = adapter._voice_text_channels.get(guild_id)
        if previous is not None and previous != text_channel_id and hasattr(adapter, "discard_pending_voice_input"):
            adapter.discard_pending_voice_input(guild_id)
        adapter._voice_text_channels[guild_id] = text_channel_id
        if hasattr(adapter, "_voice_sources"):
            adapter._voice_sources[guild_id] = event.source.to_dict()
        self._apply_voice_mode(adapter, self._voice_key_for_source(event.source),
                               event.source.chat_id, "all")
        # Say which voice pipeline actually engaged: Grok Voice falls back to classic silently
        # (deps, credential, config); otherwise the only evidence is a log line.
        session_for = getattr(adapter, "voice_realtime_session", None)
        live = callable(session_for) and session_for(guild_id) is not None
        pipeline = t("gateway.voice.channel_pipeline_supervisor" if live else "gateway.voice.channel_pipeline_classic")
        joined, _, usage = t("gateway.voice.channel_joined", name=voice_channel.name).partition("\n")
        return "\n".join(part for part in (joined, pipeline, usage) if part)

    async def _handle_voice_channel_leave(self, event: MessageEvent) -> str:
        adapter = self._delivery_adapter_for(event.source)
        guild_id = self._get_guild_id(event)
        if not (guild_id and hasattr(adapter, "leave_voice_channel")
                and hasattr(adapter, "is_in_voice_channel")
                and adapter.is_in_voice_channel(guild_id)):
            return t("gateway.voice.channel_not_joined")
        try:
            await adapter.leave_voice_channel(guild_id)
        except Exception as e:
            logger.warning("Error leaving voice channel: %s", e)
        # Always clean up state even if leave raised an exception
        self._voice_realtime_controller_map().pop(_voice_controller_key(adapter, guild_id), None)
        self._apply_voice_mode(adapter, self._voice_key_for_source(event.source),
                               event.source.chat_id, "off")
        if hasattr(adapter, "_voice_input_callback"):
            adapter._voice_input_callback = None
        return t("gateway.voice.channel_left")

    def _voice_ack_guild_for(self, source: SessionSource) -> Optional[int]:
        """Guild whose voice call is bound to *source*'s text channel on the bot that ANSWERS it.
        Under multiplexing a secondary profile's call lives on its own adapter, never the default's
        (#139345): reading ``self.adapters`` would miss its call or borrow the primary bot's."""
        if source.platform != Platform.DISCORD:
            return None
        # Voice turns and supervisor consults share the bound text channel's session, so one
        # lookup covers typed and spoken turns. A live supervisor controller counts like an
        # installed mixer: consult progress is narrated by the voice model, not TTS-acked.
        binding = self._voice_realtime_binding_for_chat(source)
        if binding is None:
            return None
        adapter, guild_id = binding
        mixer_on = hasattr(adapter, "voice_mixer_active") and adapter.voice_mixer_active(guild_id)
        if mixer_on or self._voice_realtime_controller(adapter, guild_id) is not None:
            return guild_id
        return None

    def _handle_voice_timeout_cleanup(self, chat_id: str, *, adapter=None) -> None:
        """Adapter callback on voice-channel timeout: clear runner-side voice_mode state.
        ``adapter`` (bound at join) is that profile's bot, not always ``self.adapters[DISCORD]``."""
        if adapter is None:
            adapter = self.adapters.get(Platform.DISCORD)
        key = self._voice_key(Platform.DISCORD, chat_id,
                              profile=getattr(adapter, "_owner_profile", None))
        self._apply_voice_mode(adapter, key, chat_id, "off")
        # Sweep supervisor controllers whose realtime session went away with the voice
        # connection (the timeout only reports the text chat id).
        controllers = self._voice_realtime_controller_map()
        if controllers and adapter is not None:
            session_for = getattr(adapter, "voice_realtime_session", None)
            owner = getattr(adapter, "_owner_profile", None)
            for ctrl_key in list(controllers):
                profile, gid = ctrl_key
                if profile != owner:
                    continue  # another profile's bot; its own timeout sweeps it
                if session_for is None or session_for(gid) is None:
                    controllers.pop(ctrl_key, None)

    def _is_duplicate_voice_transcript(self, binding: tuple, user_id: int, transcript: str) -> bool:
        """Suppress repeated STT outputs for one recent utterance (voice capture can emit it twice a
        few seconds apart -> a second queued run and overlapping spoken replies). ``binding`` is
        (receiving bot's profile, guild, bound text channel): the store is runner-wide, and another
        bot's copy of the utterance, or a new binding, is a separate turn."""
        normalized = re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", transcript).strip().lower())
        if not normalized:
            return False
        now, key = time.monotonic(), (*binding, user_id)
        if not isinstance(recent_store := getattr(self, "_recent_voice_transcripts", None), dict):
            recent_store = self._recent_voice_transcripts = {}
        recent = [(ts, txt) for ts, txt in recent_store.get(key, []) if now - ts <= 12.0]
        if any(prior == normalized or (min(len(prior), len(normalized)) >= 16
                                       and SequenceMatcher(None, prior, normalized).ratio() >= 0.95)
               for _, prior in recent):
            recent_store[key] = recent
            return True
        recent_store[key] = (recent + [(now, normalized)])[-5:]
        return False

    @staticmethod
    def _cached_user_display_name(client, user_id: int) -> Optional[str]:
        """``get_member`` is cache-only; a speaker it misses may still be a cached user, whose display
        name (global name or username, no server nickname) beats a bare id."""
        get_user = getattr(client, "get_user", None)
        name = getattr(get_user(int(user_id)) if callable(get_user) else None, "display_name", None)
        return name if isinstance(name, str) and name else None

    @staticmethod
    def _voice_input_source(adapter, guild_id: int, user_id: int, text_ch_id) -> SessionSource:
        """Bound text channel's own source when available (voice shares the text conversation's
        session), else a synthetic one."""
        # The speaker's display name, as their typed messages carry it: the pinned session-context
        # prompt renders it, so a bare id here re-rendered it on every spoken/typed switch.
        client = getattr(adapter, "_client", None)
        guild = client.get_guild(guild_id) if client else None
        member = guild.get_member(int(user_id)) if guild else None
        display_name = getattr(member, "display_name", None)
        user_name = display_name if isinstance(display_name, str) and display_name else None
        channel = client.get_channel(int(text_ch_id)) if client else None
        if source_data := getattr(adapter, "_voice_sources", {}).get(guild_id):
            source = SessionSource.from_dict(source_data)
            # get_member() is cache-only: on a miss the /voice join invoker keeps the name bound at
            # join, never another participant's.
            if user_name is None and source.user_id == str(user_id):
                user_name = source.user_name
            user_name = user_name or GatewayVoiceMixin._cached_user_display_name(client, user_id)
            source.user_id, source.user_name = str(user_id), user_name or str(user_id)
            # The bound source is the `/voice join` message's; its id is not this turn's trigger
            # (run.py exports it as HERMES_SESSION_MESSAGE_ID for reply anchoring).
            source.message_id = None
        else:
            # A programmatic join binds no source: build the one a typed message in that channel carries
            # (group, or thread under its parent, with the guild), else the turn keys another session.
            user_name = user_name or GatewayVoiceMixin._cached_user_display_name(client, user_id)
            thread_id = None
            if channel is not None and callable(split := getattr(adapter, "_thread_id_and_chat_for_channel", None)):
                thread_id, _ = split(channel)
            parent_id = adapter._get_parent_channel_id(channel) if thread_id else None
            source = adapter.build_source(
                chat_id=str(text_ch_id), chat_type="thread" if thread_id else "group", user_id=str(user_id),
                user_name=user_name or str(user_id), thread_id=thread_id, guild_id=str(guild_id),
                parent_chat_id=parent_id)
        # The stored source is a join-time copy; a typed message reads the channel's current name and
        # topic, so a rename or topic edit would otherwise flip the pinned prompt on every switch.
        if channel is not None and callable(labels := getattr(adapter, "_guild_channel_labels", None)):
            if isinstance(current := labels(channel), tuple):
                source.chat_name, source.chat_topic = current
        # Serialization drops transport provenance; auth must still follow the receiving bot.
        source._transport_adapter_ref = weakref.ref(adapter)
        return source

    def _voice_channel_source(self, adapter, guild_id: int, user_id: int) -> Optional[SessionSource]:
        """The SessionSource a voice-channel utterance runs under: the bound text channel's own
        source (voice shares the text conversation's session), else a synthetic one on that
        channel id; None when the guild has no bound text channel. Used by the realtime
        supervisor's TurnRunner so it resolves the same session key as the transcript path."""
        text_ch_id = adapter._voice_text_channels.get(guild_id) if adapter else None
        if not text_ch_id:
            return None
        source = self._voice_input_source(adapter, guild_id, user_id, text_ch_id)
        from gateway.session_identity import clear_identity
        clear_identity(source)
        self._canonicalize(source, transport_profile=getattr(adapter, "_owner_profile", None))  # ty: ignore[missing-attribute]
        return source

    async def _handle_voice_channel_input(
        self, guild_id: int, user_id: int, transcript: str, *, consult: bool = False, adapter=None
    ):
        """Handle transcribed voice (or a supervisor consult) from a voice channel. ``adapter``
        captured the audio; under multiplexing each profile's bot dispatches through its own
        adapter, never the default's. Both run in the bound text channel's session. Consults
        (the voice model's restatement, not the user's words) skip STT dedup and the transcript
        echo, and run as ``MessageType.TEXT`` so classic streaming-TTS never treats them as a
        voice utterance."""
        if adapter is None:
            adapter = self.adapters.get(Platform.DISCORD)
        text_ch_id = adapter._voice_text_channels.get(guild_id) if adapter else None
        if not text_ch_id:
            return
        source = self._voice_input_source(adapter, guild_id, user_id, text_ch_id)
        # The cached source still carries the previous speaker's identity (per-sender routes,
        # #106019): drop the pin so the seam re-resolves for THIS speaker.
        from gateway.session_identity import clear_identity
        clear_identity(source)
        if self._canonicalize(source, transport_profile=getattr(adapter, "_owner_profile", None)) is None:
            from gateway.parked_route_refusal import drop_rejected_route
            drop_rejected_route(adapter, source)  # a parked target is refused in the voice text channel
            return
        # Validate the session owner against the current allowlist before auto-resuming. A session created
        # before TELEGRAM_ALLOWED_USERS (or equivalent) was configured, or before the owner was removed from
        # it, must not silently receive a full agent response on gateway restart just because it has a
        # resume-pending marker (issue #23778).
        # The /voice join copy never carries the per-event role grant (to_dict drops it), so a
        # role-only speaker was always refused here. Recompute it for THIS speaker against the
        # guild's current member, with the flag's message-path meaning, never the joiner's. The gate
        # is refreshed first: config may have changed while the clip was being transcribed.
        if callable(refresh := getattr(adapter, "_refresh_live_gates", None)):
            refresh()
        if isinstance(roles := getattr(adapter, "_allowed_role_ids", None), (set, frozenset)) and roles:
            client = getattr(adapter, "_client", None)
            guild = client.get_guild(guild_id) if client else None
            source.role_authorized = guild is not None and adapter._role_grants(
                str(user_id), guild=guild, is_dm=False) is True
        if not await self._authorize_source_prepared(source):  # ty: ignore[missing-attribute]  # waits for a cold/reloading scope (#152902)
            logger.debug("Unauthorized voice input from user %d, ignoring", user_id)
            return
        if adapter._voice_text_channels.get(guild_id) != text_ch_id:  # /voice join moved it during that wait
            return await self._handle_voice_channel_input(
                guild_id, user_id, transcript, consult=consult, adapter=adapter)
        binding = (getattr(adapter, "_owner_profile", None), guild_id, text_ch_id)
        if not consult and self._is_duplicate_voice_transcript(binding, user_id, transcript):
            logger.info("Suppressing duplicate voice transcript for guild=%s user=%s (%d chars)",
                        guild_id, user_id, len(transcript))
            return
        # Echo the transcript into the text channel (after auth, with mention sanitization).
        if not consult:
            with suppress(Exception):
                channel = adapter._client.get_channel(text_ch_id)
                if channel:
                    safe_text = transcript[:2000].replace("@everyone", "@\u200beveryone")
                    safe_text = safe_text.replace("@here", "@\u200bhere")
                    await channel.send(t("gateway.voice.transcript_echo", user=user_id, text=safe_text))
        # Bound text channel's channel_prompt and skills: voice input (consults included) gets the
        # same per-channel context, and a first spoken turn opens the session, the only point skills load.
        # A thread inherits its parent's bindings, as its typed messages do.
        channel_prompt = auto_skill = None
        parent_id = source.parent_chat_id or None
        if callable(resolver := getattr(adapter, "_resolve_channel_prompt", None)):
            with suppress(Exception):
                resolved = resolver(str(text_ch_id), parent_id)
                channel_prompt = resolved if isinstance(resolved, str) else None
        if callable(skills := getattr(adapter, "_resolve_channel_skills", None)):
            bound = skills(str(text_ch_id), parent_id)
            auto_skill = bound if isinstance(bound, list) else None
        # Synthetic MessageEvent for the normal pipeline; the SimpleNamespace raw_message lets
        # _get_guild_id() extract guild_id so _send_voice_reply() plays audio in the voice channel.
        # Stamped up front so the typing indicator and the final text send agree: a consult
        # is voice-only unless voice.grok_live.discord_text_mirror opts its reply into the channel.
        text_mirror = False
        if consult:
            controller = self._voice_realtime_controller(adapter, guild_id)
            text_mirror = self._voice_discord_text_mirror(controller)
        event = MessageEvent(
            source=source, text=transcript,
            message_type=MessageType.TEXT if consult else MessageType.VOICE,
            raw_message=SimpleNamespace(guild_id=guild_id, guild=None),
            channel_prompt=channel_prompt, auto_skill=auto_skill,
            voice_consult=consult, voice_text_mirror=text_mirror)
        await adapter.handle_message(event)

    def _run_agent_start_streaming_tts(
        self, source: SessionSource, message_type: Optional[str],
        _status_thread_metadata: Optional[dict[str, Any]], streaming_tts_consumer_holder: list,
    ) -> None:
        """Start the streaming-TTS consumer for a voice-input turn on an auto-TTS chat.

        Created on the gateway loop thread (not run_sync's executor); an inactive consumer leaves
        the holder None so the whole-file fallback path runs."""
        # Skip when streaming TTS already delivered audio for this turn (#60671).
        # This avoids a cross-scope NameError: the outer interrupt / finalisation paths reference the
        # consumer via ``streaming_tts_consumer_holder[0]``. Gates: voice input, auto-TTS enabled for this
        # chat, adapter supports streaming, and a usable streaming TTS provider configured. See #60671.
        _stts_adapter = self._delivery_adapter_for(source)
        _is_voice_input = (
            message_type is not None
            and str(getattr(message_type, "value", message_type)).lower() == "voice"
        )
        if _stts_adapter is None or not _is_voice_input or not _stts_adapter._should_auto_tts_for_chat(source.chat_id):
            return
        try:
            from gateway.streaming_tts_consumer import StreamingTTSConsumer
            from tools.tts_tool import _load_tts_config
            _stts_consumer = StreamingTTSConsumer(
                adapter=_stts_adapter, chat_id=source.chat_id, tts_config=_load_tts_config(),
                loop=self._gateway_loop or asyncio.get_event_loop(),
                metadata=_status_thread_metadata,
            )
            if _stts_consumer.active:
                streaming_tts_consumer_holder[0] = _stts_consumer
                _stts_consumer.start()
        except Exception as _stts_err:
            logger.debug("Could not set up streaming TTS consumer: %s", _stts_err)

    def _reply_will_be_spoken(self, source: SessionSource, message_type: object) -> bool:
        """Whether this chat's reply goes out as audio (mode gate of ``_should_send_voice_reply``;
        also read at turn start so the model is told its reply will be heard)."""
        # A2A is agent-to-agent text. The adapter has no native send_voice, so
        # global voice.auto_tts (Desktop "Read replies aloud") would synthesize
        # an MP3 and then fail delivery with "Couldn't deliver the audio
        # attachment." — the peer sees the failure instead of the text reply the
        # agent already produced (#90103). Keep /voice scoped to human platforms.
        if getattr(source.platform, "value", None) == "a2a":
            return False
        # A local session's speech plays in its own client: LocalSessionAdapter has no audio delivery,
        # so an owner-side synthesis would be a paid provider call nobody hears.
        if source.platform == Platform.LOCAL:
            return False
        # A live supervisor session owns the speaker for its bound chat — every classic
        # voice reply (typed messages included) stays silent.
        if self._voice_supervisor_owns_chat(source):
            return False
        chat_id = source.chat_id
        # Also read at every messaging turn's start: a runner built without __init__ has no saved modes.
        voice_mode = (getattr(self, "_voice_mode", None) or {}).get(self._voice_key_for_source(source))
        is_voice_input = str(getattr(message_type, "value", message_type) or "").lower() == "voice"
        # The runner's authz mixin provides it (every GatewayRunner composes both mixins).
        adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]
        adapter_auto_tts = False
        adapter_auto_tts_mode = "all"
        with suppress(Exception):  # adapters without the probe read as False
            adapter_auto_tts = bool(adapter._should_auto_tts_for_chat(chat_id))
            adapter_auto_tts_mode = getattr(adapter, "_auto_tts_mode", "all")
        # ``voice.auto_tts`` (synced into the adapter at startup) is the fallback only when the
        # chat has no explicit mode; the chat-level all/voice_only/off choice takes precedence.
        if not (voice_mode == "all" or (voice_mode == "voice_only" and is_voice_input)
                or (voice_mode is None and adapter_auto_tts
                    and (adapter_auto_tts_mode == "all" or is_voice_input))):
            logger.debug(
                "Auto voice reply skipped: mode=%s adapter_auto_tts=%s chat=%s platform=%s",
                voice_mode, adapter_auto_tts, chat_id, source.platform.value)
            return False
        return True

    def _should_send_voice_reply(
        self, event: MessageEvent, response: str, agent_messages: list, already_sent: bool = False
    ) -> bool:
        """False when voice_mode is off for this chat, the response is empty/an error, the agent
        already called text_to_speech this turn, or voice input + base adapter auto-TTS handled it
        — UNLESS streaming consumed the response (already_sent): then the runner must do it."""
        if not response or response.startswith("Error:"):
            return False
        if not self._reply_will_be_spoken(event.source, event.message_type):
            return False
        is_voice_input = event.message_type == MessageType.VOICE
        # Dedup: agent already called the TTS tool in THIS turn (from the last user message on).
        start = next((i for i, m in reversed(list(enumerate(agent_messages)))
                      if m.get("role") == "user"), 0)
        # Resolved through the tool_call bridge: a deferred text_to_speech is recorded under it.
        from gateway.media_repair import tool_name_by_call_id
        if "text_to_speech" in tool_name_by_call_id(agent_messages[start:]).values():
            return False
        # Dedup: base adapter auto-TTS already handles voice input (play_tts plays in VC when
        # connected) — unless streaming consumed the text (already_sent): then the runner must.
        return not (is_voice_input and not already_sent)

    def _should_echo_stt_transcripts(self) -> bool:
        return bool(getattr(self.config, "stt_echo_transcripts", True))

    def _spawn_voice_reply_task(self, event: MessageEvent, text: str) -> None:
        """Detach the auto voice reply from the turn's delivery path.

        The synthesis runs in a worker thread with no upper bound once the provider wedges
        (the tool's executor join cannot cancel a stalled connection), so awaiting it here
        pinned the final text send, the session's busy slot and the durable active-turn marker
        behind a possibly-hours-long hang. The text reply ships immediately; audio follows as
        best-effort. The task is kept referenced until done (same pattern as ``_background_tasks``).

        ``create_task`` alone does not order the audio after the text: the adapter only sends the
        returned text once this turn's handler returns, and the detached task would start
        synthesizing at the first await in between. When the adapter arms the per-turn
        ``FINAL_TEXT_DELIVERED_ATTR`` gate (``_process_message_in_task``) the task waits on it
        first, so the audio is a follow-up to the reply, never a replacement for it. No gate
        (streamed turns, other delivery lanes) starts at once, as before.
        """
        tasks = getattr(self, "_background_tasks", None)
        if tasks is None:
            tasks = self._background_tasks = set()
        text_delivered = getattr(event, FINAL_TEXT_DELIVERED_ATTR, None)
        task = asyncio.create_task(self._send_voice_reply(event, text, text_delivered))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _send_voice_reply(self, event: MessageEvent, text: str,
                                text_delivered: Optional[asyncio.Event] = None) -> None:
        """Generate TTS audio and send it as a best-effort follow-up to the text reply (the turn
        no longer waits on synthesis; see ``_spawn_voice_reply_task``). ``text_delivered`` is the
        adapter's gate for the final text of this turn: synthesis starts only once it is set.
        The TTS tool may return one combined file or several separately valid ones (combination
        unavailable / over a platform limit); legacy single-file results keep working."""
        audio_path, actual_paths, error = None, [], None
        try:
            if text_delivered is not None:
                await text_delivered.wait()
            from speech.synthesis.text_normalize import _strip_markdown_for_tts
            from tools.tts_tool import text_to_speech_tool
            tts_text = _strip_markdown_for_tts(text)
            if not tts_text:
                return
            # Platforms whose native voice bubbles require Ogg/Opus (OPUS_VOICE_PLATFORMS) get an
            # explicit .ogg path; the TTS tool's container repair guarantees real Ogg/Opus bytes.
            audio_path = build_auto_tts_output_path(event.source.platform)
            raw = await asyncio.to_thread(text_to_speech_tool, text=tts_text,
                                          output_path=audio_path)
            try:
                result = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                logger.warning("Auto voice reply TTS returned invalid JSON: %s",
                               raw[:200] if raw else raw)
                error = "the speech engine returned an unreadable result"
                return
            candidates = result.get("file_paths") or [result.get("file_path", audio_path)]
            paths = [str(p) for p in candidates if p and os.path.isfile(p)]
            if not result.get("success") or not paths:
                logger.warning("Auto voice reply TTS failed: %s", result.get("error"))
                error = result.get("error") or "the speech engine wrote no audio file"
                return
            actual_paths = paths
            await self._deliver_voice_reply(event, actual_paths)
        except Exception as e:
            logger.warning("Auto voice reply failed: %s", e, exc_info=True)
            error = str(e) or type(e).__name__
        finally:
            # The chat hears why once per failure streak; a delivered voice reply re-arms it.
            adapter = self._delivery_adapter_for(event.source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            if adapter is not None and (error is not None or actual_paths):
                await report_voice_reply(adapter, event.source, error)
            for p in ({audio_path, *actual_paths} - {None}):
                with suppress(OSError):
                    os.unlink(p)

    async def _deliver_voice_reply(self, event: MessageEvent, audio_paths: list[str]) -> None:
        """Play the files in the connected voice channel, else send them as voice messages."""
        adapter = self._delivery_adapter_for(event.source)
        if adapter is None:
            logger.warning("Auto voice reply has no delivery adapter for platform=%s profile=%s",
                           event.source.platform, getattr(event.source, "profile", None))
            return
        guild_id = self._voice_call_guild_for(event, event.source, adapter)
        play = getattr(adapter, "play_in_voice_channel", None)
        is_in_vc = getattr(adapter, "is_in_voice_channel", None)
        if guild_id and callable(play) and callable(is_in_vc) and is_in_vc(guild_id):
            for path in audio_paths:
                await play(guild_id, path)
            return
        if not callable(send_voice := getattr(adapter, "send_voice", None)):
            logger.warning("Auto voice reply adapter does not support send_voice")
            return
        reply_anchor = self._reply_anchor_for_event(event)
        # notify=True mirrors the final-text path in platforms/base.py so notification-gating
        # adapters (Telegram "important" mode) deliver it. Clone: shared w/ typing-indicator state.
        thread_meta = dict(self._thread_metadata_for_source(event.source, reply_anchor) or {})
        thread_meta["notify"] = True
        for path in audio_paths:
            result = await send_voice(
                chat_id=event.source.chat_id, audio_path=path, reply_to=reply_anchor,
                metadata=thread_meta,
            )
            if getattr(result, "success", None) is False:
                logger.warning("Auto voice reply send_voice failed: %s", getattr(result, "error", None))
