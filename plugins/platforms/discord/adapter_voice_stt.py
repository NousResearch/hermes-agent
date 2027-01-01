"""Discord voice capture, admission and transcription for the native adapter."""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import tempfile
import time
from collections import defaultdict
from typing import Any, Callable, Optional

from plugins.platforms.discord.adapter_stt_settings import _read_runtime_stt_enabled, _stt_enabled_in_config
from plugins.platforms.discord.voice.receiver import VoiceReceiver

logger = logging.getLogger(__name__)
_VOICE_BINDING_UNSET: Any = object()


class DiscordVoiceSttMixin:
    """Consume the receiver owned by the active guild voice connection."""

    _client: Any
    _voice_receivers: dict[int, VoiceReceiver]
    _voice_clients: dict[int, Any]
    _voice_listen_tasks: dict[int, asyncio.Task]
    _voice_stt_modes: dict[int, str]
    _voice_live_transcribers: dict[int, Any]
    _voice_mixers: dict[int, Any]
    _voice_timeout_tasks: dict[int, asyncio.Task]
    _voice_text_channels: dict[int, int]
    _voice_sources: dict[int, dict[str, Any]]
    _voice_input_callback: Optional[Callable]
    _voice_cleanup_tasks: set[asyncio.Task]
    _reset_voice_timeout: Any
    _is_allowed_user: Any
    voice_call_transport: Any
    _voice_hallucination: Any
    _transcribe_voice_wav: Any

    async def _activate_voice_stt_mode(
        self,
        guild_id: int,
        mode: str,
        config: dict,
    ) -> None:
        """Latch one mode for a voice join and own its Live controller."""
        modes = getattr(self, "_voice_stt_modes", None)
        if modes is None:
            self._voice_stt_modes = modes = {}
        controllers = getattr(self, "_voice_live_transcribers", None)
        if controllers is None:
            self._voice_live_transcribers = controllers = {}

        existing = controllers.get(guild_id)
        if not _stt_enabled_in_config(config):
            if existing is not None:
                controllers.pop(guild_id, None)
                await existing.close()
            if mode != "configured":
                raise ValueError("Discord optional STT modes require stt.enabled")
            modes[guild_id] = mode
            logger.info("Discord voice STT disabled for guild %d", guild_id)
            return

        if mode == "openai_contextual":
            from speech.transcription.transcriber import _HAS_OPENAI, _resolve_openai_audio_client_config

            if not _HAS_OPENAI:
                raise ValueError("Discord contextual STT requires the OpenAI audio SDK")
            try:
                await asyncio.to_thread(_resolve_openai_audio_client_config)
            except Exception:  # health: allow BLE001 -- join errors appear in the text channel
                raise ValueError("Check the OpenAI audio route and credentials with 'hermes tools'") from None

        if mode == "openai_live_high":
            from plugins.platforms.discord.live_transcription import (
                DiscordLiveTranscriptionController,
                LiveTranscriptionConfig,
                resolve_openai_realtime_api_key,
            )

            live_config = LiveTranscriptionConfig.from_hermes_config(config)
            api_key = resolve_openai_realtime_api_key(config)
            replacement = DiscordLiveTranscriptionController(
                api_key=api_key,
                config=live_config,
            )
            if existing is not None:
                await existing.close()
            controllers[guild_id] = replacement
        elif existing is not None:
            controllers.pop(guild_id, None)
            await existing.close()
        modes[guild_id] = mode
        logger.info("Discord voice STT mode for guild %d: %s", guild_id, mode)

    async def _close_voice_stt_mode(self, guild_id: int) -> None:
        modes = getattr(self, "_voice_stt_modes", {})
        modes.pop(guild_id, None)
        controllers = getattr(self, "_voice_live_transcribers", {})
        controller = controllers.pop(guild_id, None)
        if controller is not None:
            await controller.close()

    def _voice_stt_admission(self, guild_id, receiver, controller, user_id, guild, tokens,
                             captured_for=_VOICE_BINDING_UNSET):
        """Capture operation-local identity; never resolve a replacement as the owner."""
        if captured_for is _VOICE_BINDING_UNSET:
            captured_for = getattr(self, "_voice_text_channels", {}).get(guild_id)
        capture_generation = getattr(self, "_voice_capture_generations", {}).get(guild_id, 0)
        def admitted():
            return (
                _read_runtime_stt_enabled()
                and getattr(self, "_voice_capture_generations", {}).get(guild_id, 0) == capture_generation
                and getattr(self, "_voice_text_channels", {}).get(guild_id) == captured_for
                and getattr(self, "_voice_receivers", {}).get(guild_id) is receiver
                and (controller is None or getattr(self, "_voice_live_transcribers", {}).get(guild_id) is controller)
                and self._is_allowed_user(str(user_id), guild=guild, is_dm=False)
                and bool(tokens)
                and all(receiver.stream_chunk_is_current(*token) for token in tokens)
            )
        return admitted

    async def _drain_voice_listener_pcm(
        self, *, guild_id: int, receiver: VoiceReceiver, stt_mode: str, guild, controller,
        chunks=None,
    ) -> None:
        """Drain admitted PCM only; never extract or commit another utterance."""
        if (getattr(self, "_voice_receivers", {}).get(guild_id) is not receiver
                or not _read_runtime_stt_enabled()):
            return
        if chunks is None:
            chunks = receiver.drain_stream_chunks()
        if stt_mode == "openai_live_high" and controller is not None:
            per_user = defaultdict(list)
            for capture, ssrc, generation, user_id, pcm in chunks:
                per_user[user_id].append((capture, ssrc, generation, user_id, pcm))
            for user_id, user_chunks in per_user.items():
                tokens = tuple(chunk[:4] for chunk in user_chunks)
                admit = self._voice_stt_admission(
                    guild_id, receiver, controller, user_id, guild, tokens)
                if not admit():
                    await controller.abort_user(user_id)
                    continue
                await controller.append_pcm48(
                    user_id, b"".join(chunk[4] for chunk in user_chunks), admit=admit)
                if not admit():
                    await controller.abort_user(user_id)

    @staticmethod
    def _take_live_utterances(receiver: VoiceReceiver, flush: bool):
        # A packet can arrive while the first append is suspended. Detach just
        # the completed recordings' tails under the same lock as packet ingress.
        discarded: set[int] = set()
        with receiver._lock:
            sources = receiver.snapshot_sources()
            completed = receiver.flush_pending() if flush else receiver.check_silence(discarded_users=discarded)
            finished = {user_id for user_id, _ in completed}
            tails = [chunk for chunk in receiver._stream_chunks
                     if chunk[3] in finished and chunk[1] not in receiver._buffers]
            if tails:
                receiver._discard_stream_chunks_locked({chunk[1] for chunk in tails})
        return sources, completed, discarded, tails

    async def _deliver_live_voice_batch(self, guild_id: int, batch) -> None:
        for controller, user_id, admit, prepared, waiter in batch:
            # The lexical owner cancels waiters exactly once, even during delivery cleanup.
            result = await asyncio.shield(waiter)
            await self._dispatch_live_voice_result(guild_id, user_id, result, admit)

    async def _close_live_voice_batch(self, batch, delivery=None) -> None:
        from plugins.platforms.discord.live_transcription import _bounded_teardown
        cleanup = getattr(self, "_voice_cleanup_tasks", None)
        if cleanup is None:
            self._voice_cleanup_tasks = cleanup = set()
        children = [entry[4] for entry in batch]
        if delivery is not None:
            children.append(delivery)
        for child in children:
            if not child.done():
                child.cancel()
        try:
            if children:
                await _bounded_teardown(set(children), cleanup)
        finally:
            retirements = {
                asyncio.create_task(controller._retire_prepared_utterance(user_id, prepared))
                for controller, user_id, admit, prepared, waiter in batch
                if not waiter.done() or waiter.cancelled()
            }
            batch.clear()
            if retirements:
                await _bounded_teardown(retirements, cleanup)

    async def _close_disabled_voice_stt(self, guild_id, receiver, controller) -> None:
        if not _read_runtime_stt_enabled():
            receiver.discard_pending()
            controllers = getattr(self, "_voice_live_transcribers", {})
            if controllers.get(guild_id) is controller:
                controllers.pop(guild_id, None)
            if controller is not None:
                await controller.close()

    async def _process_voice_listener_tick(
        self, *, guild_id: int, receiver: VoiceReceiver, stt_mode: str, guild,
        flush: bool = False, live_batch=None,
    ) -> None:
        """Seal the bounded extracted batch before its listener resumes PCM pumping."""
        controller = getattr(self, "_voice_live_transcribers", {}).get(guild_id)
        # Direct ticks and final flush own/await their batch here, without an ingress pump.
        owns_batch = flush or live_batch is None
        batch = live_batch if live_batch is not None and not flush else []
        try:
            await self._drain_voice_listener_pcm(
                guild_id=guild_id, receiver=receiver, stt_mode=stt_mode,
                guild=guild, controller=controller)
            if not _read_runtime_stt_enabled():
                return
            if getattr(self, "_voice_receivers", {}).get(guild_id) is not receiver:
                return
            # Bind the entire extracted batch before any STT await can move the channel.
            captured_for = getattr(self, "_voice_text_channels", {}).get(guild_id)
            if stt_mode == "openai_live_high" and controller is not None:
                sources, completed, discarded_users, tails = self._take_live_utterances(receiver, flush)
                for user_id in discarded_users:
                    await controller.abort_user(user_id)
                if tails:
                    await self._drain_voice_listener_pcm(
                        guild_id=guild_id, receiver=receiver, stt_mode=stt_mode,
                        guild=guild, controller=controller, chunks=tails)
            else:
                sources = receiver.snapshot_sources() if stt_mode != "configured" else {}
                completed = receiver.flush_pending() if flush else receiver.check_silence()
            for user_id, pcm_data in completed:
                if not _read_runtime_stt_enabled():
                    return
                if not self._is_allowed_user(str(user_id), guild=guild, is_dm=False):
                    if controller is not None:
                        await controller.abort_user(user_id)
                    continue
                # Leave-time flushing must not cancel its own inactivity task.
                if not flush and hasattr(self, "_voice_timeout_tasks"):
                    self._reset_voice_timeout(guild_id)
                if stt_mode == "configured":
                    if getattr(self, "_voice_receivers", {}).get(guild_id) is receiver:
                        await self._process_completed_voice_utterance(
                            guild_id, user_id, pcm_data, stt_mode=stt_mode,
                            captured_for=captured_for)
                    continue
                admit = self._voice_stt_admission(
                    guild_id, receiver, controller, user_id, guild, sources.get(user_id, ()),
                    captured_for=captured_for)
                if admit():
                    if stt_mode == "openai_live_high" and controller is not None:
                        prepared = await controller._prepare_utterance(
                            user_id, expected_source_bytes=len(pcm_data), admit=admit)
                        # Start each timeout after its SEND, not after later SENDs/deliveries.
                        waiter = asyncio.create_task(controller._wait_for_utterance(user_id, prepared))
                        batch.append((controller, user_id, admit, prepared, waiter))
                    else:
                        await self._process_completed_voice_utterance(
                            guild_id, user_id, pcm_data, stt_mode=stt_mode, admit=admit,
                            captured_for=captured_for)
                elif controller is not None:
                    await controller.abort_user(user_id)
            if owns_batch:
                await self._deliver_live_voice_batch(guild_id, batch)
        finally:
            if owns_batch:
                await self._close_live_voice_batch(batch)
            await self._close_disabled_voice_stt(guild_id, receiver, controller)

    async def _revoke_voice_stt_user(self, guild_id: int, user_id: int) -> None:
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None:
            receiver.unmap_user(user_id)
        controller = self._voice_live_transcribers.get(guild_id)
        if controller is not None:
            await controller.abort_user(user_id)

    async def _retire_voice_listener(self, listen_task: asyncio.Task | None) -> bool:
        if not listen_task:
            return True
        listen_task.cancel()
        if inspect.isawaitable(listen_task):
            from plugins.platforms.discord.live_transcription import _bounded_teardown
            cleanup = getattr(self, "_voice_cleanup_tasks", None)
            if cleanup is None:
                self._voice_cleanup_tasks = cleanup = set()
            await _bounded_teardown({listen_task}, cleanup)
            return listen_task.done()
        return True

    async def _discard_disconnected_voice_runtime(self, guild_id: int) -> None:
        calls = getattr(self, "_voice_live_calls", None)
        if calls is not None and calls.has_session(guild_id):
            await asyncio.to_thread(calls.stop, guild_id)
        listen_task = self._voice_listen_tasks.pop(guild_id, None)
        await self._retire_voice_listener(listen_task)
        receiver = self._voice_receivers.pop(guild_id, None)
        if receiver is not None:
            receiver.stop()
        await self._close_voice_stt_mode(guild_id)
        if getattr(self, "_voice_mixers", None) is not None:
            self._voice_mixers.pop(guild_id, None)
        self._voice_clients.pop(guild_id, None)
        timeout_task = self._voice_timeout_tasks.pop(guild_id, None)
        if timeout_task is not None:
            timeout_task.cancel()
        self._voice_text_channels.pop(guild_id, None)
        self._voice_sources.pop(guild_id, None)

    async def _dispatch_voice_transcript(
        self,
        guild_id: int,
        user_id: int,
        transcript: str,
        *,
        model: str | None = None,
    ) -> None:
        """Filter and dispatch one completed voice transcript."""

        transcript = str(transcript or "").strip()
        if not transcript or self._voice_hallucination(transcript, model):
            return
        logger.info(
            "Voice transcript received (guild=%d user=%d chars=%d)",
            guild_id,
            user_id,
            len(transcript),
        )
        if self._voice_input_callback:
            await self._voice_input_callback(
                guild_id=guild_id,
                user_id=user_id,
                transcript=transcript,
            )

    async def _process_completed_voice_utterance(
        self,
        guild_id: int,
        user_id: int,
        pcm_data: bytes,
        *,
        stt_mode: str,
        admit: Optional[Callable[[], bool]] = None,
        captured_for: int | None = _VOICE_BINDING_UNSET,
    ) -> None:
        """Finalize a Live turn or delegate to the existing file pipeline."""
        if not _read_runtime_stt_enabled() or (admit is not None and not admit()):
            return
        if stt_mode != "openai_live_high":
            if stt_mode == "configured":
                await self._process_voice_input(guild_id, user_id, pcm_data, captured_for)
            elif admit is None:
                await self._process_voice_input(guild_id, user_id, pcm_data, stt_mode=stt_mode)
            else:
                await self._process_voice_input(
                    guild_id, user_id, pcm_data, stt_mode=stt_mode,
                    admit=admit, captured_for=captured_for,
                )
            return

        controller = getattr(self, "_voice_live_transcribers", {}).get(guild_id)
        if controller is None:
            logger.warning(
                "Discord Live STT controller missing for guild %d; dropping turn",
                guild_id,
            )
            return
        if admit is None:
            receiver = getattr(self, "_voice_receivers", {}).get(guild_id)
            if receiver is None:
                return
            guild = self._client.get_guild(guild_id) if self._client is not None else None
            admit = self._voice_stt_admission(
                guild_id, receiver, controller, user_id, guild,
                receiver.snapshot_sources().get(user_id, ()))
        if not admit():
            await controller.abort_user(user_id)
            return
        result = await controller.finish_utterance(
            user_id,
            expected_source_bytes=len(pcm_data),
            admit=admit,
        )
        await self._dispatch_live_voice_result(guild_id, user_id, result, admit)

    async def _dispatch_live_voice_result(self, guild_id, user_id, result, admit) -> None:
        """Keep both direct and batched results on the authorized gateway callback path."""
        if not result.get("success"):
            # Fail closed. A paid fallback is never selected implicitly.
            logger.warning("Discord Live STT turn failed for guild %d user %d", guild_id, user_id)
            return
        if not admit():
            return
        await self._dispatch_voice_transcript(
            guild_id,
            user_id,
            result.get("transcript", ""),
        )

    # UDP keepalive interval; Discord drops the UDP route after ~60s of silence.
    _KEEPALIVE_INTERVAL = 15

    def discard_pending_voice_input(self, guild_id: int) -> None:
        """Drop speech the receiver holds but has not emitted, before the text binding moves: audio
        captured for the old conversation must never be stamped with the new one (#130311)."""
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None:
            receiver.discard_pending()
        controller = getattr(self, "_voice_live_transcribers", {}).get(guild_id)
        if controller is not None:
            invalidate = getattr(controller, "invalidate_pending", None)
            if callable(invalidate):
                invalidate()

    async def _process_configured_voice_tick(self, guild_id, receiver, guild):
        """Keep the default listener's native extraction and dispatch order."""
        completed = receiver.check_silence()
        captured_for = self._voice_text_channels.get(guild_id)
        for user_id, pcm_data in completed:
            if self._is_allowed_user(str(user_id), guild=guild, is_dm=False):
                self._reset_voice_timeout(guild_id)
                await self._process_voice_input(guild_id, user_id, pcm_data, captured_for)

    async def _voice_listen_loop(self, guild_id: int):
        """Periodically check for completed utterances and process them."""
        receiver = self._voice_receivers.get(guild_id)
        if not receiver:
            return
        stt_mode = getattr(self, "_voice_stt_modes", {}).get(
            guild_id,
            "configured",
        )
        last_keepalive = time.monotonic()
        batch = []
        delivery = None
        controller = None
        try:
            while receiver._running:
                calls = getattr(self, "_voice_live_calls", None)
                rt = calls if stt_mode == "configured" and calls is not None and calls.has_session(guild_id) else None
                if rt is not None and rt.session(guild_id) is None:
                    # Reconnects exhausted: reclaim threads and fall back to the classic
                    # silence-detection + STT path.
                    await asyncio.to_thread(rt.stop, guild_id)
                    rt = None
                # Grok Voice streams continuously into server-side VAD, so it polls fast; the
                # classic path only needs silence granularity.
                await asyncio.sleep(0.05 if rt is not None else 0.2)
                now = time.monotonic()
                if now - last_keepalive >= self._KEEPALIVE_INTERVAL:
                    last_keepalive = now
                    try:
                        vc = self._voice_clients.get(guild_id)
                        if vc and vc.is_connected():
                            vc._connection.send_packet(b'\xf8\xff\xfe')
                    except Exception:  # health: allow BLE001 -- Discord keepalive errors must not stop capture
                        logger.debug("Voice UDP keepalive failed")

                if rt is not None:
                    self.voice_call_transport.feed(guild_id, receiver)
                    continue

                _vc_guild = self._client.get_guild(guild_id) if self._client is not None else None
                if delivery is not None:
                    if not delivery.done():
                        if (not _read_runtime_stt_enabled()
                                or self._voice_receivers.get(guild_id) is not receiver
                                or self._voice_live_transcribers.get(guild_id) is not controller):
                            break
                        # Existing receiver caps still apply. Later phrases can coalesce
                        # until this batch is delivered; there is no independent turn queue.
                        await self._drain_voice_listener_pcm(
                            guild_id=guild_id, receiver=receiver, stt_mode=stt_mode,
                            guild=_vc_guild, controller=controller)
                        continue
                    await delivery
                    await self._close_live_voice_batch(batch, delivery)
                    delivery = None
                if stt_mode == "configured":
                    await self._process_configured_voice_tick(guild_id, receiver, _vc_guild)
                    continue
                controller = getattr(self, "_voice_live_transcribers", {}).get(guild_id)
                tick_kwargs: dict[str, Any] = {}
                if stt_mode == "openai_live_high":
                    tick_kwargs["live_batch"] = batch
                await self._process_voice_listener_tick(
                    guild_id=guild_id,
                    receiver=receiver,
                    stt_mode=stt_mode,
                    guild=_vc_guild,
                    **tick_kwargs,
                )
                if batch:
                    # At most four waiters, from the receiver's existing four-buffer cap.
                    # Every admitted record is already sealed before this task can pump PCM.
                    delivery = asyncio.create_task(self._deliver_live_voice_batch(guild_id, batch))
        except asyncio.CancelledError:
            pass
        except Exception as e:  # health: allow BLE001 -- listener boundary must isolate transport and provider failures
            logger.error("Voice listen loop failed (%s)", type(e).__name__)
        finally:
            await self._close_live_voice_batch(batch, delivery)
            await self._close_disabled_voice_stt(guild_id, receiver, controller)

    async def _process_voice_input(
        self, guild_id: int, user_id: int, pcm_data: bytes,
        captured_for: int | None = _VOICE_BINDING_UNSET,
        *, stt_mode: str = "configured",
        admit: Optional[Callable[[], bool]] = None,
    ):
        """Convert PCM -> WAV -> STT; reject a result if its text-channel binding moved."""
        if captured_for is _VOICE_BINDING_UNSET:
            captured_for = getattr(self, "_voice_text_channels", {}).get(guild_id)
        tmp_f = tempfile.NamedTemporaryFile(suffix=".wav", prefix="vc_listen_", delete=False)
        wav_path = tmp_f.name
        tmp_f.close()
        worker = None

        def cleanup(done=None):
            if done is not None and not done.cancelled():
                done.exception()  # A cancelled listener no longer awaits the worker.
            try:
                os.unlink(wav_path)
            except OSError:
                pass

        try:
            worker = asyncio.create_task(asyncio.to_thread(VoiceReceiver.pcm_to_wav, pcm_data, wav_path))
            await asyncio.shield(worker)
            if stt_mode == "openai_contextual":
                if not _read_runtime_stt_enabled() or (admit is not None and not admit()):
                    return
                worker = asyncio.create_task(asyncio.to_thread(
                    self._transcribe_voice_wav, wav_path, model="gpt-transcribe", provider="openai", source="discord",
                ))
            else:
                worker = asyncio.create_task(asyncio.to_thread(self._transcribe_voice_wav, wav_path))
            result = await asyncio.shield(worker)
            if not result.get("success"):
                if stt_mode == "openai_contextual" and not result.get("no_speech"):
                    logger.warning(
                        "Discord contextual STT failed for guild %d; check the OpenAI audio route "
                        "and credentials with 'hermes tools'", guild_id,
                    )
                return
            if admit is not None and not admit():
                return
            if getattr(self, "_voice_text_channels", {}).get(guild_id) != captured_for:
                logger.info("Dropping voice input from user %d: binding moved during transcription", user_id)
                return
            await self._dispatch_voice_transcript(
                guild_id, user_id, result.get("transcript", ""), model=result.get("model"),
            )
        except Exception as e:  # health: allow BLE001 -- isolate FFmpeg and provider failures without logging their payloads
            logger.warning("Voice input processing failed (%s)", type(e).__name__)
        finally:
            # Cancelling to_thread cannot stop ffmpeg writing the file or an SDK reading it.
            if worker is not None and not worker.done():
                worker.add_done_callback(cleanup)
            else:
                cleanup()
