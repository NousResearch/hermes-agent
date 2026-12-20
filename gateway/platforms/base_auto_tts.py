"""Post-handler auto-TTS synthesis for ``BasePlatformAdapter`` (voice reply to a voice note).

Runs after the message handler returned, so the routed profile's secret scope that wrapped the
turn is gone. Under a multiplexed gateway an unscoped provider read (``GEMINI_BASE_URL``, a plugin
provider's key in ``is_available``) raises ``UnscopedSecretError`` and the voice reply is lost, so
synthesis re-enters the scope of the profile that serves ``source`` (#145151).
"""

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from typing import Optional

from agent.daemon_pool import DaemonThreadPoolExecutor
from agent.i18n import t
from agent.redact_phone_policy import redact_for_chat_egress
from gateway.config import Platform
from gateway.platforms.base import _AUDIO_EXTS, _reply_anchor_for_event, _thread_metadata_for_source, build_auto_tts_output_path
from gateway.platforms.event import MessageEvent, MessageType

logger = logging.getLogger(__name__)

# Give normal synthesis and upload time to finish without withholding a ready answer indefinitely.
# This is an outgoing-work budget, not a limit on how long the recording can play.
AUDIO_FIRST_TIMEOUT_SECONDS = 25.0

# A wedged provider must not consume workers needed to send text or keep shutdown waiting.
_speech_pool = DaemonThreadPoolExecutor(max_workers=4, thread_name_prefix="audio-first")


class _AudioFirstOutput:
    """Own one request's files until both the synthesizer and the delivery caller are done."""

    def __init__(self):
        self._directory: Optional[str] = None
        self._lock = Lock()
        self._running = self._closed = False

    async def synthesize(self, adapter, text: str, output_path: str) -> tuple[list[str], Optional[str]]:
        path = Path(output_path)
        self._directory = tempfile.mkdtemp(prefix="audio-first-", dir=path.parent)
        return await asyncio.get_running_loop().run_in_executor(
            _speech_pool, self._run, adapter, text, str(Path(self._directory) / path.name),
        )

    def _run(self, adapter, text, path):
        with self._lock:
            if self._closed:
                raise asyncio.CancelledError
            self._running = True
        try:
            return _synthesize(adapter, text, path)
        finally:
            with self._lock:
                self._running = False
                abandoned = self._closed
            if abandoned:
                self._cleanup()

    def close(self) -> None:
        # Cancelling to_thread frees the caller, not a provider still writing on its worker.
        with self._lock:
            self._closed = True
            idle = not self._running
        if idle:
            self._cleanup()

    def _cleanup(self) -> None:
        if self._directory is not None:
            try:
                shutil.rmtree(self._directory)
            except OSError:
                logger.warning("Could not remove audio-first speech output", exc_info=True)


async def deliver_audio_first(adapter, event, synthesize, play) -> bool:
    """Share one deadline across synthesis and every native upload, never across answer delivery."""
    output = _AudioFirstOutput()
    budget = asyncio.timeout(AUDIO_FIRST_TIMEOUT_SECONDS)
    results = []
    paths = []
    try:
        async with budget:
            paths, error = await synthesize(output)
            if paths:
                await play(paths, results.append)
    except Exception as exc:  # speech must not hold back or replace the written answer
        if budget.expired():
            error = "speech took too long"
        else:
            logger.warning("[%s] Audio-first voice reply failed: %s", adapter.name, exc, exc_info=True)
            error = str(exc) or "speech could not be delivered"
    finally:
        output.close()
    confirmed = uncertain = False
    for result in results:
        raw = result.raw_response
        if isinstance(raw, Mapping) and (raw.get("ambiguous") or raw.get("delivery_uncertain")):
            uncertain = True  # No notice or streak reset for a possibly delivered upload.
        elif result.success and result.message_id:
            confirmed = True
        elif result.error and error is None:
            error = result.error
    if confirmed:
        await report_voice_reply(adapter, event.source, None)
    elif not uncertain and (error is not None or paths):
        # Send diagnostics after the written answer; Telegram serializes sends per chat.
        event.audio_first_error = error or "speech could not be delivered"
    return confirmed


async def report_audio_first_failure(adapter, event) -> None:
    if error := getattr(event, "audio_first_error", None):
        event.audio_first_error = None
        try:
            async with _profile_scope(adapter, event.source):
                await report_voice_reply(adapter, event.source, error)
        except Exception:
            logger.warning("[%s] Audio-first failure notice skipped", adapter.name, exc_info=True)


def telegram_audio_first(user_config: dict) -> bool:
    """Layout only; callers still apply their normal auto-TTS eligibility rules."""
    voice = user_config.get("voice")
    return isinstance(voice, dict) and voice.get("reply_layout") == "audio_first"


def holds_streamed_text(runner, source, message_type, user_config: dict) -> bool:
    """Whether a Telegram audio-first turn must keep its answer text until the voice note is sent."""
    return (source.platform == Platform.TELEGRAM and telegram_audio_first(user_config)
            and runner._reply_will_be_spoken(source, message_type))


def telegram_audio_first_anchor(event: MessageEvent) -> Optional[str]:
    """Keep explicit redirects, but quote the producing request in Telegram forum topics too."""
    if event.ledger_message_id and str(event.ledger_message_id) != str(event.message_id):
        # The legacy recursive drain can return a later answer through the opener's event.
        # Its ledger ID is not enough to reconstruct that turn's Telegram routing.
        return None
    anchor = _reply_anchor_for_event(event)
    if anchor is None and not event.internal and event.source.thread_id:
        return event.message_id
    return anchor


def uses_telegram_audio_first(adapter, source) -> bool:
    if adapter.platform != Platform.TELEGRAM:
        return False
    from gateway.run import _load_gateway_config

    with adapter._media_delivery_scope(source):
        return telegram_audio_first(_load_gateway_config())


async def play_tts_file(adapter, event, text_content, path, first, metadata, record_delivery) -> bool:
    """Play one synthesized file. True only if its caption carried the original reply."""
    caption = None
    if first and adapter.platform == Platform.TELEGRAM and text_content and len(text_content) <= 1024:
        caption = text_content
    result = await adapter.play_tts(chat_id=event.source.chat_id, audio_path=path,
                                    caption=caption, metadata=metadata)
    record_delivery(result)
    return bool(caption and getattr(result, "success", False))


async def play_audio_first_voice(adapter, event, paths, metadata, record_delivery, *, anchor):
    if not anchor:
        return  # No native request we can safely quote; the text still goes out.
    metadata = {**(metadata or {}), "notify": True, "_telegram_audio_first": True}
    for path in paths:
        record_delivery(await adapter.send_voice(chat_id=event.source.chat_id, audio_path=path,
                                                 reply_to=anchor, metadata=metadata))


async def deliver_auto_tts(adapter, event, text_content, metadata, record_delivery, *, audio_first: bool) -> tuple[bool, bool]:
    """Play narration before final text. Return (audio prepared or delivered, text captioned)."""
    if audio_first:
        delivered = not event.audio_first_runner_attempted and await _deliver_adapter_audio_first(
            adapter, event, text_content, metadata, record_delivery)
        return delivered, False
    paths, requested_path = await adapter._synthesize_auto_tts(text_content, event.source)
    captioned = False
    for index, path in enumerate(paths):
        try:
            captioned |= await play_tts_file(adapter, event, text_content, path, index == 0, metadata, record_delivery)
        finally:
            with contextlib.suppress(OSError):
                os.remove(path)
    if not paths and requested_path is not None:
        with contextlib.suppress(OSError):
            os.remove(requested_path)
    return bool(paths), captioned


async def _deliver_adapter_audio_first(adapter, event, text_content, metadata, record_delivery, *, anchor=None) -> bool:
    anchor = anchor or telegram_audio_first_anchor(event)
    if not anchor:
        return False

    async def synthesize(output):
        paths, _, error = await _attempt(adapter, text_content, build_auto_tts_output_path, output=output)
        return paths, error

    async def play(paths, record_native):
        def record(result):
            record_native(result)
            record_delivery(result)

        await play_audio_first_voice(adapter, event, paths, metadata, record, anchor=anchor)

    try:
        async with _profile_scope(adapter, event.source):
            return await deliver_audio_first(adapter, event, synthesize, play)
    except Exception as scope_err:
        logger.warning("[%s] Audio-first auto-TTS failed: %s", adapter.name, scope_err, exc_info=True)
        return False


async def _narrate_queued_first(runner, turn, response, source, text_content, metadata, anchor):
    if not (turn and anchor and source.platform == Platform.TELEGRAM):
        return None
    ctx, final, raw_result = turn
    if (not telegram_audio_first(ctx.user_config) or final.get("failed") or ctx.voice_consult_turn
            or not isinstance(raw_result, dict) or "_queued_audio_first_attempt" in raw_result):
        return None
    live = runner._delivery_adapter_for(source)
    if (live is None or live.platform != Platform.TELEGRAM
            or live._streaming_tts_turn_completed(ctx.session_key, ctx.run_generation)):
        return None
    event = MessageEvent(text="", source=source, message_id=ctx.inbound_message_id,
                         message_type=MessageType.VOICE if ctx.voice_turn else MessageType.TEXT)
    # This lane owns both kinds of input; there is no Base auto-TTS for the opener.
    if (not runner._should_send_voice_reply(event, text_content, final.get("messages") or [], already_sent=True)
            or any(os.path.splitext(path)[1].lower() in _AUDIO_EXTS for path, _ in live.extract_media(response)[0])):
        return None
    await _deliver_adapter_audio_first(live, event, text_content, metadata, lambda _: None, anchor=anchor)
    error = event.audio_first_error
    raw_result["_queued_audio_first_attempt"] = redact_for_chat_egress(" ".join(error.split()))[:300] if error else None
    return live, event, raw_result


async def send_queued_final_with_audio(runner, turn, response, adapter, source, text_content, metadata,
                                       event_message_id, session_key, inbound_message_id):
    """Narrate a legacy queued first answer before its normal, ledgered written send."""
    narration = None
    try:
        narration = await _narrate_queued_first(runner, turn, response, source, text_content, metadata, event_message_id)
    except Exception:
        logger.warning("Queued audio-first preparation failed; delivering text", exc_info=True)
    result = await runner._send_queued_final_text(adapter, source, text_content, metadata, event_message_id,
                                                  session_key, inbound_message_id)
    if narration is not None and getattr(result, "success", False):
        live, event, raw_result = narration
        raw_result["_queued_audio_first_attempt"] = None
        await report_audio_first_failure(live, event)
    return result


def suppress_queued_audio_first_completion(adapter, event, result) -> bool:
    if "_queued_audio_first_attempt" in result:
        # Recursion may bail out and return the opener. Never replay its voice; if text was
        # refused, let the completion path own the fallback and its after-answer notice.
        event.audio_first_runner_attempted = True
        event.audio_first_error = result["_queued_audio_first_attempt"]
    elif "queued_terminal_inbound_id" in result and adapter is not None and uses_telegram_audio_first(adapter, event.source):
        # The terminal answer belongs to a different turn. #64752 owns the reply-anchor fix.
        event.audio_first_runner_attempted = True
    return event.audio_first_runner_attempted


def _profile_scope(adapter, source) -> contextlib.AbstractAsyncContextManager:
    """The runner's secret-hydrating scope for ``source``; a no-op without a runner."""
    resolve = getattr(getattr(adapter, "gateway_runner", None), "_async_profile_scope_for_source", None)
    if not callable(resolve) or source is None:
        return contextlib.nullcontext()
    return resolve(source)


def _synthesize(adapter, text: str, output_path: str) -> tuple[list[str], Optional[str]]:
    """Worker-thread half: run the TTS tool -> ``(existing files, None)`` or ``([], why it failed)``."""
    from tools.tts_tool import text_to_speech_tool
    tts_data = json.loads(text_to_speech_tool(text=text, output_path=output_path))
    if not tts_data.get("success", True):
        error = tts_data.get("error") or "unknown tool error"
        logger.warning("[%s] Auto-TTS failed: %s", adapter.name, error)
        return [], error
    raw_tts_paths = tts_data.get("file_paths") or [tts_data.get("file_path")]
    paths = [str(path) for path in raw_tts_paths if path and Path(path).exists()]
    return paths, None if paths else "the speech engine wrote no audio file"


async def _attempt(adapter, text_content: str, output_path_for, *, output: Optional[_AudioFirstOutput] = None
                   ) -> tuple[list[str], Optional[str], Optional[str]]:
    """``(paths, requested_path, error)``: audio, or why there is none; ``([], None, None)`` when the
    reply has nothing speakable (neither a failure nor a recovery)."""
    requested_path = None
    try:
        from tools.tts_tool import check_tts_requirements
        if not check_tts_requirements():  # a dropped voice reply is never silent (#151261)
            logger.warning("[%s] Auto-TTS skipped: TTS provider requirements not met", adapter.name)
            return [], None, "no text-to-speech provider is available"
        speech_text = adapter.prepare_tts_text(text_content)
        if not speech_text:
            logger.debug("[%s] Auto-TTS skipped: nothing speakable after markdown cleanup", adapter.name)
            return [], None, None
        requested_path = output_path_for(adapter.platform)
        if output is None:
            paths, error = await asyncio.to_thread(_synthesize, adapter, speech_text, requested_path)
        else:
            paths, error = await output.synthesize(adapter, speech_text, requested_path)
        return paths, requested_path, error
    except Exception as tts_err:  # an auto voice reply never fails the text reply it accompanies
        logger.warning("[%s] Auto-TTS failed: %s", adapter.name, tts_err, exc_info=True)
        return [], requested_path, str(tts_err) or type(tts_err).__name__


async def synthesize_auto_tts(adapter, text_content: str, source, output_path_for) -> tuple[list[str], Optional[str]]:
    """``(existing_paths, requested_path)``; empty/None on failure (logged, never raised, and the chat
    is told once why its voice reply is missing). ``output_path_for(platform)`` builds the
    platform-aware temp path (``.ogg`` for Opus platforms)."""
    paths: list[str] = []
    requested_path = None
    try:
        async with _profile_scope(adapter, source):  # the notice renders + masks in this profile too
            paths, requested_path, error = await _attempt(adapter, text_content, output_path_for)
            if paths or error is not None:
                await report_voice_reply(adapter, source, error)
    except Exception as scope_err:  # entering the routed scope failed: same contract, never raised
        logger.warning("[%s] Auto-TTS failed: %s", adapter.name, scope_err, exc_info=True)
    return paths, requested_path


async def report_voice_reply(adapter, source, error: Optional[str]) -> None:
    """Tell the chat ONCE per failure streak why its voice reply is missing (a rejected key fails
    every reply the same way; the text reply stands); ``error=None`` (audio produced) re-arms it.
    A channel diagnostic: ``emit_warning`` honours ``display.suppress_warning_notifications``, the
    send is interim (never closes a stream), the reason is egress-redacted and capped, and a notice
    that did not go out is retried on the next failure. Never raises: the text reply must go out."""
    if source is None:
        return
    chat_id = str(source.chat_id)
    # Per adapter (one bot/profile), created on first use: base.py's __init__ is at its size cap.
    told = adapter.__dict__.setdefault("_voice_reply_failure_told", set())
    if error is None or chat_id in told:
        if error is None:
            told.discard(chat_id)
        return
    told.add(chat_id)
    try:
        reason = redact_for_chat_egress(" ".join(str(error).split()))[:300]
        metadata = {**(_thread_metadata_for_source(source) or {}), "_interim_send": True}
        result = await adapter.emit_warning(chat_id, t("gateway.voice.reply_failed", error=reason),
                                            metadata=metadata, logical_platform=source.platform)
        if result is not None and not result.success:
            told.discard(chat_id)  # not delivered: the next failure tries again
    except Exception as e:
        told.discard(chat_id)
        logger.warning("[%s] voice reply failure notice not delivered: %s", adapter.name, e, exc_info=True)
