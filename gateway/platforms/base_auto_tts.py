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
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from agent.i18n import t
from agent.redact_phone_policy import redact_for_chat_egress
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType

logger = logging.getLogger(__name__)


def platform_name(platform) -> str:
    """Normalize a Platform enum / raw string into a lowercase name."""
    value = getattr(platform, "value", platform)
    return str(value or "").lower()


def tts_caption_for(adapter, text_content: str, first: bool) -> Optional[str]:
    """The reply text when it rides along as the audio file's caption (first file, Telegram,
    ≤1024 chars) so it is not sent twice; ``None`` otherwise. Asked by the delivery loop
    BEFORE synthesis: with a caption the audio IS the text, without one the text goes first."""
    if first and adapter.platform == Platform.TELEGRAM and text_content and text_content[:1024] == text_content:
        return text_content
    return None


def build_auto_tts_output_path(platform) -> str:
    """Unique temp output path for gateway auto-TTS: ``.ogg`` for ``OPUS_VOICE_PLATFORMS``
    (the tool's ``_repair_ogg_container`` then guarantees real Opus bytes), else ``.mp3``.
    Platform-awareness lives HERE because ``_clear_session_env`` wipes the TTS tool's
    ``HERMES_SESSION_PLATFORM`` contextvar before the post-handler auto-TTS block runs.

    Platforms whose native voice bubbles require Ogg/Opus (``tools.tts_tool.OPUS_VOICE_PLATFORMS`` — the
    single source of truth) get an explicit ``.ogg`` path; the tool's central container repair
    (``_repair_ogg_container``) then guarantees real Ogg/Opus bytes for every provider, including MP3-only
    backends like Edge TTS. Everything else keeps the MP3 default. See #36685, #57049.
    """
    from tools.tts_tool import wants_opus_voice
    ext = "ogg" if wants_opus_voice(platform_name(platform)) else "mp3"
    audio_path = os.path.join(
        tempfile.gettempdir(), "hermes_voice", f"tts_reply_{uuid.uuid4().hex[:12]}.{ext}")
    os.makedirs(os.path.dirname(audio_path), exist_ok=True)
    return audio_path


def wants_auto_tts(adapter, event: MessageEvent, session_key: str, interrupt_event: asyncio.Event,
                   text_content: str, media_files: list) -> bool:
    """Auto-TTS on voice input (voice-first), gated by /voice or voice.auto_tts;
    skipped when streaming TTS already delivered audio this turn or the reply carries audio
    (an image or a file still speaks)."""
    from gateway.platforms.base import _AUDIO_EXTS  # lazy: base imports this module's helpers
    generation = getattr(interrupt_event, "_hermes_run_generation", None)
    return bool(
        adapter._should_auto_tts_for_chat(event.source.chat_id)
        and event.message_type == MessageType.VOICE
        and text_content and not any(os.path.splitext(p)[1].lower() in _AUDIO_EXTS for p, _ in media_files)
        and not event.voice_reply_consumed
        and not adapter._streaming_tts_turn_completed(session_key, generation, event=event))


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


async def _attempt(adapter, text_content: str, output_path_for) -> tuple[list[str], Optional[str], Optional[str]]:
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
        paths, error = await asyncio.to_thread(_synthesize, adapter, speech_text, requested_path)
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
        from gateway.platforms.base import _thread_metadata_for_source  # lazy: cycle, see wants_auto_tts
        reason = redact_for_chat_egress(" ".join(str(error).split()))[:300]
        metadata = {**(_thread_metadata_for_source(source) or {}), "_interim_send": True}
        result = await adapter.emit_warning(chat_id, t("gateway.voice.reply_failed", error=reason),
                                            metadata=metadata, logical_platform=source.platform)
        if result is not None and not result.success:
            told.discard(chat_id)  # not delivered: the next failure tries again
    except Exception as e:
        told.discard(chat_id)
        logger.warning("[%s] voice reply failure notice not delivered: %s", adapter.name, e, exc_info=True)
