"""Post-handler auto-TTS for ``BasePlatformAdapter``: synthesis of the voice reply to a voice note,
and delivery of a spoken reply's audio together with the chat text sent beside it.

Runs after the message handler returned, so the routed profile's secret scope that wrapped the
turn is gone. Under a multiplexed gateway an unscoped provider read (``GEMINI_BASE_URL``, a plugin
provider's key in ``is_available``) raises ``UnscopedSecretError`` and the voice reply is lost, so
synthesis re-enters the scope of the profile that serves ``source`` (#145151). The spoken-text
hooks run in that scope too, so they see the routed profile's plugins.
"""

import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

from agent.i18n import t
from agent.redact_phone_policy import redact_for_chat_egress
from gateway.platforms.base import _thread_metadata_for_source

logger = logging.getLogger(__name__)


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


def _hook_identity(adapter, session_key: str) -> dict[str, str]:
    """``platform`` / ``session_id`` kwargs for the spoken-text hooks."""
    peek = getattr(getattr(adapter, "_session_store", None), "peek_session_id", None)
    session_id = None
    with contextlib.suppress(Exception):  # a store hiccup must not cost the voice reply
        session_id = peek(session_key) if callable(peek) and session_key else None
    return {"platform": str(getattr(adapter.platform, "value", adapter.platform)),
            "session_id": session_id if isinstance(session_id, str) else ""}


async def _attempt(adapter, text_content: str, output_path_for, session_key: str = "") -> tuple[list[str], Optional[str], Optional[str]]:
    """``(paths, requested_path, error)``: audio, or why there is none; ``([], None, None)`` when the
    reply has nothing speakable (neither a failure nor a recovery)."""
    requested_path = None
    try:
        from tools.tts_spoken_text_hook import apply_spoken_text_hook
        from tools.tts_tool import check_tts_requirements
        if not check_tts_requirements():  # a dropped voice reply is never silent (#151261)
            logger.warning("[%s] Auto-TTS skipped: TTS provider requirements not met", adapter.name)
            return [], None, "no text-to-speech provider is available"
        speech_text = adapter.prepare_tts_text(text_content)
        if speech_text:
            identity = _hook_identity(adapter, session_key)
            speech_text = await asyncio.to_thread(
                apply_spoken_text_hook, speech_text, surface="auto_tts",
                platform=identity["platform"], session_id=identity["session_id"])
        if not speech_text:
            logger.debug("[%s] Auto-TTS skipped: nothing speakable after markdown cleanup", adapter.name)
            return [], None, None
        requested_path = output_path_for(adapter.platform)
        paths, error = await asyncio.to_thread(_synthesize, adapter, speech_text, requested_path)
        return paths, requested_path, error
    except Exception as tts_err:  # an auto voice reply never fails the text reply it accompanies
        logger.warning("[%s] Auto-TTS failed: %s", adapter.name, tts_err, exc_info=True)
        return [], requested_path, str(tts_err) or type(tts_err).__name__


async def synthesize_auto_tts(adapter, text_content: str, source, output_path_for, session_key: str = "") -> tuple[list[str], Optional[str]]:
    """``(existing_paths, requested_path)``; empty/None on failure (logged, never raised, and the chat
    is told once why its voice reply is missing). ``output_path_for(platform)`` builds the
    platform-aware temp path (``.ogg`` for Opus platforms)."""
    paths: list[str] = []
    requested_path = None
    try:
        async with _profile_scope(adapter, source):  # the notice renders + masks in this profile too
            paths, requested_path, error = await _attempt(adapter, text_content, output_path_for, session_key)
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


class SpokenReplyText:
    """Chat text of a reply the gateway also speaks. ``display`` is the text after
    ``transform_spoken_display_text``: the Telegram caption, and the text send once the audio is
    out. ``after_delivery()`` is the original reply instead while an auto-TTS file has not
    reached the chat, so a plugin that hides the text never costs the user both audio and text."""

    def __init__(self, original: str, display: str, audio_files: int, record_delivery: Callable) -> None:
        self.display = display
        self._original, self._undelivered, self._record_delivery = original, audio_files, record_delivery

    def record_delivery(self, result: Any) -> None:
        """``record_delivery`` for the ``_play_tts_file`` calls: also counts the files that went out."""
        self._record_delivery(result)
        self._undelivered -= bool(getattr(result, "success", False))

    def after_delivery(self) -> str:
        return self._original if self._undelivered > 0 else self.display


async def reply_text_after_speech(adapter, event, session_key: str, text_content: str, tts_paths: list[str],
                                  record_delivery: Callable) -> SpokenReplyText:
    """The chat text (and Telegram caption) for a reply Hermes also spoke — auto-TTS audio, or
    the runner's delivered voice reply — after ``transform_spoken_display_text``; unchanged
    otherwise."""
    from tools.tts_spoken_text_hook import apply_spoken_display_text_hook
    display = text_content
    surface = "auto_tts" if tts_paths else "voice_reply" if getattr(event, "_voice_reply_sent", False) else ""
    if surface:
        async with _profile_scope(adapter, event.source):
            display = await asyncio.to_thread(
                apply_spoken_display_text_hook, text_content, surface=surface, **_hook_identity(adapter, session_key))
    return SpokenReplyText(text_content, display, len(tts_paths), record_delivery)


async def play_spoken_reply(adapter, event, session_key: str, text_content: str, tts_paths: list[str],
                            metadata: dict, record_delivery: Callable) -> tuple[str, bool]:
    """Play the auto-TTS files (each removed afterwards) -> ``(chat text to send, caption_delivered)``.
    ``caption_delivered`` is True when the text rode along as the first file's Telegram caption. The
    chat text is the original reply unless every file reached the chat. A runner voice reply that
    already went out is counted as a delivery: without that, a plugin returning ``""`` would skip
    the text send and the turn would report FAILURE even though the voice note arrived."""
    reply = await reply_text_after_speech(adapter, event, session_key, text_content, tts_paths, record_delivery)
    caption_delivered = False
    for index, path in enumerate(tts_paths):
        try:
            caption_delivered |= await adapter._play_tts_file(
                event, reply.display, path, index == 0, metadata, reply.record_delivery)
        finally:
            with contextlib.suppress(OSError):
                os.remove(path)
    if not tts_paths and getattr(event, "_voice_reply_sent", False):
        from gateway.platforms.base import SendResult
        record_delivery(SendResult(success=True))
    return reply.after_delivery(), caption_delivered
