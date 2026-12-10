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
    skipped when streaming TTS already delivered audio this turn."""
    generation = getattr(interrupt_event, "_hermes_run_generation", None)
    return bool(
        adapter._should_auto_tts_for_chat(event.source.chat_id)
        and event.message_type == MessageType.VOICE and text_content and not media_files
        and not adapter._streaming_tts_turn_completed(session_key, generation, event=event))


def _profile_scope(adapter, source) -> contextlib.AbstractAsyncContextManager:
    """The runner's secret-hydrating scope for ``source``; a no-op without a runner."""
    resolve = getattr(getattr(adapter, "gateway_runner", None), "_async_profile_scope_for_source", None)
    if not callable(resolve) or source is None:
        return contextlib.nullcontext()
    return resolve(source)


def _synthesize(text: str, output_path: str) -> list[str]:
    """Worker-thread half: run the TTS tool and keep the files it reports that exist."""
    from tools.tts_tool import text_to_speech_tool
    tts_data = json.loads(text_to_speech_tool(text=text, output_path=output_path))
    if not tts_data.get("success", True):
        return []
    raw_tts_paths = tts_data.get("file_paths") or [tts_data.get("file_path")]
    return [str(path) for path in raw_tts_paths if path and Path(path).exists()]


async def synthesize_auto_tts(adapter, text_content: str, source, output_path_for) -> tuple[list[str], Optional[str]]:
    """``(existing_paths, requested_path)``; empty/None on failure (logged, never raised).
    ``output_path_for(platform)`` builds the platform-aware temp path (``.ogg`` for Opus platforms)."""
    paths: list[str] = []
    requested_path = None
    try:
        from tools.tts_tool import check_tts_requirements
        async with _profile_scope(adapter, source):
            if not check_tts_requirements():  # a dropped voice reply is never silent (#151261)
                logger.warning("[%s] Auto-TTS skipped: TTS provider requirements not met", adapter.name)
            else:
                speech_text = adapter.prepare_tts_text(text_content)
                if not speech_text:
                    raise ValueError("Empty text after markdown cleanup")
                requested_path = output_path_for(adapter.platform)
                paths = await asyncio.to_thread(_synthesize, speech_text, requested_path)
    except Exception as tts_err:  # an auto voice reply never fails the text reply it accompanies
        logger.warning("[%s] Auto-TTS failed: %s", adapter.name, tts_err, exc_info=True)
    return paths, requested_path
