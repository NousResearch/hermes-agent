"""Native audio-file and video attachments for inbound messages (sibling of ``gateway/run_inbound.py``).

When the session's model takes audio/video natively (``agent.media_input.decide_media_input_mode``),
the clips are buffered per session key next to the native image paths and turned into wire parts at
``run_conversation`` (``agent.media_input.build_native_media_parts``, on the agent worker thread since it
runs ffmpeg). Otherwise, and for every clip that cannot be prepared, the existing path note stays.
Opted-in voice notes share the one-shot buffer but attach only to the current main request.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

from gateway.platforms.event import MessageType

logger = logging.getLogger("gateway.run")


def _session_route(runner, source, session_key: Optional[str], cfg: dict) -> tuple[str, str, str, str]:
    """``(provider, model, requested_provider, api_mode)`` the upcoming turn will use."""
    from agent.auxiliary_client import _read_main_model, _read_main_provider

    provider = model = requested = api_mode = ""
    try:
        turn_model, runtime_kwargs = runner._resolve_session_agent_runtime(
            source=source, session_key=session_key, user_config=cfg)
        rk = runtime_kwargs if isinstance(runtime_kwargs, dict) else {}
        model = turn_model.strip() if isinstance(turn_model, str) else ""
        provider, requested, api_mode = (str(rk.get(k) or "").strip() for k in ("provider", "requested_provider", "api_mode"))
    except Exception as exc:
        logger.debug("media_input: session runtime resolution failed, falling back to config: %s", exc, exc_info=True)
    return provider or _read_main_provider(), model or _read_main_model(), requested, api_mode


def _settle_video_kind(audio_file_paths: list[str], video_paths: list[str]) -> tuple[list[str], list[str]]:
    """Move audio-only ``.mp4``/``.webm``/``.mkv``… clips a client labelled ``video/*`` to the audio
    files (``agent.media_input.media_kind`` reads the streams), so they are not sent to frame extraction."""
    from agent.media_input import media_kind

    audio_only = [p for p in video_paths if media_kind(p) == "audio"]
    if not audio_only:
        return audio_file_paths, video_paths
    return [*audio_file_paths, *audio_only], [p for p in video_paths if p not in audio_only]


def _voice_config():
    from hermes_cli.config import load_config

    cfg = load_config()
    return cfg if (cfg.get("agent") or {}).get("native_voice_notes") is True else None


def _prepare_voice_note(runner, event, source, session_key, paths):
    from agent.media_input import can_send_voice_notes, prepare_audio
    from gateway.run_inbound_transcription import _dedupe_audio_paths, has_prepared_voice

    try:
        cfg = _voice_config()
        if cfg is None or has_prepared_voice(event, paths):
            return None
        model, route = runner._resolve_session_agent_runtime(
            source=source, session_key=session_key, user_config=cfg, record_notice=False)
        if can_send_voice_notes(route.get("provider"), model, cfg, api_mode=route.get("api_mode"),
                                requested_provider=route.get("requested_provider") or ""):
            return [part for path in _dedupe_audio_paths(paths) for part in prepare_audio(path).parts]
    except Exception:
        logger.debug("Voice note routing or preparation failed; using STT policy", exc_info=True)
    return None


async def transcribe_at_drain(runner, event) -> bool:
    # Defer opted-in notes to the follow-up's own profile and model selection, not the
    # preceding turn's. Steering and clarify still require text immediately.
    if not runner._pending_event_audio_paths(event):
        return False
    return event.message_type != MessageType.VOICE or await asyncio.to_thread(_voice_config) is None


async def route_inbound_voice(runner, event, source, session_key, message_text, paths):
    from agent.media_input import VOICE_NOTE_MARKER, VoiceNote
    if event.message_type == MessageType.VOICE:
        parts = await asyncio.to_thread(_prepare_voice_note, runner, event, source, session_key, paths)
        if parts:
            loop = asyncio.get_running_loop()

            def transcribe() -> str:
                # A late fallback runs on the agent worker. Echo on the adapter's own loop.
                enrich = runner._enrich_inbound_voice(event, source, "", paths)
                return asyncio.run_coroutine_threadsafe(enrich, loop).result()

            runner._session_state(session_key).persistent.native_media["voice"] = VoiceNote(parts, transcribe)
            return runner._prepend_media_prefix(VOICE_NOTE_MARKER, message_text)
    return await runner._enrich_inbound_voice(event, source, message_text, paths)


class GatewayInboundNativeMediaMixin:
    def _decide_media_input_modes(self, *, source=None, session_key: Optional[str] = None) -> tuple[str, str]:
        """``(audio_mode, video_mode)``, each ``"native"`` or ``"text"``, for the session's turn model."""
        try:
            from agent.media_input import decide_media_input_mode
            from hermes_cli.config import load_config

            cfg = load_config()
            provider, model, requested, api_mode = _session_route(self, source, session_key, cfg)
            audio, video = (decide_media_input_mode(kind, provider, model, cfg, requested_provider=requested,
                                                    api_mode=api_mode) for kind in ("audio", "video"))
            return audio, video
        except Exception as exc:
            logger.debug("media_input: decision failed, falling back to text: %s", exc, exc_info=True)
            return "text", "text"

    async def _route_inbound_native_media(
        self, source, session_key: str, audio_file_paths: list[str], video_paths: list[str],
    ) -> tuple[list[str], list[str]]:
        """Buffer the clips the model takes natively; returns the ``(audio, video)`` paths that still
        need a path note. The decision does blocking catalog I/O, so it runs off the event loop."""
        if not audio_file_paths and not video_paths:
            return audio_file_paths, video_paths
        if video_paths:  # a client's video/* MIME comes from the extension; the streams decide (ffprobe: off-loop)
            audio_file_paths, video_paths = await asyncio.to_thread(_settle_video_kind, audio_file_paths, video_paths)
        audio_mode, video_mode = await asyncio.to_thread(
            self._decide_media_input_modes, source=source, session_key=session_key)
        native_audio = list(audio_file_paths) if audio_mode == "native" else []
        native_video = list(video_paths) if video_mode == "native" else []
        if native_audio or native_video:
            self._session_state(session_key).persistent.native_media = {  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                "audio": native_audio, "video": native_video, "video_audio": audio_mode == "native"}
            logger.info("Media routing: native. %d audio file(s), %d video(s) will be attached inline.",
                        len(native_audio), len(native_video))
        return ([] if native_audio else audio_file_paths), ([] if native_video else video_paths)



def consume_native_media(runner, session_key: str) -> dict[str, Any]:
    """Take (and clear) the session's buffered native audio/video; ``{}`` when there is none."""
    peek = getattr(runner, "_peek_session_state", None)
    state = peek(session_key) if callable(peek) else None
    persistent = getattr(state, "persistent", None)
    media = dict(getattr(persistent, "native_media", None) or {})
    if media and persistent is not None:
        persistent.native_media = {}
    return media


def native_media_run_content(turn, message: Any, image_paths: list[str], media: dict[str, Any]):
    """The user turn's ``content`` with native images/audio/video, or the text (with a path note per
    clip that could not be prepared) when no media part survived. Runs on the agent worker thread."""
    from agent.media_input import build_native_media_parts

    audio, video = list(media.get("audio") or ()), list(media.get("video") or ())
    try:
        parts, skipped = build_native_media_parts(
            message, image_paths, audio_paths=audio, video_paths=video, video_audio=bool(media.get("video_audio", True)))
    except Exception as exc:  # never drop the attachments: fall back to the path notes
        # Exception text can carry the user's file paths: only the type at WARNING (gateway logs are shared).
        logger.warning("Native media attachment failed (%s), falling back to path notes", type(exc).__name__)
        logger.debug("Native media attachment failure detail", exc_info=True)
        parts, skipped = [], [(p, "it could not be prepared") for p in (*audio, *video)]
    if skipped:
        logger.warning("Native media attachment: skipped %d path(s)", len(skipped))
        logger.debug("Native media attachment skipped: %s", skipped)
    clips = [(p, r) for p, r in skipped if p in audio or p in video]
    if clips:
        note = turn._runner._prepend_inbound_media_file_notes(
            "", [p for p, _ in clips if p in audio], [p for p, _ in clips if p in video]).rstrip()
        note += "\n[Not attached natively: " + "; ".join(f"{os.path.basename(p)}: {r}" for p, r in clips) + "]"
        _notify_skipped(turn, clips)
        if parts and parts[0].get("type") == "text":
            parts = [{"type": "text", "text": f"{note}\n\n{parts[0]['text']}"}, *parts[1:]]
        message = f"{note}\n\n{message}"
    if any(isinstance(p, dict) and p.get("type") in ("image_url", "input_audio") for p in parts):
        return parts
    return message


def _notify_skipped(turn, clips: list[tuple[str, str]]) -> None:
    """Tell the user which clip the model only got as a file path."""
    try:
        from gateway.bot_peer_notices import automatic_notices_allowed

        ctx = turn._ctx
        adapter = turn._runner._delivery_adapter_for(ctx.source) if automatic_notices_allowed(ctx.source) else None
        if adapter is None:
            return
        lines = "\n".join(f"• {os.path.basename(p)}: {r}" for p, r in clips)
        text = f"⚠️ Could not attach this to the model directly; it got the file path instead:\n{lines}"
        turn._schedule(adapter.send(ctx.source.chat_id, text, metadata=getattr(ctx, "_status_thread_metadata", None)),
                       "Native media skip notice scheduling error")
    except Exception:
        logger.debug("Native media skip notice failed", exc_info=True)
