"""Native inbound audio/video/PDF routing and outbound part materialization for the messaging gateway."""
from __future__ import annotations

import asyncio
import inspect
import logging
import mimetypes
import os
from typing import TYPE_CHECKING, Any, Optional

from agent.image_routing import (
    decide_audio_input_mode,
    decide_pdf_input_mode,
    decide_video_input_mode,
    supports_audio_in_user_turns,
    supports_pdf_in_user_turns,
    supports_video_in_user_turns,
)
from agent.native_media_refs import (
    MAX_NATIVE_ATTACHMENTS_PER_TURN,
    is_safe_native_pdf_bytes,
    materialize_native_media_records,
    native_user_media_flags,
    resolve_native_media_file_refs,
)
from hermes_cli import config as _hermes_config
from tools.media_io import (
    MAX_NATIVE_MEDIA_RAW_BYTES,
    MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
    NATIVE_VIDEO_EXT_MIME,
    is_valid_audio_bytes,
    is_valid_pdf_bytes,
    is_valid_video_bytes,
    normalize_audio_mime,
    peek_file_header_and_size_nofollow,
    read_file_bounded_nofollow,
)

logger = logging.getLogger(__name__)


def _is_pdf_candidate(path: str, mtype: str) -> bool:
    """True when an inbound attachment's MIME type (ignoring ``;params``) or extension indicates a PDF."""
    base_mime = str(mtype or "").split(";", 1)[0].strip().lower()
    return base_mime == "application/pdf" or os.path.splitext(path)[1].lower() == ".pdf"


def has_native_media_candidates(
    event: Any,
    audio_file_paths: list[str],
    video_file_paths: list[str] | None = None,
) -> bool:
    """True when *event* carries any candidate audio file, video file, or PDF eligible for native routing."""
    if audio_file_paths or video_file_paths:
        return True
    event_urls = list(getattr(event, "media_urls", None) or ())
    if not event_urls:
        return False
    event_types = list(getattr(event, "media_types", None) or ())
    return any(
        _is_pdf_candidate(path, event_types[i] if i < len(event_types) else "")
        for i, path in enumerate(event_urls)
    )


def _resolve_runtime_readonly(runner: Any, *, source: Any, session_key: str) -> tuple[str, dict[str, Any]]:
    """Invoke ``runner._resolve_session_agent_runtime`` without mutating runner-wide fallback notice slots."""
    fn = runner._resolve_session_agent_runtime
    try:
        params = inspect.signature(fn).parameters
        accepts_record_notice = (
            "record_notice" in params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        )
    except (TypeError, ValueError):
        accepts_record_notice = False
    if accepts_record_notice:
        return fn(source=source, session_key=session_key, record_notice=False)
    return fn(source=source, session_key=session_key)


class _TurnMediaBudget:
    """Tracks remaining native attachment count and aggregate raw-byte ceiling for one turn."""

    def __init__(self, max_attachments: int, max_total_bytes: int) -> None:
        self.remaining_count = max(0, max_attachments)
        self.remaining_bytes = max(0, max_total_bytes)

    def file_limit(self) -> int:
        if self.remaining_count <= 0 or self.remaining_bytes <= 0:
            return 0
        return min(MAX_NATIVE_MEDIA_RAW_BYTES, self.remaining_bytes)

    def consume(self, size: int) -> None:
        self.remaining_count = max(0, self.remaining_count - 1)
        self.remaining_bytes = max(0, self.remaining_bytes - max(0, size))


def _queue_inbound_audio(
    runner: Any,
    audio_file_paths: list[str],
    audio_native: bool,
    mime_by_path: dict[str, str],
    names: dict[str, str],
    queued: list[dict[str, str]],
    budget: _TurnMediaBudget,
) -> list[str]:
    remaining: list[str] = []
    seen: set[str] = set()
    for path in audio_file_paths:
        if audio_native:
            if path in seen:
                continue
            peeked = peek_file_header_and_size_nofollow(path, max_file_bytes=budget.file_limit())
            if peeked is not None and is_valid_audio_bytes(peeked[0]):
                declared = mime_by_path.get(path, "")
                raw_mime = declared if declared.lower().startswith("audio/") else (mimetypes.guess_type(path)[0] or "audio/mpeg")
                mime = normalize_audio_mime(raw_mime)
                if mime.startswith("audio/"):
                    display, _ = runner._inbound_attachment_display_name(path, names.get(path, ""))
                    queued.append({"kind": "audio", "path": path, "mime_type": mime, "filename": display})
                    seen.add(path)
                    budget.consume(peeked[1])
                    continue
        remaining.append(path)
    return remaining


def _queue_inbound_videos(
    runner: Any,
    videos: list[str],
    video_native: bool,
    mime_by_path: dict[str, str],
    names: dict[str, str],
    queued: list[dict[str, str]],
    budget: _TurnMediaBudget,
) -> list[str]:
    remaining: list[str] = []
    seen: set[str] = set()
    for path in videos:
        if video_native:
            if path in seen:
                continue
            peeked = peek_file_header_and_size_nofollow(
                path, max_file_bytes=budget.file_limit(), header_bytes=256,
            )
            if peeked is not None and is_valid_video_bytes(peeked[0]):
                declared = str(mime_by_path.get(path, "")).split(";", 1)[0].strip().lower()
                ext = os.path.splitext(path)[1].lower()
                mime = (
                    declared
                    if declared.startswith("video/")
                    else (NATIVE_VIDEO_EXT_MIME.get(ext) or mimetypes.guess_type(path)[0] or "video/mp4")
                )
                if mime.startswith("video/"):
                    display, _ = runner._inbound_attachment_display_name(path, names.get(path, ""))
                    queued.append({"kind": "video", "path": path, "mime_type": mime, "filename": display})
                    seen.add(path)
                    budget.consume(peeked[1])
                    continue
        remaining.append(path)
    return remaining


def _queue_inbound_pdfs(
    runner: Any,
    event_urls: list[str],
    event_types: list[str],
    names: dict[str, str],
    queued: list[dict[str, str]],
    budget: _TurnMediaBudget,
) -> set[str]:
    native_pdf_paths: set[str] = set()
    for i, path in enumerate(event_urls):
        if path in native_pdf_paths:
            continue
        mtype = event_types[i] if i < len(event_types) else ""
        if not _is_pdf_candidate(path, mtype):
            continue
        file_cap = budget.file_limit()
        peeked = peek_file_header_and_size_nofollow(path, max_file_bytes=file_cap)
        if peeked is None or not is_valid_pdf_bytes(peeked[0]):
            continue
        raw_pdf = read_file_bounded_nofollow(path, max_bytes=file_cap)
        if raw_pdf is None or not is_safe_native_pdf_bytes(raw_pdf):
            continue
        display, _ = runner._inbound_attachment_display_name(path, names.get(path, ""))
        queued.append({"kind": "document", "path": path, "mime_type": "application/pdf", "filename": display})
        native_pdf_paths.add(path)
        budget.consume(len(raw_pdf))
    return native_pdf_paths


def prepare_inbound_native_media(
    runner: Any,
    event: Any,
    source: Any,
    session_key: str,
    audio_file_paths: list[str],
    video_file_paths: list[str] | None = None,
    *,
    max_attachments: int = MAX_NATIVE_ATTACHMENTS_PER_TURN,
    max_total_bytes: int = MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
) -> tuple[list[str], list[str], set[str], list[dict[str, str]]]:
    """Identify eligible inbound audio files, video files, and PDFs for native attachment without mutating session state.

    Returns ``(remaining_audio, remaining_video, native_pdf_paths, queued_attachments)``. Never touches ``MessageType.VOICE`` STT.
    """
    videos = list(video_file_paths or ())
    if not has_native_media_candidates(event, audio_file_paths, videos):
        return audio_file_paths, videos, set(), []
    try:
        turn_model, runtime_kwargs = _resolve_runtime_readonly(
            runner, source=source, session_key=session_key,
        )
        rt = runtime_kwargs or {}
        provider = str(rt.get("provider") or "").strip()
        base_url = str(rt.get("base_url") or "").strip()
        requested_provider = str(rt.get("requested_provider") or provider).strip()
        api_mode = str(rt.get("api_mode") or "").strip()
        cfg = _hermes_config.load_config()
        audio_native = (
            bool(audio_file_paths)
            and supports_audio_in_user_turns(provider, turn_model, cfg, base_url=base_url, api_mode=api_mode)
            and decide_audio_input_mode(
                provider, turn_model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            ) == "native"
        )
        video_native = (
            bool(videos)
            and supports_video_in_user_turns(provider, turn_model, cfg, base_url=base_url, api_mode=api_mode)
            and decide_video_input_mode(
                provider, turn_model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            ) == "native"
        )
        pdf_native = (
            bool(getattr(event, "media_urls", None))
            and supports_pdf_in_user_turns(provider, turn_model, cfg, base_url=base_url, api_mode=api_mode)
            and decide_pdf_input_mode(
                provider, turn_model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            ) == "native"
        )
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("gateway native media capability probe failed: %s", exc)
        return audio_file_paths, videos, set(), []

    if not (audio_native or video_native or pdf_native):
        return audio_file_paths, videos, set(), []

    queued: list[dict[str, str]] = []
    budget = _TurnMediaBudget(max_attachments, max_total_bytes)
    names = runner._inbound_original_names(event)
    event_urls: list[str] = list(getattr(event, "media_urls", None) or ())
    event_types: list[str] = list(getattr(event, "media_types", None) or ())
    mime_by_path: dict[str, str] = {
        p: str(event_types[i])
        for i, p in enumerate(event_urls)
        if i < len(event_types) and event_types[i]
    }

    remaining_audio = _queue_inbound_audio(
        runner, audio_file_paths, audio_native, mime_by_path, names, queued, budget,
    )
    remaining_video = _queue_inbound_videos(
        runner, videos, video_native, mime_by_path, names, queued, budget,
    )
    native_pdf_paths = (
        _queue_inbound_pdfs(runner, event_urls, event_types, names, queued, budget)
        if (pdf_native and event_urls)
        else set()
    )

    return remaining_audio, remaining_video, native_pdf_paths, queued


def prepare_inbound_native_audio_and_pdfs(
    runner: Any,
    event: Any,
    source: Any,
    session_key: str,
    audio_file_paths: list[str],
) -> tuple[list[str], set[str], list[dict[str, str]]]:
    """Identify eligible inbound audio files and PDFs for native attachment without mutating session state.

    Returns ``(remaining_audio_file_paths, native_pdf_paths, queued_attachments)``. Never touches ``MessageType.VOICE`` STT.
    """
    remaining_audio, _, native_pdf_paths, queued = prepare_inbound_native_media(
        runner, event, source, session_key, audio_file_paths,
    )
    return remaining_audio, native_pdf_paths, queued


async def prepare_inbound_native_media_async(
    runner: Any,
    event: Any,
    source: Any,
    session_key: str,
    audio_file_paths: list[str],
    video_file_paths: list[str] | None = None,
    *,
    max_attachments: int = MAX_NATIVE_ATTACHMENTS_PER_TURN,
) -> tuple[list[str], list[str], set[str], list[dict[str, str]]]:
    """Event-loop wrapper: skip thread-pool dispatch when *event* has no audio/video/PDF candidates."""
    videos = list(video_file_paths or ())
    if max_attachments <= 0 or not has_native_media_candidates(event, audio_file_paths, videos):
        return audio_file_paths, videos, set(), []
    return await asyncio.to_thread(
        prepare_inbound_native_media,
        runner,
        event,
        source,
        session_key,
        audio_file_paths,
        videos,
        max_attachments=max_attachments,
    )


def route_inbound_native_audio_and_pdfs(
    runner: Any,
    event: Any,
    source: Any,
    session_key: str,
    audio_file_paths: list[str],
) -> tuple[list[str], set[str]]:
    """Queue eligible inbound audio files and PDFs for native attachment.

    Returns ``(remaining_audio_file_paths, native_pdf_paths)``. Never touches ``MessageType.VOICE`` STT.
    """
    remaining_audio, native_pdf_paths, queued = prepare_inbound_native_audio_and_pdfs(
        runner, event, source, session_key, audio_file_paths,
    )
    if queued:
        runner._session_state(session_key).persistent.native_media_attachments = queued
    return remaining_audio, native_pdf_paths


def queue_local_file_ref_native_media(
    runner: Any,
    source: Any,
    session_key: str,
    text: str,
    cwd: str,
    *,
    own_home: Any = None,
) -> tuple[list[dict[str, str]], set[tuple[int, int]]]:
    """Resolve eligible ``@file:`` media and ``@url:`` YouTube refs for a local canonical-gateway turn."""
    if not isinstance(text, str) or ("@file:" not in text and "@url:" not in text):
        return [], set()
    try:
        turn_model, runtime_kwargs = _resolve_runtime_readonly(
            runner, source=source, session_key=session_key,
        )
        rt = runtime_kwargs or {}
        provider = str(rt.get("provider") or "").strip()
        base_url = str(rt.get("base_url") or "").strip()
        requested_provider = str(rt.get("requested_provider") or provider).strip()
        api_mode = str(rt.get("api_mode") or "").strip()
        cfg = _hermes_config.load_config()
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("gateway local @file: native media capability probe failed: %s", exc)
        return [], set()

    flags = native_user_media_flags(
        provider,
        turn_model,
        cfg,
        base_url=base_url,
        api_mode=api_mode,
        requested_provider=requested_provider,
    )
    if not any(flags.values()):
        return [], set()
    return resolve_native_media_file_refs(text, cwd, flags, own_home=own_home)


def materialize_native_media_parts_with_skipped(
    items: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build outbound ``audio``/``video_url``/``document`` content parts from queued gateway records."""
    return materialize_native_media_records(items)


def materialize_native_media_parts(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Build outbound ``audio``/``video_url``/``document`` content parts from queued gateway attachment records."""
    parts, _ = materialize_native_media_parts_with_skipped(items)
    return parts


class GatewayInboundNativeMediaMixin:
    """Mixin binding native inbound audio/video/PDF helpers onto ``GatewayInboundMixin``."""

    if TYPE_CHECKING:
        def _peek_session_state(self, session_key: str) -> Any: ...
        def _session_state(self, session_key: str) -> Any: ...

    def _consume_pending_native_media_attachments(self, session_key: str | None) -> list[dict[str, str]]:
        """Consume one-shot native audio/video/document attachments queued for *session_key*."""
        if not session_key:
            return []
        state = self._peek_session_state(session_key)
        items = list(state.persistent.native_media_attachments or []) if state is not None else []
        if state is not None:
            state.persistent.native_media_attachments = []
        return items

    def _route_inbound_native_audio_and_pdfs(
        self, event: Any, source: Any, session_key: str, audio_file_paths: list[str],
    ) -> tuple[list[str], set[str]]:
        return route_inbound_native_audio_and_pdfs(self, event, source, session_key, audio_file_paths)

    async def _prepare_inbound_native_media(
        self,
        event: Any,
        source: Any,
        session_key: str,
        audio_file_paths: list[str],
        video_file_paths: list[str] | None = None,
    ) -> tuple[list[str], list[str], set[str]]:
        state = self._peek_session_state(session_key)
        existing = list(state.persistent.native_media_attachments or []) if state is not None else []
        remaining_slots = max(0, MAX_NATIVE_ATTACHMENTS_PER_TURN - len(existing))
        audio_file_paths, video_file_paths, native_pdf_paths, queued = await prepare_inbound_native_media_async(
            self,
            event,
            source,
            session_key,
            audio_file_paths,
            video_file_paths,
            max_attachments=remaining_slots,
        )
        if queued:
            self._session_state(session_key).persistent.native_media_attachments = [*existing, *queued]
        return audio_file_paths, video_file_paths, native_pdf_paths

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


_DOC_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".log", ".json", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg"})


def prepend_inbound_document_notes(cls: Any, event: Any, message_text: str, *, skip_paths: Optional[set[str]] = None) -> str:
    """Prepend a context note per non-media attachment (anything not routed as image/audio/video)."""
    from gateway.run import (
        _build_document_context_note, _event_media_is_audio, _event_media_is_image,
        _event_media_is_video,
    )
    if not event.media_urls:
        return message_text
    inline_flags = getattr(event, "media_text_inlined", None) or []
    names = getattr(event, "media_filenames", None) or []
    for i, path in enumerate(event.media_urls):
        if skip_paths and path in skip_paths:
            continue
        if any(f(event, i) for f in (_event_media_is_image, _event_media_is_audio, _event_media_is_video)):
            continue
        mtype = event.media_types[i] if i < len(event.media_types) else ""
        if mtype in {"", "application/octet-stream"}:
            _is_text = os.path.splitext(path)[1].lower() in _DOC_TEXT_EXTENSIONS
            mtype = "text/plain" if _is_text else (mimetypes.guess_type(path)[0] or "application/octet-stream")
        display_name, agent_path = cls._inbound_attachment_display_name(path, names[i] if i < len(names) else "")
        inline_flag = inline_flags[i] if i < len(inline_flags) else None
        context_note = _build_document_context_note(display_name, agent_path, mtype, content_inlined=inline_flag is True)
        message_text = f"{context_note}\n\n{message_text}"
    return message_text
