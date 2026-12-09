"""Native inbound audio/video/PDF routing and outbound part materialization for the messaging gateway."""
from __future__ import annotations

import asyncio
import inspect
import logging
import mimetypes
import os
from typing import TYPE_CHECKING, Any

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
