"""Native inbound PDF routing, local ``@file:``/``@url:`` helpers, and outbound part materialization for the gateway.

Inbound chat audio and video attachments are routed by upstream ``_route_inbound_native_media``
(``agent.media_input`` → ``agent.native_video`` → ``agent.image_replay``).
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import mimetypes
import os
from typing import TYPE_CHECKING, Any, Optional

from agent.native_media_routing import (
    decide_pdf_input_mode,
    supports_pdf_in_user_turns,
)
from agent.native_media_refs import (
    MAX_NATIVE_ATTACHMENTS_PER_TURN,
    is_safe_native_pdf_bytes,
    materialize_native_media_records,
    native_user_media_flags,
    resolve_native_media_file_refs,
)
from hermes_cli import config as _hermes_config
from hermes_cli.config_backend import ConfigBackendUnavailable
from persistence.core.errors import PersistenceError
from terminal_backends.credential_files import to_agent_visible_cache_path
from tools.media_io import (
    MAX_NATIVE_MEDIA_RAW_BYTES,
    MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
    is_valid_pdf_bytes,
    peek_file_header_and_size_nofollow,
    read_file_bounded_nofollow,
)

logger = logging.getLogger(__name__)


def _is_pdf_candidate(path: str, mtype: str) -> bool:
    """True when an inbound attachment's MIME type (ignoring ``;params``) or extension indicates a PDF."""
    base_mime = str(mtype or "").split(";", 1)[0].strip().lower()
    return base_mime == "application/pdf" or os.path.splitext(path)[1].lower() == ".pdf"


def has_native_pdf_candidates(event: Any) -> bool:
    """True when *event* carries any candidate PDF eligible for native routing."""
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
    return runner._resolve_session_agent_runtime(source=source, session_key=session_key, record_notice=False)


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
        queued.append({
            "kind": "document",
            "path": path,
            "mime_type": "application/pdf",
            "filename": display,
            "_verified_sha256": hashlib.sha256(raw_pdf).hexdigest(),
        })
        native_pdf_paths.add(path)
        budget.consume(len(raw_pdf))
    return native_pdf_paths


def _estimate_existing_attachment_bytes(items: list[dict[str, str]]) -> int:
    """Sum on-disk raw sizes of already-queued local attachment records (0 for URLs/missing files)."""
    total = 0
    for item in items:
        raw_path = str(item.get("path") or "")
        if not raw_path:
            continue
        try:
            total += max(0, os.path.getsize(raw_path))
        except OSError:
            continue
    return total


def prepare_inbound_native_pdfs(
    runner: Any,
    event: Any,
    source: Any,
    session_key: str,
    *,
    max_attachments: int = MAX_NATIVE_ATTACHMENTS_PER_TURN,
    max_total_bytes: int = MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
) -> tuple[set[str], list[dict[str, str]]]:
    """Identify eligible inbound PDFs for native attachment without mutating session state.

    Returns ``(native_pdf_paths, queued_attachments)``. Inbound chat audio and video are
    handled upstream by ``_route_inbound_native_media``.
    """
    if max_attachments <= 0 or max_total_bytes <= 0 or not has_native_pdf_candidates(event):
        return set(), []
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
        pdf_native = (
            supports_pdf_in_user_turns(provider, turn_model, cfg, base_url=base_url, api_mode=api_mode)
            and decide_pdf_input_mode(
                provider, turn_model, cfg,
                requested_provider=requested_provider, allow_network=False, base_url=base_url, api_mode=api_mode,
            ) == "native"
        )
    except (
        AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
        ConfigBackendUnavailable, PersistenceError,
    ) as exc:
        logger.debug("gateway native PDF capability probe failed: %s", exc)
        return set(), []

    if not pdf_native:
        return set(), []

    queued: list[dict[str, str]] = []
    budget = _TurnMediaBudget(max_attachments, max_total_bytes)
    names = runner._inbound_original_names(event)
    event_urls: list[str] = list(getattr(event, "media_urls", None) or ())
    event_types: list[str] = list(getattr(event, "media_types", None) or ())
    native_pdf_paths = _queue_inbound_pdfs(runner, event_urls, event_types, names, queued, budget)
    return native_pdf_paths, queued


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
    except (
        AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
        ConfigBackendUnavailable, PersistenceError,
    ) as exc:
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

    async def _prepare_inbound_native_pdfs(
        self,
        event: Any,
        source: Any,
        session_key: str,
    ) -> set[str]:
        """Queue eligible inbound PDFs for native attachment while preserving authored ``@file:``/``@url:`` refs."""
        if not has_native_pdf_candidates(event):
            return set()
        state = self._peek_session_state(session_key)
        existing = list(state.persistent.native_media_attachments or []) if state is not None else []
        remaining_slots = max(0, MAX_NATIVE_ATTACHMENTS_PER_TURN - len(existing))
        remaining_bytes = max(0, MAX_NATIVE_MEDIA_TURN_RAW_BYTES - _estimate_existing_attachment_bytes(existing))
        if remaining_slots <= 0 or remaining_bytes <= 0:
            return set()
        pdfs, queued = await asyncio.to_thread(
            prepare_inbound_native_pdfs,
            self,
            event,
            source,
            session_key,
            max_attachments=remaining_slots,
            max_total_bytes=remaining_bytes,
        )
        if queued:
            persistent = self._session_state(session_key).persistent
            current = list(persistent.native_media_attachments or [])
            seen_keys = {
                (it.get("kind"), it.get("path") or it.get("url"))
                for it in current
                if isinstance(it, dict) and (it.get("path") or it.get("url"))
            }
            for item in queued:
                key = (item.get("kind"), item.get("path") or item.get("url"))
                if key[1]:
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                elif item in current:
                    continue
                current.append(item)
            persistent.native_media_attachments = current
        return pdfs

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
        except (Exception, ConfigBackendUnavailable) as exc:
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


def consume_native_media_attachments(runner: Any, session_key: str | None) -> list[dict[str, str]]:
    """Take (and clear) buffered native audio/video/document records, tolerating minimal test runners."""
    consume = getattr(runner, "_consume_pending_native_media_attachments", None)
    if callable(consume):
        return list(consume(session_key) or [])
    if not session_key:
        return []
    peek = getattr(runner, "_peek_session_state", None)
    state = peek(session_key) if callable(peek) else None
    persistent = getattr(state, "persistent", None)
    items = list(getattr(persistent, "native_media_attachments", None) or [])
    if items and persistent is not None:
        persistent.native_media_attachments = []
    return items


def _agent_visible_media_location(path_or_url: str) -> str:
    """Return an agent-visible path/URL for fallback notes, hiding host-only paths in sandboxes."""
    raw = str(path_or_url or "").strip()
    if not raw:
        return "unavailable in this sandbox"
    if raw.startswith(("http://", "https://")):
        return raw
    visible = to_agent_visible_cache_path(raw, host_spill=os.path.isabs(raw))
    return visible or "unavailable in this sandbox"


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


def _merge_native_media_into_av(
    runner: Any, ctx: Any, turn_message: str, native_media: list, media: dict,
) -> tuple[str, list, dict]:
    """Split local audio/video refs into upstream's media bundle when the active route accepts them."""
    from agent.native_media_refs import split_local_av_records
    decide_modes = getattr(runner, "_decide_media_input_modes", None)
    audio_mode, video_mode = "text", "text"
    if callable(decide_modes):
        try:
            modes = decide_modes(source=getattr(ctx, "source", None), session_key=ctx.session_key)
            if isinstance(modes, tuple) and len(modes) == 2:
                audio_mode, video_mode = modes
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            logger.debug("Falling back to text audio/video mode during native media merge", exc_info=True)
    ref_audio, ref_video, remaining_media = split_local_av_records(
        native_media,
        delegate_audio=(audio_mode == "native"),
        delegate_video=(video_mode == "native"),
    )
    reclassified_audio: list[str] = []
    if ref_video:
        before_audio = len(ref_audio)
        ref_audio, ref_video = _settle_video_kind(ref_audio, ref_video)
        if audio_mode != "native" and len(ref_audio) > before_audio:
            reclassified_audio = ref_audio[before_audio:]
            ref_audio = ref_audio[:before_audio]
    if reclassified_audio:
        reclass_notes = "\n".join(
            f"[Attached audio: {os.path.basename(p)} ({_agent_visible_media_location(p)})]"
            for p in reclassified_audio
        )
        turn_message = f"{reclass_notes}\n\n{turn_message}" if str(turn_message or "").strip() else reclass_notes
    if ref_audio or ref_video:
        video_audio = bool(media["video_audio"]) if "video_audio" in media else (audio_mode == "native")
        media = {
            "audio": [*(media.get("audio") or ()), *ref_audio],
            "video": [*(media.get("video") or ()), *ref_video],
            "video_audio": video_audio,
        }
    return turn_message, remaining_media, media


def _append_native_media_parts(
    parts: list[dict], fallback_message: Any, native_media: list,
) -> tuple[list[dict], Any]:
    """Materialize non-delegated native media records into content parts and fallback notes."""
    media_parts, skipped_media = materialize_native_media_parts_with_skipped(native_media)
    if skipped_media:
        skipped_paths = [str(item.get("path") or item.get("url") or "") for item in skipped_media]
        logger.warning("Native media attachment: skipped %d unreadable/invalid path(s)", len(skipped_media))
        logger.debug("Native media attachment skipped target(s): %s", skipped_paths)
        fallback_notes = "\n".join(
            f"[Attached {item.get('kind') or 'media'}: "
            f"{item.get('filename') or os.path.basename(str(item.get('path') or ''))} "
            f"({_agent_visible_media_location(str(item.get('path') or item.get('url') or ''))})]"
            for item in skipped_media
        )
        fallback_message = f"{fallback_notes}\n\n{fallback_message}" if str(fallback_message or "").strip() else fallback_notes
        if parts:
            from agent.media_input import VIDEO_GROUP_LABEL_PREFIX
            first = parts[0] if isinstance(parts[0], dict) else None
            if (
                first is not None
                and first.get("type") == "text"
                and isinstance(first.get("text"), str)
                and not first["text"].startswith(VIDEO_GROUP_LABEL_PREFIX)
            ):
                parts = [{**first, "text": f"{fallback_notes}\n\n{first['text']}"}, *parts[1:]]
            else:
                parts = [{"type": "text", "text": fallback_notes}, *parts]
    if media_parts:
        if not parts:
            parts = ([{"type": "text", "text": str(fallback_message)}] if str(fallback_message or "").strip() else [])
        from agent.native_media_refs import insert_parts_before_video_groups
        parts = insert_parts_before_video_groups(parts, media_parts)
    return parts, fallback_message


def build_native_turn_message(turn_runner: Any) -> Any:
    """Wrap the user turn as an OpenAI-style multimodal content list when buffered media exists.

    Consume-and-clear so later turns on the same runner never re-attach stale media.
    Falls back to plain text when nothing is readable.
    """
    ctx = turn_runner._ctx
    runner = turn_runner._runner
    from gateway.session_api_turn import api_execution
    api = api_execution.get()
    if api is not None and isinstance(api.get('content'), list):
        runner._consume_pending_native_image_paths(ctx.session_key)
        consume_native_media_attachments(runner, ctx.session_key)
        consume_native_media(runner, ctx.session_key or "")
        return api['content']
    native_imgs = runner._consume_pending_native_image_paths(ctx.session_key)
    native_media = consume_native_media_attachments(runner, ctx.session_key)
    media = consume_native_media(runner, ctx.session_key or "")  # audio files / videos
    turn_message = ctx.message
    if native_media:
        turn_message, native_media, media = _merge_native_media_into_av(
            runner, ctx, str(turn_message or ""), native_media, media,
        )
    if media and not native_media:
        return native_media_run_content(turn_runner, turn_message, native_imgs, media)
    if not native_imgs and not native_media and not media:
        return turn_message
    parts: list[dict] = []
    fallback_message = turn_message
    if media:
        base = native_media_run_content(turn_runner, turn_message, native_imgs, media)
        if isinstance(base, list):
            parts = list(base)
        else:
            fallback_message = base
    elif native_imgs:
        try:
            from agent.image_routing import build_native_content_parts
            img_parts, skipped = build_native_content_parts(turn_message, native_imgs)
            if skipped:
                logger.warning("Native image attachment: skipped %d unreadable path(s)", len(skipped))
                logger.debug("Native image attachment skipped path(s): %s", skipped)
            if any(p.get("type") == "image_url" for p in img_parts):
                parts = img_parts
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Native image attachment failed (%s), falling back to text", type(exc).__name__)
            logger.debug("Native image attachment failure detail: %s", exc)
    if native_media:
        parts, fallback_message = _append_native_media_parts(parts, fallback_message, native_media)
    return parts or fallback_message
