"""Direct-to-model native audio, video, and PDF reference routing and materialization."""
from __future__ import annotations

import base64
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent.auxiliary_client import _read_main_model, _read_main_provider
from agent.context_references import (
    _ensure_own_profile_path,
    _ensure_reference_path_allowed,
    _resolve_path,
    parse_context_references,
    render_reference_chips,
)
from agent.gemini_urls import normalize_youtube_url
from agent.redact import redact_sensitive_text
from agent.native_media_routing import (
    decide_audio_input_mode,
    decide_pdf_input_mode,
    decide_video_input_mode,
    supports_audio_in_user_turns,
    supports_pdf_in_user_turns,
    supports_video_in_user_turns,
)
from hermes_cli import config as _hermes_config
from hermes_cli.config_backend import ConfigBackendUnavailable
from tools.media_io import (
    MAX_NATIVE_MEDIA_RAW_BYTES,
    MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
    NATIVE_AUDIO_EXT_MIME,
    NATIVE_VIDEO_EXT_MIME,
    is_valid_audio_bytes,
    is_valid_pdf_bytes,
    is_valid_video_bytes,
    normalize_audio_mime,
    pdf_has_redacted_text,
    peek_file_header_and_size_nofollow,
    read_file_bounded_nofollow,
)

_MAX_STAGED_NATIVE_MEDIA = 32
MAX_NATIVE_ATTACHMENTS_PER_TURN = 8

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _NativeMediaSpec:
    supports_user_fn: Callable[..., bool]
    decide_mode_fn: Callable[..., str]
    validate_bytes: Callable[[bytes], bool]
    build_part: Callable[[bytes, str, str], dict[str, Any]]
    label: str
    default_mime: str


def _build_audio_part(raw: bytes, mime_type: str, filename: str) -> dict[str, Any]:
    del filename
    mime = normalize_audio_mime(mime_type) or "audio/mpeg"
    return {
        "type": "audio",
        "mime_type": mime,
        "data": base64.b64encode(raw).decode("ascii"),
    }


def _build_video_part(raw: bytes, mime_type: str, filename: str) -> dict[str, Any]:
    del filename
    mime = mime_type or "video/mp4"
    encoded = base64.b64encode(raw).decode("ascii")
    return {
        "type": "video_url",
        "video_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def _build_document_part(raw: bytes, mime_type: str, filename: str) -> dict[str, Any]:
    return {
        "type": "document",
        "mime_type": mime_type or "application/pdf",
        "data": base64.b64encode(raw).decode("ascii"),
        "filename": filename,
    }


NATIVE_MEDIA_SPECS: dict[str, _NativeMediaSpec] = {
    "audio": _NativeMediaSpec(
        supports_user_fn=supports_audio_in_user_turns,
        decide_mode_fn=decide_audio_input_mode,
        validate_bytes=is_valid_audio_bytes,
        build_part=_build_audio_part,
        label="audio",
        default_mime="audio/mpeg",
    ),
    "video": _NativeMediaSpec(
        supports_user_fn=supports_video_in_user_turns,
        decide_mode_fn=decide_video_input_mode,
        validate_bytes=is_valid_video_bytes,
        build_part=_build_video_part,
        label="video",
        default_mime="video/mp4",
    ),
    "document": _NativeMediaSpec(
        supports_user_fn=supports_pdf_in_user_turns,
        decide_mode_fn=decide_pdf_input_mode,
        validate_bytes=is_valid_pdf_bytes,
        build_part=_build_document_part,
        label="PDF",
        default_mime="application/pdf",
    ),
}


def classify_native_media_path(path: Path) -> tuple[str, str] | None:
    """Return ``(kind, mime_type)`` for supported native user-turn media extensions, else ``None``."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return ("document", "application/pdf")
    if ext in NATIVE_AUDIO_EXT_MIME:
        return ("audio", NATIVE_AUDIO_EXT_MIME[ext])
    if ext in NATIVE_VIDEO_EXT_MIME:
        return ("video", NATIVE_VIDEO_EXT_MIME[ext])
    return None


def is_safe_native_pdf_bytes(raw: bytes) -> bool:
    """Return True when *raw* is a valid PDF that passes fail-closed secret-redaction scanning."""
    if not is_valid_pdf_bytes(raw):
        return False
    return not pdf_has_redacted_text(
        raw,
        lambda text: redact_sensitive_text(text, file_read=True, secret_file=False),
    )


def build_native_media_part(
    kind: str,
    raw: bytes,
    mime_type: str,
    filename: str,
) -> dict[str, Any] | None:
    """Validate *raw* bytes via ``NATIVE_MEDIA_SPECS`` and build a native content part."""
    spec = NATIVE_MEDIA_SPECS.get(kind)
    if spec is None or not spec.validate_bytes(raw):
        return None
    if kind == "document" and not is_safe_native_pdf_bytes(raw):
        return None
    return spec.build_part(raw, mime_type or spec.default_mime, filename)


def native_user_media_flags(
    provider: str,
    model: str,
    cfg: dict[str, Any],
    *,
    base_url: str = "",
    api_mode: str = "",
    requested_provider: str = "",
) -> dict[str, bool]:
    """Return per-kind native user-turn eligibility under *cfg* and model identity."""
    flags = {kind: False for kind in NATIVE_MEDIA_SPECS}
    if api_mode == "codex_app_server":
        return flags
    for kind, spec in NATIVE_MEDIA_SPECS.items():
        if spec.supports_user_fn(provider, model, cfg, base_url=base_url, api_mode=api_mode):
            extra: dict[str, Any] = {"api_mode": api_mode} if kind == "document" else {}
            flags[kind] = (
                spec.decide_mode_fn(
                    provider,
                    model,
                    cfg,
                    requested_provider=requested_provider,
                    allow_network=False,
                    base_url=base_url,
                    **extra,
                )
                == "native"
            )
    return flags


def stage_native_media_candidate(session: dict, ref_path: str, stored_path: Path) -> None:
    """Record a ``file.attach``-staged audio, video, or PDF file for potential native turn attachment."""
    classified = classify_native_media_path(stored_path)
    if classified is None or not ref_path:
        return
    kind, mime_type = classified
    entry = {
        "path": str(stored_path),
        "filename": stored_path.name,
        "kind": kind,
        "mime_type": mime_type,
    }
    with session["history_lock"]:
        staged = session.setdefault("staged_native_media", {})
        staged[ref_path] = entry
        while len(staged) > _MAX_STAGED_NATIVE_MEDIA:
            staged.pop(next(iter(staged)))


def _host_native_media_refs_enabled() -> bool:
    """True when host-side ``@``-reference and media-processing features are both permitted."""
    from tools.context import host_feature_enabled
    return host_feature_enabled("context_references") and host_feature_enabled("media_processing")


def _resolve_untracked_media_ref(
    ref_target: str, cwd: str | Path, *, own_home: str | Path | None = None,
) -> dict[str, str] | None:
    """Resolve a direct ``@file:<media>`` reference under the context-reference security boundary."""
    if not _host_native_media_refs_enabled():
        return None
    classified = classify_native_media_path(Path(ref_target))
    if classified is None:
        return None
    try:
        cwd_path = Path(cwd).expanduser().resolve()
        resolved = _resolve_path(cwd_path, ref_target, allowed_root=cwd_path)
        _ensure_reference_path_allowed(resolved)
        if own_home is not None:
            _ensure_own_profile_path(resolved, Path(own_home))
        from agent.redact import _is_secret_file_arg
        if _is_secret_file_arg(str(resolved)):
            return None
    except (OSError, ValueError):
        return None
    if not resolved.is_file():
        return None
    kind, mime_type = classified
    return {
        "path": str(resolved),
        "filename": resolved.name,
        "kind": kind,
        "mime_type": mime_type,
    }


def has_native_media_ref_syntax(prompt: str) -> bool:
    """Fast pre-check before parsing ``@file:`` or ``@url:`` native media references."""
    return isinstance(prompt, str) and ("@file:" in prompt or "@url:" in prompt)


def _resolve_youtube_url_ref(ref_target: str, flags: dict[str, bool]) -> dict[str, str] | None:
    """Resolve a ``@url:`` YouTube link into a native video record if policy and model allow."""
    if not flags.get("video", False) or not _host_native_media_refs_enabled():
        return None
    yt_url = normalize_youtube_url(ref_target)
    if not yt_url:
        return None
    from tools.website_policy import check_website_access

    if check_website_access(ref_target) or check_website_access(yt_url):
        return None
    return {
        "kind": "video",
        "url": yt_url,
        "mime_type": "video/mp4",
        "filename": yt_url,
    }


def resolve_native_media_file_refs(
    prompt: str,
    cwd: str | Path,
    flags: dict[str, bool],
    *,
    staged_entries: dict[str, dict[str, str]] | None = None,
    max_attachments: int = MAX_NATIVE_ATTACHMENTS_PER_TURN,
    max_total_bytes: int = MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
    own_home: str | Path | None = None,
    _prefetched_out: dict[str, bytes] | None = None,
) -> tuple[list[dict[str, str]], set[tuple[int, int]]]:
    """Resolve eligible ``@file:`` media and ``@url:`` YouTube refs in *prompt* without encoding bodies."""
    if not has_native_media_ref_syntax(prompt) or not any(flags.values()) or not _host_native_media_refs_enabled():
        return [], set()

    refs = [
        ref for ref in parse_context_references(prompt, plugins=False)
        if (ref.kind == "file" and ref.line_start is None) or ref.kind == "url"
    ]
    if not refs:
        return [], set()

    queued: list[dict[str, str]] = []
    handled_spans: set[tuple[int, int]] = set()
    seen_targets: set[str] = set()
    remaining_bytes = max(0, max_total_bytes)

    for ref in refs:
        if len(queued) >= max_attachments:
            break
        if ref.kind == "url":
            yt_entry = _resolve_youtube_url_ref(ref.target, flags)
            if yt_entry is None:
                continue
            yt_url = yt_entry["url"]
            if yt_url in seen_targets:
                handled_spans.add((ref.start, ref.end))
                continue
            seen_targets.add(yt_url)
            handled_spans.add((ref.start, ref.end))
            queued.append(yt_entry)
            continue
        entry = (staged_entries.get(ref.target) if staged_entries else None) or _resolve_untracked_media_ref(
            ref.target, cwd, own_home=own_home
        )
        if entry is None:
            continue
        kind = entry.get("kind", "")
        spec = NATIVE_MEDIA_SPECS.get(kind)
        if spec is None or not flags.get(kind, False):
            continue
        raw_path = entry.get("path", "")
        if not raw_path:
            continue
        if staged_entries and ref.target in staged_entries:
            try:
                resolved_staged = Path(raw_path).expanduser().resolve()
                _ensure_reference_path_allowed(resolved_staged)
                if own_home is not None:
                    _ensure_own_profile_path(resolved_staged, Path(own_home))
                from agent.redact import _is_secret_file_arg
                if _is_secret_file_arg(str(resolved_staged)):
                    continue
            except (OSError, ValueError):
                continue
        if raw_path in seen_targets:
            handled_spans.add((ref.start, ref.end))
            continue
        file_cap = min(MAX_NATIVE_MEDIA_RAW_BYTES, remaining_bytes)
        peeked = peek_file_header_and_size_nofollow(
            raw_path, max_file_bytes=file_cap, header_bytes=256,
        )
        if peeked is None or not spec.validate_bytes(peeked[0]):
            continue
        file_size = peeked[1]
        if kind == "document":
            raw_pdf = read_file_bounded_nofollow(raw_path, max_bytes=file_cap)
            if raw_pdf is None or not is_safe_native_pdf_bytes(raw_pdf):
                logger.debug("native_media: skipping @file:%s (unreadable, oversize, or redacted PDF)", ref.target)
                continue
            file_size = len(raw_pdf)
            if _prefetched_out is not None:
                _prefetched_out[raw_path] = raw_pdf
        remaining_bytes = max(0, remaining_bytes - file_size)
        filename = entry.get("filename") or Path(raw_path).name
        mime_type = entry.get("mime_type") or spec.default_mime
        seen_targets.add(raw_path)
        handled_spans.add((ref.start, ref.end))
        queued.append({
            "kind": kind,
            "path": raw_path,
            "mime_type": mime_type,
            "filename": filename,
        })

    return queued, handled_spans


def native_media_guidance_notes(queued_records: list[dict[str, str]]) -> list[str]:
    """Build per-attachment guidance notes telling the model the media is already in context."""
    notes: list[str] = []
    for record in queued_records:
        kind = str(record.get("kind") or "")
        spec = NATIVE_MEDIA_SPECS.get(kind)
        label = spec.label if spec is not None else (kind or "media")
        filename = str(record.get("filename") or record.get("url") or Path(str(record.get("path") or "")).name)
        notes.append(
            f"[Attached {label} natively: {filename} — already included directly in this message; "
            "inspect it directly without calling media/file tools unless further processing is needed.]"
        )
    return notes


def mask_handled_file_refs(prompt: str, handled_spans: set[tuple[int, int]]) -> str:
    """Strip *handled_spans* so ``preprocess_context_references`` expands only remaining ``@`` refs."""
    if not handled_spans:
        return prompt
    out = prompt
    for start, end in sorted(handled_spans, reverse=True):
        out = out[:start] + out[end:]
    return out


def merge_masked_context_expansion(original_prompt: str, masked_prompt: str, expanded_message: str) -> str:
    """Reattach the suffix added by ``preprocess_context_references`` onto chip-rendered *original_prompt*."""
    rendered_original = render_reference_chips(original_prompt, parse_context_references(original_prompt))
    rendered_masked = render_reference_chips(masked_prompt, parse_context_references(masked_prompt))
    for prefix in (rendered_masked.strip(), rendered_masked, masked_prompt.strip(), masked_prompt):
        if not prefix:
            continue
        if expanded_message == prefix:
            return rendered_original
        if expanded_message.startswith(prefix):
            return f"{rendered_original}{expanded_message[len(prefix):]}".strip()
    for marker in ("\n\n--- Context Warnings ---\n", "\n\n--- Attached Context ---\n\n"):
        idx = expanded_message.find(marker)
        if idx >= 0:
            return f"{rendered_original}{expanded_message[idx:]}".strip()
    if not expanded_message.strip():
        return rendered_original
    return f"{rendered_original}\n\n{expanded_message}".strip()


def materialize_native_media_records(
    records: list[dict[str, str]],
    *,
    max_attachments: int = MAX_NATIVE_ATTACHMENTS_PER_TURN,
    max_total_bytes: int = MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
    prefetched_bytes: dict[str, bytes] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build outbound ``audio``/``video_url``/``document`` parts within per-turn count and byte caps."""
    parts: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    remaining_bytes = max(0, max_total_bytes)
    for item in records:
        if len(parts) >= max_attachments:
            logger.debug("native_media: skipping record (cap_exceeded)")
            skipped.append({**item, "reason": "cap_exceeded"})
            continue
        kind = str(item.get("kind") or "")
        raw_url = str(item.get("url") or "")
        if kind == "video" and raw_url:
            yt_url = normalize_youtube_url(raw_url)
            if not yt_url:
                logger.debug("native_media: skipping URL record (invalid_youtube_url)")
                skipped.append({**item, "reason": "invalid_youtube_url"})
                continue
            parts.append({"type": "video_url", "video_url": {"url": yt_url}})
            continue
        raw_path = str(item.get("path") or "")
        mime_type = str(item.get("mime_type") or "")
        filename = str(item.get("filename") or Path(raw_path).name)
        spec = NATIVE_MEDIA_SPECS.get(kind)
        file_cap = min(MAX_NATIVE_MEDIA_RAW_BYTES, remaining_bytes)
        if not raw_path or spec is None or file_cap <= 0:
            logger.debug("native_media: skipping record (invalid_spec_or_budget: kind=%s cap=%d)", kind, file_cap)
            skipped.append({**item, "reason": "invalid_spec_or_budget"})
            continue
        from_prefetch = prefetched_bytes is not None and raw_path in prefetched_bytes
        if from_prefetch:
            raw = prefetched_bytes[raw_path]
            if len(raw) > file_cap:
                logger.debug("native_media: skipping prefetched %s (cap_exceeded: %d > %d)", kind, len(raw), file_cap)
                skipped.append({**item, "reason": "cap_exceeded"})
                continue
        else:
            raw = read_file_bounded_nofollow(raw_path, max_bytes=file_cap)
            if raw is None:
                logger.debug("native_media: skipping %s (unreadable_or_oversize)", kind)
                skipped.append({**item, "reason": "unreadable_or_oversize"})
                continue
        if kind == "document":
            if not spec.validate_bytes(raw):
                logger.debug("native_media: skipping document (redacted_or_invalid_media: bad magic)")
                skipped.append({**item, "reason": "redacted_or_invalid_media"})
                continue
            verified_sha = str(item.get("_verified_sha256") or "")
            already_safe = from_prefetch or (
                bool(verified_sha) and hashlib.sha256(raw).hexdigest() == verified_sha
            )
            if already_safe or is_safe_native_pdf_bytes(raw):
                part = spec.build_part(raw, mime_type or spec.default_mime, filename)
            else:
                part = None
        else:
            part = build_native_media_part(kind, raw, mime_type or spec.default_mime, filename)
        if part is None:
            logger.debug("native_media: skipping %s (redacted_or_invalid_media)", kind)
            skipped.append({**item, "reason": "redacted_or_invalid_media"})
            continue
        remaining_bytes = max(0, remaining_bytes - len(raw))
        parts.append(part)
    return parts, skipped


def insert_parts_before_video_groups(
    existing: list[dict[str, Any]],
    new_parts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Insert *new_parts* before any upstream ``media_input`` video group so ``agent.native_video._swap``
    never swallows trailing ``document`` or YouTube ``video_url`` parts when swapping frames for an MP4."""
    if not new_parts:
        return list(existing)
    from agent.media_input import VIDEO_GROUP_LABEL_PREFIX
    for idx, item in enumerate(existing):
        if (
            isinstance(item, dict)
            and item.get("type") in ("text", "input_text")
            and isinstance(item.get("text"), str)
            and item["text"].startswith(VIDEO_GROUP_LABEL_PREFIX)
        ):
            return [*existing[:idx], *new_parts, *existing[idx:]]
    return [*existing, *new_parts]


def attach_native_media_parts(
    run_message: Any,
    parts: list[dict[str, Any]],
    notes: list[str],
) -> Any:
    """Append native multimodal *parts* and guidance *notes* onto *run_message*."""
    if not parts:
        return run_message
    note_block = "\n".join(notes).strip()
    if isinstance(run_message, list):
        updated = list(run_message)
        if note_block:
            for idx, item in enumerate(updated):
                if isinstance(item, dict) and item.get("type") == "text":
                    existing = str(item.get("text") or "").strip()
                    updated[idx] = {**item, "text": f"{existing}\n\n{note_block}" if existing else note_block}
                    note_block = ""
                    break
            if note_block:
                updated.insert(0, {"type": "text", "text": note_block})
        return insert_parts_before_video_groups(updated, parts)
    base_text = str(run_message or "").strip()
    combined = f"{base_text}\n\n{note_block}" if (base_text and note_block) else (base_text or note_block)
    text_part = [{"type": "text", "text": combined}] if combined else []
    return [*text_part, *parts]


def _agent_native_flags(agent: Any) -> dict[str, bool]:
    """Resolve native user-turn capability flags for *agent*."""
    api_mode = getattr(agent, "api_mode", "") or ""
    if api_mode == "codex_app_server":
        return {kind: False for kind in NATIVE_MEDIA_SPECS}
    try:
        provider = getattr(agent, "provider", "") or _read_main_provider()
        model = getattr(agent, "model", "") or _read_main_model()
        base_url = getattr(agent, "base_url", "") or ""
        requested_provider = getattr(agent, "requested_provider", "") or ""
        cfg = _hermes_config.load_config()
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, ConfigBackendUnavailable) as exc:
        logger.debug("native_media: capability lookup failed; disabling native flags: %s", exc)
        return {kind: False for kind in NATIVE_MEDIA_SPECS}
    return native_user_media_flags(
        provider,
        model,
        cfg,
        base_url=base_url,
        api_mode=api_mode,
        requested_provider=requested_provider,
    )


def _upstream_media_input_takes(agent: Any) -> dict[str, bool]:
    """Check whether upstream ``agent.media_input.decide_media_input_mode`` accepts audio/video natively
    for *agent*, preventing capability divergence when ``prompt_turn._route_turn_images`` re-checks it."""
    api_mode = getattr(agent, "api_mode", "") or ""
    if api_mode == "codex_app_server":
        return {"audio": False, "video": False}
    try:
        from agent.media_input import decide_media_input_mode
        provider = getattr(agent, "provider", "") or _read_main_provider()
        model = getattr(agent, "model", "") or _read_main_model()
        requested_provider = getattr(agent, "requested_provider", "") or ""
        cfg = _hermes_config.load_config()
        return {
            kind: decide_media_input_mode(
                kind, provider, model, cfg, requested_provider=requested_provider, api_mode=api_mode,
            ) == "native"
            for kind in ("audio", "video")
        }
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, ConfigBackendUnavailable) as exc:
        logger.debug("native_media: upstream media_input lookup failed; falling back to direct: %s", exc)
        return {"audio": False, "video": False}


def split_local_av_records(
    records: list[dict[str, str]],
    *,
    delegate_audio: bool = True,
    delegate_video: bool = True,
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    """Partition queued media records into ``(audio_paths, video_paths, pdf_and_url_records)``.

    Local ``@file:`` audio and video paths route through upstream ``agent.media_input`` →
    ``agent.native_video`` when the corresponding ``delegate_*`` flag is True, while YouTube
    ``@url:``, native PDFs, and non-delegated records stay on ``materialize_native_media_records``.
    """
    audio_paths: list[str] = []
    video_paths: list[str] = []
    other_records: list[dict[str, str]] = []
    for item in records:
        kind = item.get("kind")
        path = str(item.get("path") or "").strip()
        if delegate_audio and path and not item.get("url") and kind == "audio":
            audio_paths.append(path)
        elif delegate_video and path and not item.get("url") and kind == "video":
            video_paths.append(path)
        else:
            other_records.append(item)
    return audio_paths, video_paths, other_records


def collect_turn_native_media_split(
    agent: Any,
    session: dict,
    prompt: Any,
    cwd: str | Path,
    *,
    own_home: str | Path | None = None,
    max_attachments: int = MAX_NATIVE_ATTACHMENTS_PER_TURN,
    max_total_bytes: int = MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
) -> tuple[list[str], list[dict[str, Any]], list[str], set[tuple[int, int]]]:
    """Resolve ``@file:`` and ``@url:`` native media refs, routing local audio/video paths to upstream
    ``media_input`` and materializing only YouTube ``@url:`` and native PDF parts directly.

    Returns ``(local_av_paths, other_parts, other_notes, handled_spans)``.
    """
    if (
        not has_native_media_ref_syntax(prompt)
        or max_attachments <= 0
        or max_total_bytes <= 0
        or not _host_native_media_refs_enabled()
    ):
        return [], [], [], set()

    refs = [
        ref for ref in parse_context_references(prompt, plugins=False)
        if (ref.kind == "file" and ref.line_start is None) or ref.kind == "url"
    ]
    if not refs:
        return [], [], [], set()

    flags = _agent_native_flags(agent)
    if not any(flags.values()):
        return [], [], [], set()

    staged_hits: dict[str, dict[str, str]] = {}
    with session["history_lock"]:
        staged = session.get("staged_native_media")
        if isinstance(staged, dict) and staged:
            for ref in refs:
                if ref.kind == "file" and ref.target in staged:
                    staged_hits[ref.target] = dict(staged[ref.target])

    prefetched_bytes: dict[str, bytes] = {}
    queued, handled_spans = resolve_native_media_file_refs(
        prompt,
        cwd,
        flags,
        staged_entries=staged_hits,
        max_attachments=max_attachments,
        max_total_bytes=max_total_bytes,
        own_home=own_home,
        _prefetched_out=prefetched_bytes,
    )
    if not queued:
        return [], [], [], set()

    upstream_av = _upstream_media_input_takes(agent)
    audio_paths, video_paths, other_records = split_local_av_records(
        queued,
        delegate_audio=upstream_av["audio"],
        delegate_video=upstream_av["video"],
    )
    local_av_paths = [*audio_paths, *video_paths]
    av_path_set = set(local_av_paths)

    other_parts: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    kept_other_records = other_records
    if other_records:
        other_parts, skipped = materialize_native_media_records(
            other_records,
            max_attachments=max_attachments,
            max_total_bytes=max_total_bytes,
            prefetched_bytes=prefetched_bytes,
        )
        if skipped:
            skipped_keys = {item.get("path") or item.get("url") for item in skipped}
            kept_other_records = [
                item for item in other_records if (item.get("path") or item.get("url")) not in skipped_keys
            ]
            kept_spans: set[tuple[int, int]] = set()
            for ref in refs:
                if (ref.start, ref.end) not in handled_spans:
                    continue
                if ref.kind == "url":
                    key = normalize_youtube_url(ref.target)
                else:
                    staged_entry = staged_hits.get(ref.target)
                    entry = staged_entry or _resolve_untracked_media_ref(ref.target, cwd, own_home=own_home)
                    key = entry.get("path") if entry else None
                if key and (key in av_path_set or key not in skipped_keys):
                    kept_spans.add((ref.start, ref.end))
            handled_spans = kept_spans

    if not local_av_paths and not other_parts:
        return [], [], [], set()

    return local_av_paths, other_parts, native_media_guidance_notes(kept_other_records), handled_spans


def consume_staged_native_media(
    session: dict,
    prompt: Any,
    handled_spans: set[tuple[int, int]],
) -> None:
    """Remove ``staged_native_media`` entries whose ``@file:`` refs were consumed by *handled_spans*."""
    if not handled_spans or not isinstance(prompt, str):
        return
    refs = [
        ref for ref in parse_context_references(prompt, plugins=False)
        if ref.kind == "file" and ref.line_start is None and (ref.start, ref.end) in handled_spans
    ]
    if not refs:
        return
    with session["history_lock"]:
        staged = session.get("staged_native_media")
        if isinstance(staged, dict):
            for ref in refs:
                staged.pop(ref.target, None)
