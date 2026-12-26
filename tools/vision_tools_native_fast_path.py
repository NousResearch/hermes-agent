"""Native video, YouTube, and audio fast-path for ``video_analyze`` (isolated from ``tools/vision_tools.py``)."""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
from urllib.request import url2pathname

import httpx

from agent import native_media_routing as _native_routing
from agent.file_safety import get_nt_namespace_error, is_nt_namespace_path, raise_if_read_blocked
from agent.gemini_urls import normalize_youtube_url
from hermes_cli.config_backend import ConfigBackendUnavailable
from tools import context as _tool_context
from tools import media_io as _media_io
from tools.media_io import is_valid_audio_bytes
from tools.registry import tool_error
from tools.vision_tools_history_budget import (
    record_embed as _record_embed,
    release_embed_key as _release_embed_key,
    reserve_embed as _reserve_embed,
)
from tools.website_policy import check_website_access

logger = logging.getLogger(__name__)

_VIDEO_MIME_TYPES = dict(_media_io.NATIVE_VIDEO_EXT_MIME)
_AUDIO_MIME_TYPES = dict(_media_io.NATIVE_AUDIO_EXT_MIME)
_AUX_AUDIO_FORMATS: dict[str, str] = {
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/flac": "flac",
    "audio/aac": "aac",
    "audio/mp4": "m4a",
    "audio/aiff": "aiff",
}

_MAX_VIDEO_BASE64_BYTES = 50 * 1024 * 1024
_MAX_NATIVE_VIDEO_BASE64_BYTES = 20 * 1024 * 1024  # 20 MB cap for multi-turn history embeds
_VIDEO_SIZE_WARN_BYTES = 20 * 1024 * 1024
_HTML_OR_TEXT_PREFIXES = (b"<!doctype", b"<html", b"<head", b"<body", b"<?xml", b"{", b"[")


def _active_main_routing_context() -> tuple[str, str, Optional[dict[str, Any]], str, str, str]:
    """Read active main-model routing context lazily to keep cold imports off the tool-load path."""
    from agent import image_routing as _image_routing  # health: allow PLC0415 -- lazy import during tool load
    from agent.auxiliary_client import _read_main_model, _read_main_provider  # health: allow PLC0415 -- auxiliary_client costs ~50 ms cold
    from hermes_cli.config import load_config  # health: allow PLC0415 -- avoid circular import with hermes_cli.config during tool-stack load
    return (
        _read_main_provider(),
        _read_main_model(),
        load_config(),
        _image_routing._runtime_main("base_url"),
        _image_routing._runtime_main("requested_provider"),
        _image_routing._runtime_main("api_mode"),
    )


def _native_tool_result_video(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    base_url: str = "",
    requested_provider: str = "",
    api_mode: str = "",
) -> bool:
    """Gate for native video tool-result delivery."""
    return (
        _native_routing.supports_video_in_tool_results(
            provider, model, cfg, base_url=base_url, api_mode=api_mode,
        )
        and _native_routing.decide_video_input_mode(
            provider,
            model,
            cfg,
            requested_provider=requested_provider,
            allow_network=False,
            base_url=base_url,
            api_mode=api_mode,
        ) == "native"
    )


def should_use_native_video_fast_path() -> bool:
    """:func:`_native_tool_result_video` for the active main model; lookup errors → False."""
    try:
        provider, model, cfg, base_url, requested_provider, api_mode = _active_main_routing_context()
        return _native_tool_result_video(
            provider,
            model,
            cfg,
            base_url=base_url,
            requested_provider=requested_provider,
            api_mode=api_mode,
        )
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError, ConfigBackendUnavailable) as exc:
        logger.debug("Native video fast-path check failed: %s", exc)
        return False


def _native_tool_result_audio(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    base_url: str = "",
    requested_provider: str = "",
    api_mode: str = "",
) -> bool:
    """Gate for native audio tool-result delivery."""
    return (
        _native_routing.supports_audio_in_tool_results(
            provider, model, cfg, base_url=base_url, api_mode=api_mode,
        )
        and _native_routing.decide_audio_input_mode(
            provider,
            model,
            cfg,
            requested_provider=requested_provider,
            allow_network=False,
            base_url=base_url,
            api_mode=api_mode,
        ) == "native"
    )


def should_use_native_audio_fast_path() -> bool:
    """:func:`_native_tool_result_audio` for the active main model; lookup errors → False."""
    try:
        provider, model, cfg, base_url, requested_provider, api_mode = _active_main_routing_context()
        return _native_tool_result_audio(
            provider,
            model,
            cfg,
            base_url=base_url,
            requested_provider=requested_provider,
            api_mode=api_mode,
        )
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError, ConfigBackendUnavailable) as exc:
        logger.debug("Native audio fast-path check failed: %s", exc)
        return False


def _has_video_container_magic(head: bytes) -> bool:
    return _media_io.is_valid_video_bytes(head)


def _parse_file_uri(raw: str) -> str:
    """Convert a ``file://`` URI (including percent-encoding, ``localhost``, Windows drive paths) to a local path.

    Preserves Windows NT/device-namespace suffixes verbatim before ``urlparse`` so ``?`` or
    ``\\\\.\\`` are never truncated or mangled past :func:`get_nt_namespace_error`.
    """
    if not raw.lower().startswith("file://"):
        return raw
    after_scheme = raw[len("file://"):]
    if is_nt_namespace_path(after_scheme):
        return after_scheme
    if after_scheme.startswith("/") and is_nt_namespace_path(after_scheme[1:]):
        return after_scheme[1:]
    parsed = urlparse(raw)
    path = url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return f"//{parsed.netloc}{path}"
    return path


def _validate_video_header_bytes(
    head: bytes, size: int, *, strict_container: bool = False, is_audio: bool = False,
) -> Optional[str]:
    if is_audio:
        if size == 0 or (strict_container and size < 4):
            return f"Audio file is empty or truncated ({size} bytes)."
        if head.lstrip()[:32].lower().startswith(_HTML_OR_TEXT_PREFIXES):
            return (
                "The audio source returned an HTML/text webpage rather than a direct audio file. "
                "Provide a direct audio file URL (.mp3/.wav/.m4a/.ogg) or a local file path."
            )
        if strict_container and not is_valid_audio_bytes(head):
            return (
                "Audio file does not have a recognized audio container header "
                "(expected MP3/WAV/OGG/OPUS/FLAC/AAC/M4A/AIFF). Refusing to embed corrupted or non-audio data."
            )
        return None
    if size == 0 or (strict_container and size < 12):
        return f"Video file is empty or truncated ({size} bytes)."
    if head.lstrip()[:32].lower().startswith(_HTML_OR_TEXT_PREFIXES):
        return (
            "The video source returned an HTML/text webpage rather than a direct video file. "
            "Provide a direct video file URL (.mp4/.webm/.mov) or a local file path "
            "(public YouTube URLs are supported directly on native Gemini 3+ routes)."
        )
    if strict_container and not _has_video_container_magic(head):
        return (
            "Video file does not have a recognized video container header "
            "(expected MP4/MOV/WebM/MKV/AVI/MPEG/FLV/Ogg/WMV). Refusing to embed corrupted or non-video data."
        )
    return None


def _open_regular_video_nofollow(resolved: Path) -> tuple[Optional[int], Optional[os.stat_result], Optional[str]]:
    """Open *resolved* as a regular file without following symlinks or blocking on FIFOs."""
    fd = _media_io._open_regular_nofollow(str(resolved), 1 << 62, allow_empty=True)
    if fd is None:
        return None, None, "Could not open media file (missing, symlink, or non-regular file)."
    try:
        return fd, os.fstat(fd), None
    except OSError as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        return None, None, f"Could not stat media file: {exc}"


def _validate_media_file_lightweight(
    video_path: Path,
    *,
    max_raw_bytes: int,
    max_base64_bytes: int,
    strict_container: bool = False,
    check_file_safety: bool = True,
    is_audio: bool = False,
) -> tuple[int, Optional[str]]:
    """Validate path safety, regular-file identity, size cap, and first 512 header bytes without full RAM read."""
    media_label = "Audio" if is_audio else "Video"
    raw_path_str = str(video_path)
    if "\x00" in raw_path_str:
        return 0, f"Invalid {media_label.lower()} source: path contains null byte."
    if check_file_safety:
        if nt_err := get_nt_namespace_error(raw_path_str, verb="Read"):
            return 0, nt_err
    try:
        resolved = video_path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        return 0, f"Could not resolve {media_label.lower()} file: {exc}"
    if check_file_safety:
        try:
            raise_if_read_blocked(str(resolved))
        except (PermissionError, ValueError) as exc:
            return 0, str(exc)
    fd, st, open_err = _open_regular_video_nofollow(resolved)
    if fd is None or st is None:
        return 0, open_err or f"Could not open {media_label.lower()} file."
    try:
        if st.st_size > max_raw_bytes:
            return st.st_size, (
                f"{media_label} too large for API: file is {st.st_size / (1024 * 1024):.1f} MB "
                f"(base64 limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
                f"Compress or trim the {media_label.lower()} and retry."
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            head = fh.read(512)
    except OSError as exc:
        return 0, f"Could not read {media_label.lower()} file: {exc}"
    finally:
        if fd >= 0:
            os.close(fd)
    size = max(st.st_size, len(head))
    if err := _validate_video_header_bytes(
        head, size, strict_container=strict_container, is_audio=is_audio,
    ):
        return size, err
    return size, None


def _read_and_encode_video_bounded(
    video_path: Path,
    mime_type: str,
    *,
    max_raw_bytes: int,
    max_base64_bytes: int,
    strict_container: bool = False,
    check_file_safety: bool = True,
    is_audio: bool = False,
    as_data_url: bool = True,
) -> tuple[int, Optional[str], Optional[str]]:
    """TOCTOU-safe single-fd bounded read, magic-byte validation, and base64 data-URL encoding."""
    media_label = "Audio" if is_audio else "Video"
    raw_path_str = str(video_path)
    if "\x00" in raw_path_str:
        return 0, None, f"Invalid {media_label.lower()} source: path contains null byte."
    if check_file_safety:
        if nt_err := get_nt_namespace_error(raw_path_str, verb="Read"):
            return 0, None, nt_err
    try:
        resolved = video_path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        return 0, None, f"Could not resolve {media_label.lower()} file: {exc}"
    if check_file_safety:
        try:
            raise_if_read_blocked(str(resolved))
        except (PermissionError, ValueError) as exc:
            return 0, None, str(exc)
    fd, st, open_err = _open_regular_video_nofollow(resolved)
    if fd is None or st is None:
        return 0, None, open_err or f"Could not open {media_label.lower()} file."
    try:
        if st.st_size > max_raw_bytes:
            return st.st_size, None, (
                f"{media_label} too large for API: file is {st.st_size / (1024 * 1024):.1f} MB "
                f"(base64 limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
                f"Compress or trim the {media_label.lower()} and retry."
            )
        chunks: list[bytes] = []
        total = 0
        limit = max_raw_bytes + 1
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while total < limit:
                chunk = fh.read(min(1024 * 1024, limit - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    except OSError as exc:
        return 0, None, f"Could not read {media_label.lower()} file: {exc}"
    finally:
        if fd >= 0:
            os.close(fd)
    if total > max_raw_bytes:
        return total, None, (
            f"{media_label} too large for API: file exceeds {max_raw_bytes / (1024 * 1024):.1f} MB "
            f"(base64 limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
            f"Compress or trim the {media_label.lower()} and retry."
        )
    raw = b"".join(chunks)
    chunks.clear()
    if err := _validate_video_header_bytes(
        raw[:512], len(raw), strict_container=strict_container, is_audio=is_audio
    ):
        return len(raw), None, err
    encoded = base64.b64encode(raw).decode("ascii")
    payload = f"data:{mime_type};base64,{encoded}" if as_data_url else encoded
    if len(payload) > max_base64_bytes:
        return len(raw), None, (
            f"{media_label} too large for API: base64 payload is {len(payload) / (1024 * 1024):.1f} MB "
            f"(limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
            f"Compress or trim the {media_label.lower()} and retry."
        )
    return len(raw), payload, None


def _detect_audio_mime_type(audio_path: Path) -> Optional[str]:
    return _AUDIO_MIME_TYPES.get(audio_path.suffix.lower())


def _detect_video_or_audio_mime_type(media_path: Path) -> tuple[Optional[str], bool]:
    suffix = media_path.suffix.lower()
    if video_mime := _VIDEO_MIME_TYPES.get(suffix):
        return video_mime, False
    if audio_mime := _AUDIO_MIME_TYPES.get(suffix):
        return audio_mime, True
    return None, False


def _is_audio_source_hint(source: str) -> bool:
    if not isinstance(source, str):
        return False
    raw = source.strip()
    if not raw:
        return False
    path_part = urlparse(raw).path if raw.lower().startswith(("http://", "https://")) else _parse_file_uri(raw)
    return Path(path_part).suffix.lower() in _AUDIO_MIME_TYPES


def _unsupported_media_format(suffix: str, *, media_label: str = "video") -> str:
    supported = ", ".join(sorted((*_VIDEO_MIME_TYPES.keys(), *_AUDIO_MIME_TYPES.keys())))
    return f"Unsupported {media_label} format: '{suffix}'. Supported: {supported}"


def _build_native_video_tool_result(
    video_url: str,
    question: str,
    video_payload_url: str,
    *,
    video_size_bytes: int = 0,
    native_youtube: bool = False,
) -> dict[str, Any]:
    text_part = (
        f"YouTube video attached natively ({video_payload_url}) — you can watch and hear it directly in this turn. "
        "Use your built-in multimodal video understanding to answer the user. "
        "(Video media is not retained in saved history on disk resume; re-call video_analyze with this URL if needed later.)"
        if native_youtube
        else (
            f"Video loaded into your context ({video_url[:200]}) — you can see and hear it natively in this turn. "
            "Use your built-in multimodal video understanding to answer the user. "
            "(Video bytes are not retained in saved history on disk resume; re-call video_analyze if needed later.)"
        )
    )
    if isinstance(question, str) and question.strip():
        text_part += f"\n\nQuestion: {question.strip()}"
    summary = (
        f"YouTube video attached natively for the main model ({video_payload_url}). Answer using built-in video understanding."
        if native_youtube
        else (
            f"Video attached natively for the main model ({video_size_bytes / (1024 * 1024):.1f} MB). "
            "Answer using built-in video understanding."
        )
    )
    meta: dict[str, Any] = {"video_url": video_url[:200], "native_video": True}
    if native_youtube:
        meta["native_youtube"] = True
    else:
        meta["size_bytes"] = video_size_bytes
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": text_part},
            {"type": "video_url", "video_url": {"url": video_payload_url}},
        ],
        "text_summary": summary,
        "meta": meta,
    }


def _build_native_audio_tool_result(
    audio_url: str,
    question: str,
    audio_mime_type: str,
    audio_base64: str,
    *,
    audio_size_bytes: int = 0,
) -> dict[str, Any]:
    mime = _media_io.normalize_audio_mime(audio_mime_type) or "audio/mpeg"
    text_part = (
        f"Audio loaded into your context ({audio_url[:200]}) — you can listen to it natively in this turn. "
        "Use your built-in multimodal audio understanding to answer the user. "
        "(Audio bytes are not retained in saved history on disk resume; re-call video_analyze if needed later.)"
    )
    if isinstance(question, str) and question.strip():
        text_part += f"\n\nQuestion: {question.strip()}"
    summary = (
        f"Audio attached natively for the main model ({audio_size_bytes / (1024 * 1024):.1f} MB). "
        "Answer using built-in audio understanding."
    )
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": text_part},
            {"type": "audio", "mime_type": mime, "data": audio_base64},
        ],
        "text_summary": summary,
        "meta": {"audio_url": audio_url[:200], "native_audio": True, "size_bytes": audio_size_bytes},
    }


def _normalize_http_scheme(url: str) -> str:
    """Lowercase an ``http://`` or ``https://`` scheme prefix without touching the host/path/query."""
    if url.lower().startswith(("http://", "https://")):
        sep = url.index("://")
        return url[:sep].lower() + url[sep:]
    return url


async def materialize_media(
    video_url: str,
    task_id: Optional[str],
    temp_paths: list,
    *,
    max_bytes: int = _MAX_VIDEO_BASE64_BYTES,
    native_video_exts: bool = False,
) -> Path:
    """Resolve a local path, ``file://`` URI, terminal-backend path, or HTTP(S) URL for video/audio."""
    from tools import vision_tools as _vt  # health: allow PLC0415 -- breaks circular import with tools.vision_tools
    from tools.image_source import (  # health: allow PLC0415 -- heavy terminal/image resolver loaded only when video_analyze runs
        ImageResolutionError, ResolveContext, _is_local_terminal_backend, local_source_spelling,
        resolve_image_source,
    )
    if not _tool_context.host_feature_enabled("media_processing"):
        raise ValueError("Video processing is not available to a hosted agent.")
    if not isinstance(video_url, str):
        raise ValueError("Invalid video source. Provide an HTTP/HTTPS URL or a valid local file path.")
    video_url = video_url.strip()
    if "\x00" in video_url:
        raise ValueError("Invalid video source: path contains null byte.")
    lowered = video_url.lower()
    if lowered.startswith("data:"):
        raise ValueError(
            "Inline data: URLs are not supported as video_url inputs; "
            "provide a local file path, a direct HTTP/HTTPS video URL, or a public YouTube URL."
        )
    allowed_video = _VIDEO_MIME_TYPES if native_video_exts else _vt._VIDEO_MIME_TYPES
    source = _parse_file_uri(video_url)
    path_like = bool(lowered) and not lowered.startswith(("http://", "https://", "data:"))
    if not _is_local_terminal_backend() and path_like:
        if nt_err := get_nt_namespace_error(source, verb="Read"):
            raise ValueError(nt_err)
        suffix = Path(source).suffix.lower()
        if suffix not in allowed_video and suffix not in _AUDIO_MIME_TYPES:
            raise ValueError(_unsupported_media_format(suffix))
        try:
            resolved = await resolve_image_source(
                source,
                ResolveContext(task_id=task_id),
                permitted=("video", "audio"),
                max_host_bytes=max_bytes,
            )
        except ImageResolutionError as exc:
            raise ValueError(f"Could not read media from terminal backend: {exc}") from exc
        temp_dir = _vt._secure_cache_dir("cache/video", "temp_video_files")
        path = temp_dir / f"terminal_video_{uuid.uuid4()}{suffix}"
        temp_paths.append(path)
        await asyncio.to_thread(_vt._write_private_bytes, path, resolved.data)
        return path
    if path_like:
        raise_if_read_blocked(source)
        local_path = Path(await asyncio.to_thread(lambda s: local_source_spelling(os.path.expanduser(s)), source))
        if await asyncio.to_thread(local_path.is_file):
            raise_if_read_blocked(str(local_path))
            return local_path
    http_url = _normalize_http_scheme(video_url)
    if await _vt._validate_image_url_async(http_url):
        blocked = check_website_access(http_url)
        if blocked:
            raise PermissionError(blocked["message"])
        url_suffix = Path(urlparse(http_url).path).suffix.lower()
        if url_suffix and url_suffix in _VIDEO_MIME_TYPES and url_suffix not in allowed_video:
            raise ValueError(_vt._unsupported_video_format(url_suffix))
        temp_dir = _vt._secure_cache_dir("cache/video", "temp_video_files")
        dl_suffix = (
            url_suffix
            if (url_suffix in allowed_video or url_suffix in _AUDIO_MIME_TYPES)
            else ".mp4"
        )
        path = temp_dir / f"temp_video_{uuid.uuid4()}{dl_suffix}"
        temp_paths.append(path)
        await _vt._download_media(
            http_url, path, 3, media_label="Video", accept="video/*,audio/*,*/*;q=0.8",
            max_bytes=max_bytes, timeout=60.0, retry_all=False)
        return path
    raise ValueError("Invalid video source. Provide an HTTP/HTTPS URL or a valid local file path.")


async def video_analyze_native(
    video_url: str, question: str, task_id: Optional[str] = None,
) -> Any:
    """Fast path for video/audio-capable native Gemini main models: returns a ``_multimodal`` envelope dict."""
    from tools import vision_tools as _vt  # health: allow PLC0415 -- breaks circular import with tools.vision_tools

    if not isinstance(video_url, str) or not video_url.strip():
        return tool_error("video_url is required", success=False)
    if "\x00" in video_url:
        return tool_error("Invalid video source: path contains null byte.", success=False)
    stripped_url = video_url.strip()
    if not stripped_url.lower().startswith(("http://", "https://", "data:")):
        if nt_err := get_nt_namespace_error(_parse_file_uri(stripped_url), verb="Read"):
            return tool_error(nt_err, success=False)
    media_hint = "audio" if _is_audio_source_hint(video_url) else "video"
    media_label = media_hint
    refusal, reserved_key = _reserve_embed(video_url, tool_name="video_analyze", media_label=media_hint)
    if refusal is not None:
        return refusal
    temp_paths: list[Path] = []
    embedded = False
    try:
        if not _tool_context.host_feature_enabled("media_processing"):
            return tool_error("Video processing is not available to a hosted agent.", success=False)
        if yt_url := normalize_youtube_url(video_url):
            blocked = check_website_access(video_url) or check_website_access(yt_url)
            if blocked:
                return tool_error(blocked["message"], success=False)
            logger.info("video_analyze: native YouTube fast path")
            embedded = True
            if reserved_key is None:
                _record_embed(video_url)
            return _build_native_video_tool_result(
                video_url=video_url, question=question, video_payload_url=yt_url, native_youtube=True)

        if _tool_context.is_interrupted():
            return tool_error("Interrupted", success=False)
        max_raw_bytes = max(((_MAX_NATIVE_VIDEO_BASE64_BYTES - 64) * 3) // 4, 0)
        temp_video_path = await materialize_media(
            video_url, task_id, temp_paths, max_bytes=max_raw_bytes, native_video_exts=True,
        )
        detected_mime, is_audio = _detect_video_or_audio_mime_type(temp_video_path)
        if not detected_mime:
            return tool_error(_unsupported_media_format(temp_video_path.suffix, media_label=media_hint), success=False)
        media_label = "audio" if is_audio else "video"
        if is_audio != (media_hint == "audio"):
            gate = should_use_native_audio_fast_path if is_audio else should_use_native_video_fast_path
            if not await asyncio.to_thread(gate):
                return tool_error(
                    f"Resolved media is {media_label}, but native {media_label} fast-path is disabled for the active model/route.",
                    success=False,
                )
        video_size_bytes, media_payload, err = await _vt._run_encode_on_cpu_executor(
            _read_and_encode_video_bounded,
            temp_video_path,
            detected_mime,
            max_raw_bytes=max_raw_bytes,
            max_base64_bytes=_MAX_NATIVE_VIDEO_BASE64_BYTES,
            strict_container=True,
            check_file_safety=temp_video_path not in temp_paths,
            is_audio=is_audio,
            as_data_url=not is_audio,
        )
        if err or not media_payload:
            logger.warning("video_analyze: native %s rejected", media_label)
            return tool_error(err or f"Native {media_label} encoding failed.", success=False)
        embedded = True
        if reserved_key is None:
            _record_embed(video_url)
        if is_audio:
            return _build_native_audio_tool_result(
                audio_url=video_url, question=question, audio_mime_type=detected_mime,
                audio_base64=media_payload, audio_size_bytes=video_size_bytes)
        return _build_native_video_tool_result(
            video_url=video_url, question=question, video_payload_url=media_payload,
            video_size_bytes=video_size_bytes)
    except (OSError, ValueError, PermissionError, httpx.HTTPError) as exc:
        logger.warning("Native %s fast path failed (%s)", media_label, type(exc).__name__)
        return tool_error(f"Native {media_label} failed: {exc}", success=False)
    finally:
        if reserved_key is not None and not embedded:
            _release_embed_key(reserved_key)
        for path in temp_paths:
            _vt._unlink_quietly(path)


async def aux_audio_analyze_tool(
    audio_url: str, user_prompt: str, model: str | None = None, task_id: Optional[str] = None,
) -> str:
    """Analyze a standalone audio file via auxiliary multimodal LLM when native audio fast-path is off."""
    from tools import vision_tools as _vt  # health: allow PLC0415 -- breaks circular import with tools.vision_tools

    async def stage(prompt: str, debug_call_data: dict, temp_paths: list) -> tuple:
        temp_path = await materialize_media(audio_url, task_id, temp_paths)
        detected_mime = _detect_audio_mime_type(temp_path)
        if not detected_mime:
            raise ValueError(_unsupported_media_format(temp_path.suffix, media_label="audio"))
        max_raw_bytes = ((_MAX_VIDEO_BASE64_BYTES - 64) * 3) // 4
        size_bytes, raw_b64, err = await _vt._run_encode_on_cpu_executor(
            _read_and_encode_video_bounded,
            temp_path,
            detected_mime,
            max_raw_bytes=max_raw_bytes,
            max_base64_bytes=_MAX_VIDEO_BASE64_BYTES,
            strict_container=False,
            check_file_safety=temp_path not in temp_paths,
            is_audio=True,
            as_data_url=False,
        )
        if err or not raw_b64:
            raise ValueError(err or "Could not encode audio file.")
        debug_call_data["video_size_bytes"] = size_bytes
        audio_fmt = _AUX_AUDIO_FORMATS.get(_media_io.normalize_audio_mime(detected_mime), "mp3")
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": raw_b64, "format": audio_fmt}},
            ],
        }]
        call_kwargs = _vt._aux_call_kwargs(messages, model, 180.0, min_timeout=180.0)
        analysis = await _vt._call_vision_llm(call_kwargs, "Empty audio response, retrying once")
        return analysis, None

    return await _vt._run_analysis("video", audio_url, user_prompt, model, stage)


async def handle_video_analyze(args: dict[str, Any], **kw: Any) -> Any:
    """Thin dispatcher called by ``tools/vision_tools.py:_handle_video_analyze``."""
    from tools import vision_tools as _vt  # health: allow PLC0415 -- breaks circular import with tools.vision_tools

    video_url, raw_question = args.get("video_url", ""), args.get("question", "")
    if not isinstance(video_url, str) or not video_url.strip():
        return tool_error("video_url must be a non-empty string.", success=False)
    question = raw_question if isinstance(raw_question, str) else str(raw_question or "")
    task_id = kw.get("task_id")
    is_audio = _is_audio_source_hint(video_url)
    use_native = await asyncio.to_thread(
        should_use_native_audio_fast_path if is_audio else should_use_native_video_fast_path
    )
    if use_native:
        return await video_analyze_native(video_url, question, task_id=task_id)
    if is_audio:
        full_prompt = (
            "Fully listen to and analyze this audio, including speech/transcription, "
            "tone, music, sound effects, and timing. Then answer the following question:"
            f"\n\n{question}"
        )
        model = _vt._configured_aux_model(("video", "vision"), ("AUXILIARY_VIDEO_MODEL", "AUXILIARY_VISION_MODEL"))
        return await aux_audio_analyze_tool(video_url, full_prompt, model, task_id=task_id)
    full_prompt = (
        "Fully describe and explain everything happening in this video, "
        "including visual content, motion, audio cues, text overlays, and scene "
        f"transitions. Then answer the following question:\n\n{question}"
    )
    model = _vt._configured_aux_model(("video", "vision"), ("AUXILIARY_VIDEO_MODEL", "AUXILIARY_VISION_MODEL"))
    return await _vt.video_analyze_tool(video_url, full_prompt, model, task_id=task_id)
