"""Attachment parsers, classification and materialization for the API server.

Parsers turn Chat/Responses attachment parts into :class:`AttachmentRef`
values; :func:`materialize_attachment` resolves those refs to cached files
(or inlined text / image data URLs). Validators raise
``ValueError("<code>:<message>")``; the routes turn that into a 400/404.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import re
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Literal
from urllib.parse import urljoin, urlparse

import aiohttp

from gateway.platforms.base import (
    CachedMedia,
    SUPPORTED_DOCUMENT_TYPES,
    _TEXT_INJECT_EXTENSIONS,
    cache_audio_from_bytes_async,
    cache_document_from_bytes_async,
    cache_image_from_bytes_async,
    cache_media_bytes_async,
    cache_video_from_bytes_async,
    get_inbound_media_max_bytes,
    read_httpx_body_with_limit,
    validate_inbound_media_size,
)

__all__ = [
    "AttachmentRef",
    "MaterializedAttachment",
    "classify_attachment",
    "materialize_attachment",
    "materialize_content",
    "parse_chat_part",
    "parse_responses_part",
    "ref_to_parts",
    "request_body_max_bytes",
    "try_parse_audio_marker",
    "validate_base64_size",
]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

_IMAGE_EXTS = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".webp": "image/webp", ".gif": "image/gif", ".heic": "image/heic",
    ".heif": "image/heif", ".avif": "image/avif",
}
# Only an image when magic sniffing confirms the container.
_AMBIGUOUS_IMAGE_EXTS = {
    ".bmp": "image/bmp", ".svg": "image/svg+xml", ".tiff": "image/tiff",
}
_AUDIO_EXTS = {
    ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/opus",
    ".mp3": "audio/mpeg", ".mpeg": "audio/mpeg", ".mpga": "audio/mpeg",
    ".wav": "audio/wav", ".m4a": "audio/m4a", ".flac": "audio/flac",
    ".m2a": "audio/mpeg", ".aac": "audio/aac", ".amr": "audio/amr",
    ".caf": "audio/x-caf", ".webm": "audio/webm",
}
_VIDEO_EXTS = {
    ".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
    ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".3gp": "video/3gpp",
}
_FORMAT_TO_MIME = {
    "wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg", "oga": "audio/ogg",
    "opus": "audio/opus", "m4a": "audio/m4a", "flac": "audio/flac",
    "aac": "audio/aac", "amr": "audio/amr", "caf": "audio/x-caf",
    "webm": "audio/webm", "mpeg": "audio/mpeg", "mpga": "audio/mpeg", "m2a": "audio/mpeg",
}
# MIME -> extension reverse lookup (first table wins) for unnamed attachments.
_MIME_TO_EXT: dict[str, str] = {}
for _table in (_IMAGE_EXTS, _VIDEO_EXTS, _AUDIO_EXTS, SUPPORTED_DOCUMENT_TYPES):
    for _ext, _mime in _table.items():
        _MIME_TO_EXT.setdefault(_mime, _ext)
_MIME_TO_EXT.setdefault("audio/mp4", ".m4a")  # ftypM4A sniffs as audio/mp4
_DOCUMENT_MIMES = frozenset(SUPPORTED_DOCUMENT_TYPES.values())
_TEXT_DOCUMENT_MIMES = frozenset(
    mime for ext, mime in SUPPORTED_DOCUMENT_TYPES.items() if ext in _TEXT_INJECT_EXTENSIONS)
_BINARY_DOCUMENT_MIMES = _DOCUMENT_MIMES - _TEXT_DOCUMENT_MIMES
_CANONICAL_AUDIO_MIMES = {"audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3"}


def _sniff(header: bytes) -> tuple[str, str] | None:
    if not header:
        return None
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image", "image/jpeg"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image", "image/gif"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image", "image/webp"
    if header.startswith(b"BM"):
        return "image", "image/bmp"
    if header.startswith((b"II*\x00", b"MM\x00*")):
        return "image", "image/tiff"
    if header.lstrip().startswith(b"<svg") or (
            header.lstrip().startswith(b"<?xml") and b"<svg" in header[:512].lower()):
        return "image", "image/svg+xml"
    if header.startswith(b"%PDF-"):
        return "document", "application/pdf"
    if header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        return "document", "application/zip"
    if header.startswith(b"ID3") or (
            len(header) >= 4 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
            and (header[1] >> 1) & 0x03 == 0x01  # layer bits: 01 = Layer III
            and (header[1] >> 3) & 0x03 != 0x01  # version bits: 01 is reserved
            and (header[2] >> 4) not in (0, 15)  # bitrate index: 0/15 are reserved
            and (header[2] >> 2) & 0x03 != 3):  # sampling index: 11 is reserved
        # A bare 0xFF 0xFE sync (UTF-16 LE BOM / Layer I bits) must not
        # hijack a declared text/plain body now that sniffing runs first.
        return "audio", "audio/mpeg"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "audio", "audio/wav"
    if header.startswith(b"OggS"):
        return "audio", "audio/ogg"
    if header.startswith(b"fLaC"):
        return "audio", "audio/flac"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        brand = header[8:12] if len(header) >= 12 else b""
        if brand == b"M4A ":
            return "audio", "audio/mp4"
        if brand in (b"heic", b"heix", b"hevc"):
            return "image", "image/heic"
        if brand == b"mif1":
            return "image", "image/heif"
        # avc1/mp41/isom/M4V and unknown brands keep the video/mp4 fallback.
        return "video", "video/mp4"
    return None


def _declared_document_mime(mime: str) -> str:
    """Keep a declared non-media MIME when sniffing can't name the attachment."""
    if mime and not mime.startswith(("image/", "audio/", "video/")):
        return mime
    return "application/octet-stream"


def classify_attachment(ext: str, mime: str | None, header: bytes = b"",
                        *, kind_hint: str | None = None) -> tuple[str, str]:
    """Return ``(kind, canonical_mime)`` for an attachment.

    Sniffed bytes first, then extension, then declared MIME, then
    ``kind_hint`` as a tie-breaker only when the first three are
    inconclusive. Ambiguous extensions (``.bmp``/``.svg``/``.tiff``) fall
    back to a document only when sniffing is inconclusive.
    """
    ext = (ext or "").strip().lower()
    if ext and not ext.startswith("."):
        ext = f".{ext}"
    mime = (mime or "").strip().lower().split(";", 1)[0].strip()
    sniffed = _sniff(header or b"")
    if sniffed is not None:
        return sniffed
    if ext in _AMBIGUOUS_IMAGE_EXTS:
        return "document", _declared_document_mime(mime)
    if ext in _IMAGE_EXTS:
        return "image", _IMAGE_EXTS[ext]
    if ext == ".webm" and mime.startswith("audio/"):
        return "audio", _AUDIO_EXTS[ext]
    if ext in _VIDEO_EXTS:
        return "video", _VIDEO_EXTS[ext]
    if ext in _AUDIO_EXTS:
        return "audio", _AUDIO_EXTS[ext]
    if ext in SUPPORTED_DOCUMENT_TYPES:
        return "document", SUPPORTED_DOCUMENT_TYPES[ext]
    if mime.startswith("image/"):
        return "image", mime
    if mime.startswith("audio/"):
        return "audio", mime
    if mime.startswith("video/"):
        return "video", mime
    if mime in _DOCUMENT_MIMES or mime.startswith("text/"):
        return "document", mime
    hint = kind_hint.strip().lower() if isinstance(kind_hint, str) else ""
    if hint in ("image", "audio", "video"):
        return hint, mime if mime.startswith(f"{hint}/") else "application/octet-stream"
    return "document", _declared_document_mime(mime)


# ---------------------------------------------------------------------------
# Refs and parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttachmentRef:
    kind_hint: str | None
    source: Literal["base64", "url", "file_id"]
    data: str | None = None
    url: str | None = None
    file_id: str | None = None
    filename: str | None = None
    mime: str | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        if self.filename is not None and not isinstance(self.filename, str):
            raise ValueError("invalid_content_part:filename must be a string.")


def _optional_filename(value: Any) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError("invalid_content_part:filename must be a string.")
    return value


def _data_or_base64_ref(value: Any, *, kind_hint: str | None = None,
                        filename: str | None = None, detail: str | None = None) -> AttachmentRef:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid_content_part:Attachment data must be a non-empty base64 string or data URL.")
    text = value.strip()
    if text.lower().startswith("data:"):
        header, sep, data = text.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("invalid_content_part:Data URL attachments must be base64-encoded.")
        if not data.strip():
            raise ValueError("invalid_content_part:Data URL attachments must include data.")
        mime = header[5:].split(";", 1)[0].strip() or None
        return AttachmentRef(kind_hint=kind_hint, source="base64", data=data.strip(),
                             filename=filename, mime=mime, detail=detail)
    return AttachmentRef(kind_hint=kind_hint, source="base64", data=text,
                         filename=filename, detail=detail)


def _file_id_ref(file_id: Any, *, files_store=None, kind_hint: str | None = None,
                 filename: str | None = None, detail: str | None = None) -> AttachmentRef:
    if not isinstance(file_id, str) or not file_id.strip():
        raise ValueError("invalid_content_part:Attachment file_id must be a non-empty string.")
    if files_store is None:
        raise ValueError(f"file_id_not_supported_yet:{file_id}")
    return AttachmentRef(kind_hint=kind_hint, source="file_id", file_id=file_id,
                         filename=filename, detail=detail)


def parse_chat_part(part: dict, *, files_store=None) -> AttachmentRef:
    inner = part.get("file") if isinstance(part, dict) else None
    if not isinstance(inner, dict):
        inner = part if isinstance(part, dict) else {}
    filename = _optional_filename(inner.get("filename"))
    if inner.get("file_data") is not None:
        return _data_or_base64_ref(inner["file_data"], filename=filename)
    if inner.get("file_id"):
        return _file_id_ref(inner["file_id"], files_store=files_store, filename=filename)
    raise ValueError("invalid_content_part:File parts must include file_data or file_id.")


def parse_responses_part(part: dict, *, files_store=None) -> AttachmentRef:
    if not isinstance(part, dict):
        raise ValueError("invalid_content_part:Attachment parts must be objects.")
    ptype = part.get("type")
    filename = _optional_filename(part.get("filename"))
    detail = part.get("detail")
    if ptype == "input_file":
        if part.get("file_data") is not None:
            return _data_or_base64_ref(part["file_data"], filename=filename, detail=detail)
        if part.get("file_url"):
            url = part["file_url"]
            if not isinstance(url, str) or not url.strip().lower().startswith("https://"):
                raise ValueError(f"invalid_file_url:{url}")
            return AttachmentRef(kind_hint=None, source="url", url=url,
                                 filename=filename, detail=detail)
        if part.get("file_id"):
            return _file_id_ref(part["file_id"], files_store=files_store,
                                filename=filename, detail=detail)
        raise ValueError("invalid_content_part:input_file parts must include file_data, file_url or file_id.")
    if ptype == "input_image":
        if part.get("file_id"):
            return _file_id_ref(part["file_id"], files_store=files_store, kind_hint="image",
                                filename=filename, detail=detail)
        raise ValueError("invalid_content_part:input_image parts must include file_id.")
    if ptype == "input_audio":
        if part.get("file_id"):
            return _file_id_ref(part["file_id"], files_store=files_store, kind_hint="audio",
                                filename=filename, detail=detail)
        audio_url = part.get("audio_url")
        if isinstance(audio_url, str) and audio_url.strip():
            if audio_url.strip().lower().startswith("data:"):
                return _data_or_base64_ref(audio_url, kind_hint="audio",
                                           filename=filename, detail=detail)
            if audio_url.strip().lower().startswith("https://"):
                return AttachmentRef(kind_hint="audio", source="url", url=audio_url,
                                     filename=filename, detail=detail)
            raise ValueError(f"invalid_file_url:{audio_url}")
        payload = part.get("input_audio")
        if isinstance(payload, dict) and payload.get("data") is not None:
            fmt = str(payload.get("format") or "").strip().lower()
            return AttachmentRef(kind_hint="audio", source="base64", data=payload["data"],
                                 filename=filename, mime=_FORMAT_TO_MIME.get(fmt), detail=detail)
        raise ValueError("invalid_content_part:input_audio parts must include audio_url, input_audio or file_id.")
    raise ValueError(f"invalid_content_part:Unsupported attachment part type: {ptype!r}.")


def _validate_attachment_size(size: int, media_type: str, max_bytes: int | None) -> None:
    try:
        validate_inbound_media_size(size, media_type=media_type, max_bytes=max_bytes)
    except ValueError as exc:
        raise ValueError(f"file_too_large:{exc}") from None


def validate_base64_size(data: str, media_type: str, max_bytes: int | None = None) -> None:
    padding = 2 if data.endswith("==") else int(data.endswith("="))
    _validate_attachment_size((len(data) // 4) * 3 - padding, media_type, max_bytes)


def _validate_base64(data: Any) -> str:
    if not isinstance(data, str) or not data.strip():
        raise ValueError("invalid_content_part:Audio data must be non-empty base64.")
    text = data.strip()
    validate_base64_size(text, "audio", get_inbound_media_max_bytes())
    try:
        base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("invalid_content_part:Audio data must be valid base64.") from None
    return text


def try_parse_audio_marker(part: dict) -> AttachmentRef | None:
    """Ref for non-canonical audio, else None (wav/mp3 / non-audio keep old paths)."""
    if not isinstance(part, dict) or part.get("type") != "input_audio":
        return None
    filename = _optional_filename(part.get("filename"))
    if part.get("file_id"):
        return None
    payload = part.get("input_audio")
    if isinstance(payload, dict) and payload.get("data") is not None:
        fmt = str(payload.get("format") or "").strip().lower()
        if fmt in ("wav", "mp3") or not fmt:
            return None
        return AttachmentRef(kind_hint="audio", source="base64", data=_validate_base64(payload["data"]),
                             filename=filename, mime=_FORMAT_TO_MIME.get(fmt),
                             detail=part.get("detail"))
    audio_url = part.get("audio_url")
    if not isinstance(audio_url, str) or not audio_url.strip():
        return None
    text = audio_url.strip()
    if text.lower().startswith("data:"):
        header, sep, data = text.partition(",")
        if not sep or ";base64" not in header.lower():
            return None
        mime = header[5:].split(";", 1)[0].strip().lower()
        if mime in _CANONICAL_AUDIO_MIMES:
            return None
        return AttachmentRef(kind_hint="audio", source="base64", data=_validate_base64(data),
                             filename=filename, mime=mime or None,
                             detail=part.get("detail"))
    if text.lower().startswith("https://"):
        return AttachmentRef(kind_hint="audio", source="url", url=text,
                             filename=filename, detail=part.get("detail"))
    return None


# ---------------------------------------------------------------------------
# Materialization
# ---------------------------------------------------------------------------


def request_body_max_bytes() -> int:
    limit = get_inbound_media_max_bytes()
    if limit <= 0:
        return 0
    return (limit * 4 + 2) // 3 + 1_048_576


@dataclass
class MaterializedAttachment:
    kind: str
    mime: str
    filename: str
    path: str
    sha256: str
    data_url: str | None = None
    text: str | None = None
    cached: Any = None


async def _awaitable(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _call_fetch_url(fetch_url: Any, url: str, max_bytes: int) -> bytes:
    try:
        params = list(inspect.signature(fetch_url).parameters.values())
    except (TypeError, ValueError):
        return await _awaitable(fetch_url(url, max_bytes))
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    has_var = any(p.kind == p.VAR_POSITIONAL for p in params)
    if has_var or len(positional) >= 2:
        return await _awaitable(fetch_url(url, max_bytes))
    if any(p.kind == p.KEYWORD_ONLY and p.name == "max_bytes" for p in params):
        return await _awaitable(fetch_url(url, max_bytes=max_bytes))
    return await _awaitable(fetch_url(url))


async def _call_cache_fn(cache_fn: Any, data: bytes, *, filename: str, mime_type: str,
                         default_kind: str | None = None) -> Any:
    try:
        params = inspect.signature(cache_fn).parameters
    except (TypeError, ValueError):
        return await _awaitable(cache_fn(data, filename=filename, mime_type=mime_type))
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return await _awaitable(cache_fn(data, filename=filename, mime_type=mime_type,
                                         default_kind=default_kind))
    kwargs = {name: value for name, value in (("filename", filename), ("mime_type", mime_type),
                                              ("default_kind", default_kind))
              if name in params}
    return await _awaitable(cache_fn(data, **kwargs))


async def _cache_authoritatively(data: bytes, *, filename: str, ext: str,
                                 mime: str, kind: str) -> CachedMedia | None:
    """Cache real bytes under the authoritative kind; filename inference can disagree."""
    if kind == "document":
        return await cache_media_bytes_async(data, filename=filename, mime_type=mime,
                                             default_kind=kind)
    display = re.sub(r"[^\w.\- ]", "_", filename) if filename else (ext.lstrip(".") or "file")
    if kind == "image":
        try:
            path = await cache_image_from_bytes_async(data, ext=ext or ".jpg")
        except ValueError:
            return None
    elif kind == "video":
        path = await cache_video_from_bytes_async(data, ext=ext or ".mp4")
    else:
        path = await cache_audio_from_bytes_async(data, ext=ext or ".ogg")
    return CachedMedia(path, mime, kind, display)


async def _resolve_attachment(ref, files_store, fetch_url, max_bytes) -> tuple[AttachmentRef, bytes]:
    if ref.source == "base64":
        data = (ref.data or "").strip()
        validate_base64_size(data, "media", max_bytes)
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("invalid_content_part:Attachment base64 data is malformed.") from None
        validate_inbound_media_size(len(raw), media_type="media", max_bytes=max_bytes)
    elif ref.source == "url":
        raw = await _call_fetch_url(fetch_url or _fetch_url_bytes, ref.url or "", max_bytes)
    elif ref.source == "file_id":
        if files_store is None:
            raise ValueError(f"file_id_not_supported_yet:{ref.file_id}")
        record = await _awaitable(files_store.get(ref.file_id))
        if record is None:
            raise ValueError("file_not_found:Referenced file was not found in this profile.")
        _validate_attachment_size(record["size"], "media", max_bytes)
        raw = await _awaitable(files_store.read(ref.file_id))
        if raw is None:
            raise ValueError("file_not_found:Referenced file was not found in this profile.")
        _validate_attachment_size(len(raw), "media", max_bytes)
        ref = replace(ref, filename=ref.filename or record.get("filename"),
                      mime=ref.mime or record.get("mime_type"))
    else:
        raise ValueError(f"invalid_content_part:Unknown attachment source: {ref.source!r}.")
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("invalid_content_part:Attachment source did not return bytes.")
    return ref, bytes(raw)


async def materialize_attachment(ref, *, files_store=None, fetch_url=None, cache_fn=None,
                                 max_bytes=None, seen=None) -> MaterializedAttachment:
    if max_bytes is None:
        max_bytes = get_inbound_media_max_bytes()
    ref, raw = await _resolve_attachment(ref, files_store, fetch_url, max_bytes)
    digest = hashlib.sha256(raw).hexdigest()
    entry = seen.get(digest) if seen is not None else None
    ext = ref.filename.rsplit(".", 1)[-1] if ref.filename and "." in ref.filename else ""
    kind, mime = classify_attachment(ext, ref.mime, raw[:512], kind_hint=ref.kind_hint)
    filename = ref.filename or f"attachment{_MIME_TO_EXT.get(mime, '')}"
    # The cache reclassifies by filename/MIME alone, so give it the
    # authoritative extension (stem preserved) instead of a lying label.
    cache_filename = filename
    cache_ext = _MIME_TO_EXT.get(mime)
    if cache_ext and "." in filename[1:]:
        cache_filename = f"{filename.rsplit('.', 1)[0]}{cache_ext}"
    elif cache_ext:
        cache_filename = f"{filename}{cache_ext}"
    if entry is not None:
        cached, image_mime = entry
        # A new label cannot promote rejected or unvalidated bytes to an image.
        if kind == "image":
            if image_mime is None:
                kind = "document"
            else:
                mime = image_mime
        if isinstance(cached, CachedMedia):
            cached = replace(cached, display_name=filename, kind=kind, media_type=mime)
        elif is_dataclass(cached) and hasattr(cached, "display_name"):
            cached = replace(cached, display_name=filename)
    else:
        if cache_fn is None:
            cached = await _cache_authoritatively(
                raw, filename=cache_filename, ext=cache_ext or "", mime=mime, kind=kind)
        else:
            cached = await _call_cache_fn(cache_fn, raw, filename=cache_filename,
                                          mime_type=mime, default_kind=kind)
        if cached is None:
            kind = "document"
            cached = await cache_document_from_bytes_async(raw, filename)
            if not cached:
                raise ValueError("invalid_content_part:Attachment could not be cached.")
        if seen is not None:
            seen[digest] = (cached, mime if kind == "image" else None)
    if isinstance(cached, str):
        path, cached_obj = cached, None
    else:
        path, cached_obj = (getattr(cached, "path", "") or ""), cached
    data_url = (f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
                if kind == "image" else None)
    text = None
    file_ext = "." + ext.lower() if ext else ""
    declared_mime = (ref.mime or "").strip().lower().split(";", 1)[0].strip()
    if (kind == "document" and len(raw) <= 100_000
            and mime not in _BINARY_DOCUMENT_MIMES
            and declared_mime not in _BINARY_DOCUMENT_MIMES
            and (mime.startswith("text/") or mime in _TEXT_DOCUMENT_MIMES
                 or (mime == "application/octet-stream" and file_ext in _TEXT_INJECT_EXTENSIONS))):
        if file_ext in _TEXT_INJECT_EXTENSIONS:
            text = raw.decode("utf-8", errors="replace")
        else:
            # MIME-only (e.g. extensionless README or unnamed): only inline real UTF-8.
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = None
    return MaterializedAttachment(kind=kind, mime=mime, filename=filename, path=path,
                                  sha256=digest, data_url=data_url, text=text, cached=cached_obj)


def ref_to_parts(ref, materialized: MaterializedAttachment) -> list[dict]:
    if materialized.kind == "image" and materialized.data_url:
        image_url: dict[str, Any] = {"url": materialized.data_url}
        if ref.detail:
            image_url["detail"] = ref.detail
        return [{"type": "image_url", "image_url": image_url}]
    if materialized.text is not None:
        return [{"type": "text", "text": f"[Content of {materialized.filename}]: {materialized.text}"}]
    if materialized.cached is not None and hasattr(materialized.cached, "context_note"):
        return [{"type": "text", "text": materialized.cached.context_note()}]
    return [{"type": "text",
             "text": f"[Attachment '{materialized.filename}' saved at: {materialized.path}]"}]


async def materialize_content(content, *, role, files_store=None, fetch_url=None, cache_fn=None,
                              max_bytes=None, seen=None) -> Any:
    if not isinstance(content, list):
        return content
    out: list[Any] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "__attachment__":
            if role != "user":
                raise ValueError("invalid_content_part:Attachments are only allowed on user messages.")
            try:
                ref = AttachmentRef(**part["attachment"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("invalid_content_part:Malformed attachment marker.") from None
            materialized = await materialize_attachment(
                ref, files_store=files_store, fetch_url=fetch_url, cache_fn=cache_fn,
                max_bytes=max_bytes, seen=seen)
            out.extend(ref_to_parts(ref, materialized))
        else:
            out.append(part)
    return out


_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 10


async def _fetch_url_bytes(url, max_bytes) -> bytes:
    """Fetch an https URL under the media cap, using the gateway SSRF policy."""
    parsed = urlparse(url or "")
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"ssrf_blocked:{url}")
    if max_bytes is None:
        max_bytes = get_inbound_media_max_bytes()
    # Import at call time so tests can monkeypatch utils.url_safety.
    from utils.url_safety import async_is_safe_url

    try:
        async with asyncio.timeout(30):
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                current = url
                for _ in range(_MAX_REDIRECTS + 1):
                    hop = urlparse(current)
                    if (hop.scheme != "https" or not hop.hostname
                            or not await async_is_safe_url(current)):
                        raise ValueError("Blocked URL targeting a private or internal address")
                    async with session.get(current, allow_redirects=False) as resp:
                        location = resp.headers.get("Location")
                        if resp.status in _REDIRECT_STATUSES and location:
                            current = urljoin(current, location)
                            continue
                        if not 200 <= resp.status < 300:
                            raise ValueError(f"file_download_failed:HTTP {resp.status}")
                        try:
                            return await read_httpx_body_with_limit(
                                resp, media_type="attachment",
                                body=resp.content.iter_chunked(64 * 1024), max_bytes=max_bytes)
                        except ValueError as exc:
                            raise ValueError(f"file_too_large:{exc}") from None
                raise ValueError("Too many redirects")
    except ValueError as exc:
        # Blocked hops raise ValueError; the file_* errors raised above pass
        # through unchanged.
        if str(exc).startswith(("file_too_large:", "file_download_failed:")):
            raise
        raise ValueError(f"ssrf_blocked:{url}") from None
    except (aiohttp.ClientError, TimeoutError) as exc:
        raise ValueError("file_download_failed:Could not download attachment.") from exc
