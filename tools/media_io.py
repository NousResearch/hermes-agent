"""Shared bounded, symlink-safe media file I/O and MIME/magic validation helpers."""
from __future__ import annotations

import errno
import os
import stat
from typing import Optional

from speech.audio_container import sniff_container
from tools.pdf_redaction import (
    _decode_ascii85,
    _extract_pdf_strings,
    _extract_pdf_text_for_redaction,
    pdf_has_redacted_text,
)

MAX_NATIVE_MEDIA_RAW_BYTES = 15 * 1024 * 1024  # ~20 MB base64 inline cap
MAX_NATIVE_MEDIA_TURN_RAW_BYTES = 20 * 1024 * 1024  # ~26.7 MB base64 aggregate per-turn cap

_AUDIO_MIME_ALIASES: dict[str, str] = {
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/x-pn-wav": "audio/wav",
    "audio/x-flac": "audio/flac",
    "audio/x-m4a": "audio/mp4",
    "audio/m4a": "audio/mp4",
    "audio/x-mp4": "audio/mp4",
    "audio/x-aiff": "audio/aiff",
    "audio/x-mpeg": "audio/mpeg",
    "audio/mp3": "audio/mpeg",
    "audio/x-ogg": "audio/ogg",
    "audio/x-aac": "audio/aac",
}

NATIVE_AUDIO_EXT_MIME: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".m4a": "audio/mp4",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}

NATIVE_VIDEO_EXT_MIME: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".3gp": "video/3gpp",
    ".flv": "video/x-flv",
    ".wmv": "video/wmv",
}

_ISO_BMFF_VIDEO_BOXES = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
_ISO_BMFF_IMAGE_BRANDS = frozenset({
    b"avif", b"avis", b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis",
})
_ASF_MAGIC = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"

_TEXT_SPOOF_PREFIXES = (
    b"<!doctype",
    b"<html",
    b"<head",
    b"<body",
    b"<script",
    b"<?xml",
    b"<svg",
    b"{",
    b"[",
)


def normalize_audio_mime(mime: str) -> str:
    """Normalize non-canonical ``audio/x-*`` MIME aliases to canonical Gemini/Interactions types."""
    low = (mime or "").split(";", 1)[0].strip().lower()
    return _AUDIO_MIME_ALIASES.get(low, low)


def _open_regular_nofollow_checked(
    path: str, max_file_bytes: int, *, allow_empty: bool = False,
) -> tuple[Optional[int], str]:
    """Open a regular local file without following symlinks or blocking on FIFOs.

    Returns ``(fd, status)`` where ``status`` is ``"ok"``, ``"oversize"``, ``"empty"``,
    ``"not_regular_or_symlink"``, or ``"os_error"``.
    """
    if not path or max_file_bytes <= 0:
        return None, "os_error"
    has_nofollow = hasattr(os, "O_NOFOLLOW")
    lst = None
    if not has_nofollow:
        try:
            lst = os.lstat(path)
        except OSError:
            return None, "os_error"
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            return None, "not_regular_or_symlink"
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, "not_regular_or_symlink"
        return None, "os_error"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None, "not_regular_or_symlink"
        if lst is not None:
            same_id = (
                (st.st_ino == lst.st_ino and st.st_dev == lst.st_dev)
                if (lst.st_ino or st.st_ino)
                else (st.st_size == lst.st_size and st.st_mtime_ns == lst.st_mtime_ns)
            )
            if not same_id:
                os.close(fd)
                return None, "not_regular_or_symlink"
        if st.st_size < 0:
            os.close(fd)
            return None, "os_error"
        if not allow_empty and st.st_size == 0:
            os.close(fd)
            return None, "empty"
        if st.st_size > max_file_bytes:
            os.close(fd)
            return None, "oversize"
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None, "os_error"
    return fd, "ok"


def _open_regular_nofollow(path: str, max_file_bytes: int, *, allow_empty: bool = False) -> Optional[int]:
    """Open a regular local file without following symlinks or blocking on FIFOs.

    Uses ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_BINARY``. On platforms lacking
    ``O_NOFOLLOW`` (Windows), performs an ``os.lstat`` symlink pre-check and
    verifies inode/device identity after ``os.fstat``.
    """
    fd, _status = _open_regular_nofollow_checked(path, max_file_bytes, allow_empty=allow_empty)
    return fd


def peek_file_header_and_size_nofollow(
    path: str,
    *,
    max_file_bytes: int = MAX_NATIVE_MEDIA_RAW_BYTES,
    header_bytes: int = 64,
) -> Optional[tuple[bytes, int]]:
    """Validate a regular local file via ``O_NOFOLLOW`` + ``O_NONBLOCK`` + ``fstat``
    (``0 < size <= max_file_bytes``) and return ``(head, st_size)`` without loading the file."""
    if header_bytes <= 0 or max_file_bytes <= 0:
        return None
    fd = _open_regular_nofollow(path, max_file_bytes)
    if fd is None:
        return None
    try:
        size = os.fstat(fd).st_size
        fp = os.fdopen(fd, "rb")
        fd = -1
        with fp:
            head = fp.read(header_bytes)
        return (head, size) if head else None
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def read_file_bounded_nofollow_checked(
    path: str, *, max_bytes: int = MAX_NATIVE_MEDIA_RAW_BYTES,
) -> tuple[Optional[bytes], str]:
    """Return ``(data, status)`` where status is ``"ok"``, ``"oversize"``,
    ``"empty"``, ``"not_regular_or_symlink"``, or ``"os_error"``."""
    fd, status = _open_regular_nofollow_checked(path, max_bytes)
    if fd is None:
        return None, status
    try:
        fp = os.fdopen(fd, "rb")
        fd = -1  # ownership transferred to fp; finally will not double-close
        with fp:
            data = fp.read(max_bytes + 1)
        if not data:
            return None, "empty"
        if len(data) > max_bytes:
            return None, "oversize"
        return data, "ok"
    except OSError:
        return None, "os_error"
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def read_file_bounded_nofollow(path: str, *, max_bytes: int = MAX_NATIVE_MEDIA_RAW_BYTES) -> Optional[bytes]:
    """Read a regular local file without following symlinks and without loading oversized files into RAM.

    Returns ``None`` on symlink (``ELOOP``), non-regular file (FIFO/device/dir), empty/oversized file,
    or OS error. Strictly closes ``fd`` on every error path without double-closing after ``os.fdopen`` handoff.
    """
    data, _status = read_file_bounded_nofollow_checked(path, max_bytes=max_bytes)
    return data


def is_valid_pdf_bytes(data: bytes) -> bool:
    """True when *data* begins with a genuine ``%PDF-`` header."""
    return bool(data) and data[:5] == b"%PDF-"


def is_valid_audio_bytes(data: bytes) -> bool:
    """True when *data* looks like a genuine audio container (not HTML/XML/JSON/BOM/image)."""
    if not data or len(data) < 4:
        return False
    # UTF-16LE/BE BOMs (0xFF 0xFE / 0xFE 0xFF) would otherwise trip the 0xFF 0xE0 MP3 sync check.
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return False
    head = data[:64].lstrip().lower()
    if any(head.startswith(prefix) for prefix in _TEXT_SPOOF_PREFIXES):
        return False
    # Reject raw PDF and ISO BMFF still-image brands (AVIF/HEIC) disguised as audio.
    if data[:5] == b"%PDF-":
        return False
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12].lower() in _ISO_BMFF_IMAGE_BRANDS:
        return False
    if len(data) >= 12 and data[:4] == b"FORM" and data[8:12] in (b"AIFF", b"AIFC"):
        return True
    return sniff_container(data[:64]) is not None


def is_valid_video_bytes(data: bytes) -> bool:
    """True when *data* begins with a genuine video container magic signature."""
    if not data or len(data) < 12:
        return False
    if data[:2] in (b"\xff\xfe", b"\xfe\xff") or data[:5] == b"%PDF-":
        return False
    head = data[:64].lstrip().lower()
    if any(head.startswith(prefix) for prefix in _TEXT_SPOOF_PREFIXES):
        return False
    # ISO BMFF (MP4 / MOV / M4V / 3GP) — exclude HEIF/AVIF still image brands.
    if data[4:8] in _ISO_BMFF_VIDEO_BOXES:
        if data[4:8] == b"ftyp" and data[8:12].lower() in _ISO_BMFF_IMAGE_BRANDS:
            return False
        return True
    # WebM / Matroska (EBML), MPEG-PS/ES, FLV, Ogg video
    if data[:4] in (b"\x1a\x45\xdf\xa3", b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3", b"FLV\x01", b"OggS"):
        return True
    # AVI (RIFF)
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return True
    # ASF / WMV
    if len(data) >= 16 and data[:16] == _ASF_MAGIC:
        return True
    # MPEG-TS (188-byte sync packets)
    return len(data) >= 189 and data[0] == 0x47 and data[188] == 0x47
