"""Shared bounded, symlink-safe media file I/O and MIME/magic validation helpers."""
from __future__ import annotations

import os
import re
import stat
import zlib
from typing import Callable, Optional

from speech.audio_container import sniff_container

MAX_NATIVE_MEDIA_RAW_BYTES = 15 * 1024 * 1024  # ~20 MB base64 inline cap
MAX_NATIVE_MEDIA_TURN_RAW_BYTES = 20 * 1024 * 1024  # ~26.7 MB base64 aggregate per-turn cap
_MAX_PDF_SCAN_DECOMPRESS_BYTES = 20 * 1024 * 1024
_MAX_PDF_FILTER_CHAIN_DEPTH = 4
_PDF_ENDSTREAM_RE = re.compile(rb"endstream")
_PDF_STREAM_START_RE = re.compile(rb"(?<![A-Za-z0-9_])stream(?:\r\n|\n|\r)")
_PDF_TJ_SPLIT_RE = re.compile(r"\)\s*(?:-?\d+(?:\.\d+)?\s*)?\(")
_PDF_NAME_TOKEN_RE = re.compile(rb"/[A-Za-z0-9#._-]+")
_PDF_NAME_HEX_RE = re.compile(rb"#([0-9A-Fa-f]{2})")
_PDF_FILTER_ARRAY_RE = re.compile(rb"/Filter\s*\[([^\]]*)\]", re.DOTALL)
_PDF_FILTER_SINGLE_RE = re.compile(rb"/Filter\s*/([A-Za-z0-9._-]+)")
_PDF_PREDICTOR_RE = re.compile(rb"/Predictor\s+(\d+)")
_PDF_INDIRECT_PREDICTOR_RE = re.compile(rb"/(?:Predictor|DecodeParms)\s+\d+\s+\d+\s+R(?![A-Za-z0-9._-])")
_PDF_SUBTYPE_IMAGE_RE = re.compile(rb"/Subtype\s*/Image(?![A-Za-z0-9._-])")
_PDF_HEX_WS_BYTES = frozenset(b"0123456789ABCDEFabcdef \t\n\r\f\v")
_PDF_LIT_ESC_RE = re.compile(rb"\\(\r\n|\r|\n|[0-7]{1,3}|.)", re.DOTALL)
_PDF_LIT_SIMPLE_ESCAPES: dict[bytes, bytes] = {
    b"n": b"\n",
    b"r": b"\r",
    b"t": b"\t",
    b"b": b"\b",
    b"f": b"\f",
}
_PDF_IMAGE_ONLY_FILTERS = frozenset({
    b"DCTDecode", b"DCT", b"JPXDecode", b"JBIG2Decode", b"CCITTFaxDecode", b"CCF",
})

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


def _open_regular_nofollow(path: str, max_file_bytes: int) -> Optional[int]:
    """Open a regular local file without following symlinks or blocking on FIFOs.

    Uses ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_BINARY``. On platforms lacking
    ``O_NOFOLLOW`` (Windows), performs an ``os.lstat`` symlink pre-check and
    verifies inode/device identity after ``os.fstat``.
    """
    if not path or max_file_bytes <= 0:
        return None
    has_nofollow = hasattr(os, "O_NOFOLLOW")
    lst = None
    if not has_nofollow:
        try:
            lst = os.lstat(path)
        except OSError:
            return None
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_file_bytes:
            os.close(fd)
            return None
        if lst is not None:
            same_id = (
                (st.st_ino == lst.st_ino and st.st_dev == lst.st_dev)
                if (lst.st_ino or st.st_ino)
                else (st.st_size == lst.st_size and st.st_mtime_ns == lst.st_mtime_ns)
            )
            if not same_id:
                os.close(fd)
                return None
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None
    return fd


def is_symlink_or_nonregular_nofollow(path: str) -> bool:
    """True when *path* exists on disk as a symlink or non-regular file (FIFO/device/dir)."""
    if not path:
        return False
    try:
        lst = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode)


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


def peek_file_header_nofollow(
    path: str,
    *,
    max_file_bytes: int = MAX_NATIVE_MEDIA_RAW_BYTES,
    header_bytes: int = 64,
) -> Optional[bytes]:
    """Validate a regular local file via ``O_NOFOLLOW`` + ``O_NONBLOCK`` + ``fstat``
    (``0 < size <= max_file_bytes``) and return only its first *header_bytes* without
    allocating the full file in RAM."""
    res = peek_file_header_and_size_nofollow(
        path, max_file_bytes=max_file_bytes, header_bytes=header_bytes,
    )
    return res[0] if res is not None else None


def read_file_bounded_nofollow(path: str, *, max_bytes: int = MAX_NATIVE_MEDIA_RAW_BYTES) -> Optional[bytes]:
    """Read a regular local file without following symlinks and without loading oversized files into RAM.

    Returns ``None`` on symlink (``ELOOP``), non-regular file (FIFO/device/dir), empty/oversized file,
    or OS error. Strictly closes ``fd`` on every error path without double-closing after ``os.fdopen`` handoff.
    """
    fd = _open_regular_nofollow(path, max_bytes)
    if fd is None:
        return None
    try:
        fp = os.fdopen(fd, "rb")
        fd = -1  # ownership transferred to fp; finally will not double-close
        with fp:
            raw = bytearray()
            while len(raw) <= max_bytes:
                chunk = fp.read(min(65536, max_bytes - len(raw) + 1))
                if not chunk:
                    break
                raw.extend(chunk)
        return bytes(raw) if 0 < len(raw) <= max_bytes else None
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def is_valid_pdf_bytes(data: bytes) -> bool:
    """True when *data* begins with a genuine ``%PDF-`` header."""
    return bool(data) and data[:5] == b"%PDF-"


def _decode_pdf_names(buf: bytes) -> bytes:
    """Decode ISO 32000-1 ``#XX`` hex escapes inside PDF ``/Name`` tokens."""
    if b"#" not in buf:
        return buf

    def _unescape_name(match: re.Match[bytes]) -> bytes:
        token = match.group(0)
        if b"#" not in token:
            return token
        return _PDF_NAME_HEX_RE.sub(lambda hm: bytes([int(hm.group(1), 16)]), token)

    return _PDF_NAME_TOKEN_RE.sub(_unescape_name, buf)


def _unescape_pdf_literal(raw: bytes) -> bytes:
    """Unescape a PDF literal string body per ISO 32000-1 §7.3.4.2."""
    if b"\\" not in raw:
        return raw

    def _sub(match: re.Match[bytes]) -> bytes:
        tok = match.group(1)
        if tok in (b"\r\n", b"\r", b"\n"):
            return b""
        if tok[0] in b"01234567":
            return bytes([int(tok, 8) & 0xFF])
        return _PDF_LIT_SIMPLE_ESCAPES.get(tok, tok)

    return _PDF_LIT_ESC_RE.sub(_sub, raw)


def _decode_pdf_string_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="ignore")
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="ignore")
    return raw.decode("latin-1", errors="ignore")


def _decode_pdf_hex_string(hex_bytes: bytes) -> str:
    cleaned = b"".join(hex_bytes.split())
    if not cleaned:
        return ""
    if len(cleaned) % 2:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    return _decode_pdf_string_bytes(raw)


def _scan_pdf_literal_string(buf: bytes, start: int) -> tuple[Optional[str], int, bool]:
    """Scan a PDF literal ``(...)`` string (balanced parens per ISO 32000-1 §7.3.4.2, with
    fallback to first unescaped ``)`` for UTF-16BE strings containing raw ``0x28`` bytes)."""
    n = len(buf)
    i = start + 1
    depth = 1
    first_unescaped_close = -1
    while i < n:
        next_open = buf.find(b"(", i)
        next_close = buf.find(b")", i)
        if next_close == -1:
            break
        if next_open != -1 and next_open < next_close:
            bs = next_open - 1
            while bs >= start + 1 and buf[bs] == 0x5C:
                bs -= 1
            if (next_open - 1 - bs) % 2 == 0:
                depth += 1
            i = next_open + 1
            continue
        bs = next_close - 1
        while bs >= start + 1 and buf[bs] == 0x5C:
            bs -= 1
        if (next_close - 1 - bs) % 2 == 0:
            if first_unescaped_close == -1:
                first_unescaped_close = next_close
            depth -= 1
            if depth == 0:
                text = _decode_pdf_string_bytes(_unescape_pdf_literal(buf[start + 1 : next_close]))
                return (text or None), next_close + 1, False
        i = next_close + 1
    if first_unescaped_close != -1:
        text = _decode_pdf_string_bytes(_unescape_pdf_literal(buf[start + 1 : first_unescaped_close]))
        return (text or None), first_unescaped_close + 1, False
    return None, start + 1, True


def _scan_pdf_hex_string(buf: bytes, start: int) -> tuple[Optional[str], int]:
    """Scan a PDF hex ``<...>`` string starting at *start*; return ``(text, next_pos)``."""
    n = len(buf)
    if start + 1 < n and buf[start + 1] == 0x3C:
        return None, start + 2
    if start > 0 and buf[start - 1] == 0x3C:
        return None, start + 1
    i = start + 1
    while i < n and buf[i] in _PDF_HEX_WS_BYTES:
        i += 1
    if i > start + 1 and i < n and buf[i] == 0x3E:
        if i + 1 < n and buf[i + 1] == 0x3E:
            return None, i + 2
        text = _decode_pdf_hex_string(buf[start + 1 : i])
        return (text or None), i + 1
    return None, max(start + 1, i)


def _extract_pdf_strings(buf: bytes) -> list[str]:
    """Extract decoded literal ``(...)`` and hex ``<...>`` PDF strings in linear O(N) time."""
    out: list[str] = []
    n = len(buf)
    pos = 0
    next_paren = buf.find(b"(", 0)
    next_lt = buf.find(b"<", 0)
    no_more_parens = next_paren == -1
    no_more_lts = next_lt == -1

    while pos < n:
        if not no_more_parens and next_paren < pos:
            next_paren = buf.find(b"(", pos)
            no_more_parens = next_paren == -1
        if not no_more_lts and next_lt < pos:
            next_lt = buf.find(b"<", pos)
            no_more_lts = next_lt == -1
        if no_more_parens and no_more_lts:
            break
        if not no_more_parens and (no_more_lts or next_paren < next_lt):
            text, pos, exhausted = _scan_pdf_literal_string(buf, next_paren)
            if exhausted:
                no_more_parens = True
        else:
            text, pos = _scan_pdf_hex_string(buf, next_lt)
        if text:
            out.append(text)
    return out


def _text_triggers_redaction(text: str, redactor: Callable[[str], str]) -> bool:
    if not text:
        return False
    if redactor(text) != text:
        return True
    if ")" in text:
        joined = _PDF_TJ_SPLIT_RE.sub("", text)
        if joined != text and redactor(joined) != joined:
            return True
    return False


def _scan_pdf_buffer(buf: bytes, redactor: Callable[[str], str]) -> bool:
    """Scan raw PDF bytes or an inflated stream buffer for redactable secrets."""
    if not buf:
        return False
    if _text_triggers_redaction(buf.decode("latin-1", errors="ignore"), redactor):
        return True
    strings = _extract_pdf_strings(buf)
    if not strings:
        return False
    separated = "\n".join(strings)
    if redactor(separated) != separated:
        return True
    if len(strings) > 1:
        joined = "".join(strings)
        if redactor(joined) != joined:
            return True
    return False


def _strip_pdf_comments_and_strings(chunk: bytes) -> bytes:
    """Mask PDF ``%...`` comments and ``(...)`` literal string bodies so spoofed delimiters cannot fool dict parsing."""
    out = bytearray()
    i, n = 0, len(chunk)
    while i < n:
        ch = chunk[i]
        if ch == 0x25:  # '%' comment to EOL
            while i < n and chunk[i] not in (0x0A, 0x0D):
                i += 1
            out.append(0x20)
        elif ch == 0x28:  # '(' literal string
            depth = 1
            i += 1
            while i < n and depth > 0:
                c = chunk[i]
                if c == 0x5C:
                    i += 2
                    continue
                if c == 0x28:
                    depth += 1
                elif c == 0x29:
                    depth -= 1
                i += 1
            out.extend(b"()")
        else:
            out.append(ch)
            i += 1
    return bytes(out)


def _extract_stream_dict(window: bytes, stream_pos: int) -> Optional[bytes]:
    """Return the innermost balanced ``<< ... >>`` dictionary preceding ``stream``, or ``None`` if truncated/ambiguous."""
    raw_start = max(0, stream_pos - 4096)
    prefix = _strip_pdf_comments_and_strings(window[raw_start:stream_pos]).rstrip()
    if not prefix.endswith(b">>"):
        return b""
    depth = 0
    idx = len(prefix) - 2
    while idx >= 0:
        pair = prefix[idx : idx + 2]
        if pair == b">>":
            depth += 1
            idx -= 2
        elif pair == b"<<":
            depth -= 1
            if depth == 0:
                return _decode_pdf_names(prefix[idx:])
            idx -= 2
        else:
            idx -= 1
    return None  # truncated dict (>4096 bytes) or unbalanced << >>: caller must fail closed


def _strip_nested_pdf_dicts(stream_dict: bytes) -> bytes:
    """Keep only top-level tokens of an outer ``<< ... >>`` dictionary, masking nested sub-dicts."""
    if not stream_dict.startswith(b"<<"):
        return stream_dict
    out = bytearray()
    depth = 0
    i, n = 0, len(stream_dict)
    while i < n:
        pair = stream_dict[i : i + 2]
        if pair == b"<<":
            depth += 1
            if depth == 1:
                out.extend(pair)
            elif depth == 2:
                out.append(0x20)
            i += 2
        elif pair == b">>":
            if depth == 1:
                out.extend(pair)
            depth = max(0, depth - 1)
            i += 2
        else:
            if depth <= 1:
                out.append(stream_dict[i])
            i += 1
    return bytes(out)


_PDF_FILTER_KEY_RE = re.compile(rb"/Filter(?![A-Za-z0-9._-])")


def _extract_stream_filters(stream_dict: bytes) -> Optional[list[bytes]]:
    """Return declared filter names, ``[]`` when no ``/Filter`` key exists, or ``None`` for unparsed/indirect/duplicate filters."""
    if not stream_dict:
        return []
    top = _strip_nested_pdf_dicts(stream_dict)
    if b"/Filter" not in top:
        return []
    if len(_PDF_FILTER_KEY_RE.findall(top)) > 1:
        return None  # duplicate /Filter keys -> ambiguous, fail closed
    arr = _PDF_FILTER_ARRAY_RE.search(top)
    if arr is not None:
        inner = arr.group(1).strip()
        if not inner:
            return None  # empty /Filter [] is ambiguous -> fail closed
        if re.search(rb"\d+\s+\d+\s+R(?![A-Za-z0-9._-])", inner):
            return None
        names = re.findall(rb"/([A-Za-z0-9._-]+)", inner)
        return names if names else None
    single = _PDF_FILTER_SINGLE_RE.search(top)
    if single is not None:
        return [single.group(1)]
    return None  # indirect /Filter N 0 R or malformed filter -> fail closed


def _inflate_flate(body: bytes, max_out: int, *, allow_raw_deflate: bool) -> Optional[bytes]:
    """Bounded FlateDecode inflation. Returns ``None`` when oversized or undecodable."""
    wbits_list = (zlib.MAX_WBITS, -zlib.MAX_WBITS) if allow_raw_deflate else (zlib.MAX_WBITS,)
    for wbits in wbits_list:
        try:
            decomp = zlib.decompressobj(wbits)
            inflated = decomp.decompress(body, max_out + 1)
            if len(inflated) <= max_out and not decomp.unconsumed_tail:
                inflated += decomp.flush(max_out - len(inflated) + 1)
        except zlib.error:
            continue
        if len(inflated) > max_out or decomp.unconsumed_tail:
            return None
        return inflated
    return None


def _decode_runlength(body: bytes, max_out: int) -> Optional[bytes]:
    """Bounded PDF RunLengthDecode per ISO 32000-1 §7.4.5."""
    out = bytearray()
    i, n = 0, len(body)
    while i < n:
        length = body[i]
        i += 1
        if length == 128:
            break
        if length < 128:
            count = length + 1
            if i + count > n or len(out) + count > max_out:
                return None
            out.extend(body[i : i + count])
            i += count
        else:
            count = 257 - length
            if i >= n or len(out) + count > max_out:
                return None
            out.extend(bytes([body[i]]) * count)
            i += 1
    return bytes(out)


def _decode_ascii85(body: bytes, max_out: int) -> Optional[bytes]:
    """Bounded Adobe ASCII85 decoder that aborts before allocating past *max_out* (blocks 'z' 4x DoS)."""
    if max_out < 0:
        return None
    stripped = body.lstrip()
    if stripped.startswith(b"<~"):
        stripped = stripped[2:]
    eod = stripped.find(b"~>")
    payload = stripped[:eod] if eod >= 0 else stripped
    out = bytearray()
    group = bytearray()
    for ch in payload:
        if ch in (0x20, 0x09, 0x0A, 0x0D, 0x0C, 0x0B):
            continue
        if ch == 0x7A:  # 'z' -> four zero bytes (only valid at group boundary)
            if group or len(out) + 4 > max_out:
                return None
            out.extend(b"\x00\x00\x00\x00")
            continue
        if ch < 33 or ch > 117:
            return None
        group.append(ch)
        if len(group) == 5:
            if len(out) + 4 > max_out:
                return None
            val = 0
            for b in group:
                val = val * 85 + (b - 33)
            if val > 0xFFFFFFFF:
                return None
            out.extend(val.to_bytes(4, "big"))
            group.clear()
    if group:
        if len(group) == 1:
            return None
        n_emit = len(group) - 1
        if len(out) + n_emit > max_out:
            return None
        val = 0
        for b in group:
            val = val * 85 + (b - 33)
        for _ in range(5 - len(group)):
            val = val * 85 + 84
        if val > 0xFFFFFFFF:
            return None
        out.extend(val.to_bytes(4, "big")[:n_emit])
    return bytes(out)


def _decode_asciihex(body: bytes, max_out: int) -> Optional[bytes]:
    eod = body.find(b">")
    payload = body[:eod] if eod >= 0 else body
    cleaned = b"".join(payload.split())
    if len(cleaned) % 2:
        cleaned += b"0"
    if len(cleaned) // 2 > max_out:
        return None
    try:
        return bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return None


def _decode_flate_filter(body: bytes, max_out: int) -> Optional[bytes]:
    return _inflate_flate(body, max_out, allow_raw_deflate=True)


_PDF_FILTER_DECODERS: dict[bytes, Callable[[bytes, int], Optional[bytes]]] = {
    b"FlateDecode": _decode_flate_filter,
    b"Fl": _decode_flate_filter,
    b"ASCII85Decode": _decode_ascii85,
    b"A85": _decode_ascii85,
    b"ASCIIHexDecode": _decode_asciihex,
    b"AHx": _decode_asciihex,
    b"RunLengthDecode": _decode_runlength,
    b"RL": _decode_runlength,
}


def _decode_pdf_filter_chain(body: bytes, filters: list[bytes], remaining: int) -> tuple[Optional[bytes], int]:
    """Apply a declared PDF filter chain with strict byte bounds.

    Returns ``(decoded_bytes, new_remaining)`` on success, or ``(None, remaining)`` to fail closed.
    """
    if len(filters) > _MAX_PDF_FILTER_CHAIN_DEPTH:
        return None, remaining
    cur = body
    for flt in filters:
        decoder = _PDF_FILTER_DECODERS.get(flt)
        if decoder is None:
            return None, remaining  # unsupported filter (e.g. LZWDecode, Crypt): fail closed
        decoded = decoder(cur, remaining)
        if decoded is None:
            return None, remaining
        remaining -= len(decoded)
        cur = decoded
    return cur, remaining


def _scan_pdf_stream(
    window: bytes, stream_pos: int, body: bytes, remaining: int, redactor: Callable[[str], str],
    *, stream_dict: Optional[bytes] = None, dict_extracted: bool = False,
) -> tuple[bool, int]:
    """Scan one PDF stream; return ``(redacted_or_fail_closed, new_remaining)``."""
    if not dict_extracted:
        stream_dict = _extract_stream_dict(window, stream_pos)
    if stream_dict is None:
        return True, remaining  # truncated or ambiguous stream dictionary -> fail closed
    top_dict = _strip_nested_pdf_dicts(stream_dict)
    filters = _extract_stream_filters(top_dict)
    if filters is None:
        return True, remaining  # indirect/malformed/duplicate /Filter -> fail closed
    if filters:
        if _PDF_INDIRECT_PREDICTOR_RE.search(stream_dict):
            return True, remaining
        if _PDF_SUBTYPE_IMAGE_RE.search(top_dict) and all(f in _PDF_IMAGE_ONLY_FILTERS for f in filters):
            return False, remaining
        pred_match = _PDF_PREDICTOR_RE.search(stream_dict)
        if pred_match is not None and int(pred_match.group(1)) > 1:
            return True, remaining
        decoded, remaining = _decode_pdf_filter_chain(body, filters, remaining)
        if decoded is None:
            return True, remaining
        return _scan_pdf_buffer(decoded, redactor), remaining
    # Undeclared filter (e.g. minimal synthetic PDF or uncompressed stream): try strict zlib.
    try:
        decomp = zlib.decompressobj()
        inflated = decomp.decompress(body, remaining + 1)
        if len(inflated) <= remaining and not decomp.unconsumed_tail:
            inflated += decomp.flush(remaining - len(inflated) + 1)
    except zlib.error:
        return False, remaining
    if len(inflated) > remaining or decomp.unconsumed_tail:
        return True, remaining
    remaining -= len(inflated)
    return _scan_pdf_buffer(inflated, redactor), remaining


def _scan_pdf_window(
    window: bytes, remaining: int, redactor: Callable[[str], str],
) -> tuple[bool, int]:
    """Scan ``stream`` candidate(s) inside *window*, preferring dict-preceded streams so an inner
    ``stream\\n`` inside compressed/trailing bytes cannot mask the real dictionary or fail open."""
    candidates = list(_PDF_STREAM_START_RE.finditer(window))
    if not candidates:
        return False, remaining
    annotated = [(m, _extract_stream_dict(window, m.start())) for m in candidates]
    dict_backed = [(m, sd) for m, sd in annotated if sd is None or sd]
    selected = dict_backed if dict_backed else [annotated[-1]]
    for stream_match, sdict in selected:
        body = window[stream_match.end() :].removesuffix(b"\r\n").removesuffix(b"\n").removesuffix(b"\r")
        if not body:
            continue
        hit, remaining = _scan_pdf_stream(
            window, stream_match.start(), body, remaining, redactor,
            stream_dict=sdict, dict_extracted=True,
        )
        if hit:
            return True, remaining
    return False, remaining


def pdf_has_redacted_text(data: bytes, redactor: Callable[[str], str]) -> bool:
    """Return True if raw PDF bytes or bounded decoded streams contain redactable secrets.

    Fails closed (returns True) on encrypted PDFs (including ``#XX`` name-escaped ``/Encrypt``),
    predictor-encoded streams, unsupported/malformed/duplicate declared filters, unclosed trailing
    streams, or oversized/bomb streams so raw bytes are never attached natively when secret scanning
    cannot complete safely.
    """
    if not data:
        return False
    if b"/Encrypt" in data or b"/Encrypt" in _decode_pdf_names(data):
        return True
    if _scan_pdf_buffer(data, redactor):
        return True
    remaining = _MAX_PDF_SCAN_DECOMPRESS_BYTES
    prev_end = 0
    for end_match in _PDF_ENDSTREAM_RE.finditer(data):
        window = data[prev_end : end_match.start()]
        prev_end = end_match.end()
        hit, remaining = _scan_pdf_window(window, remaining, redactor)
        if hit:
            return True
    if prev_end < len(data):
        tail = data[prev_end:]
        hit, remaining = _scan_pdf_window(tail, remaining, redactor)
        if hit:
            return True
    return False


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
        if data[4:8] == b"ftyp" and data[8:12] in _ISO_BMFF_IMAGE_BRANDS:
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
