"""Two-layer defense-in-depth PDF secret-redaction scanner.

Layer A runs xref-aware text extraction via optional ``anydoc`` (handling ``/ToUnicode``,
``/Differences``, ``/ObjStm``, and incremental updates) and immediately fails closed on
encrypted PDFs. Layer B runs a single-pass structural partition that never text-scans
binary stream bodies, validates ISO 32000-1 stream boundaries and image magics, and
decodes declared filter chains within strict byte bounds.
"""
from __future__ import annotations

import base64
import logging
import re
import sys
import zlib
from bisect import bisect_right
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_MAX_PDF_SCAN_DECOMPRESS_BYTES = 20 * 1024 * 1024
_MAX_PDF_PREDICTOR_UNFILTER_BYTES = 2 * 1024 * 1024
_MAX_PDF_FILTER_CHAIN_DEPTH = 4
_MAX_PDF_STRING_FORWARD_SCAN_BYTES = 65536
_PDF_WS = b"\x00\t\n\f\r "
_PDF_ENDSTREAM_RE = re.compile(rb"endstream")
_PDF_ENDSTREAM_AFTER_LEN_RE = re.compile(rb"^[ \t\x00\r\n]*endstream(?![A-Za-z0-9_])")
_PDF_STREAM_START_RE = re.compile(rb"(?<![A-Za-z0-9_])stream[ \t\x00]*(?:\r\n|\n|\r)")
_PDF_OBJ_HEADER_RE = re.compile(rb"(?:^|[\x00\t\n\f\r ])\d+[ \t\x00]+\d+[ \t\x00]+obj(?![A-Za-z0-9_])")
_PDF_TJ_SPLIT_RE = re.compile(r"\)\s*(?:-?\d+(?:\.\d+)?\s*)?\(")
_PDF_NAME_TOKEN_RE = re.compile(rb"/[A-Za-z0-9#._-]+")
_PDF_NAME_HEX_RE = re.compile(rb"#([0-9A-Fa-f]{2})")
_PDF_FILTER_KEY_RE = re.compile(rb"/Filter(?![A-Za-z0-9._-])")
_PDF_FILTER_ARRAY_RE = re.compile(rb"/Filter\s*\[([^\]]*)\]", re.DOTALL)
_PDF_FILTER_SINGLE_RE = re.compile(rb"/Filter\s*/([A-Za-z0-9._-]+)")
_PDF_LENGTH_INT_RE = re.compile(rb"/Length\s*\+?(\d+)(?!\s+\d+\s+R(?![A-Za-z0-9._-]))")
_PDF_LENGTH_KEY_RE = re.compile(rb"/Length(?![A-Za-z0-9._-])")
_PDF_PREDICTOR_RE = re.compile(rb"/Predictor\s*\+?(\d+)(?!\s+\d+\s+R(?![A-Za-z0-9._-]))")
_PDF_INDIRECT_PREDICTOR_RE = re.compile(
    rb"/(?:Predictor|DecodeParms|Columns|Colors|BitsPerComponent)\s+\d+\s+\d+\s+R(?![A-Za-z0-9._-])"
)
_PDF_CUSTOM_FONT_MAP_RE = re.compile(rb"/(?:ToUnicode|Differences|Identity-H|Identity-V)(?![A-Za-z0-9._-])")
_PDF_SUBTYPE_IMAGE_RE = re.compile(rb"/Subtype\s*/Image(?![A-Za-z0-9._-])")
_PDF_PAREN_OR_BS_RE = re.compile(rb"\\+|[()]")
_PDF_HEX_WS_BYTES = frozenset(b"0123456789ABCDEFabcdef\x00\t\n\f\r ")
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
    cleaned = hex_bytes.translate(None, _PDF_WS)
    if not cleaned:
        return ""
    if len(cleaned) % 2:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    return _decode_pdf_string_bytes(raw)


_PdfParenIndex = tuple[list[int], list[int], dict[int, list[int]], list[int]]


def _build_pdf_paren_index(buf: bytes) -> _PdfParenIndex:
    """Build a single-pass O(N) balanced-paren index over unescaped ``(`` and ``)`` in *buf*."""
    token_pos: list[int] = []
    token_bal: list[int] = []
    level_closes: dict[int, list[int]] = {}
    all_closes: list[int] = []
    bal = 0
    prev_odd_bs_end = -1
    for match in _PDF_PAREN_OR_BS_RE.finditer(buf):
        pos = match.start()
        ch = buf[pos]
        if ch == 0x5C:
            if (match.end() - pos) & 1:
                prev_odd_bs_end = match.end()
            continue
        if pos == prev_odd_bs_end:
            continue
        if ch == 0x28:
            bal += 1
        else:
            bal -= 1
            all_closes.append(pos)
            level_closes.setdefault(bal, []).append(pos)
        token_pos.append(pos)
        token_bal.append(bal)
    return token_pos, token_bal, level_closes, all_closes


def _scan_pdf_literal_indexed(buf: bytes, start: int, index: _PdfParenIndex) -> tuple[Optional[str], int, bool]:
    """O(log N) lookup of balanced closing ``)`` (or first unescaped ``)`` fallback) using *index*."""
    token_pos, token_bal, level_closes, all_closes = index
    b_idx = bisect_right(token_pos, start) - 1
    target = (token_bal[b_idx] if b_idx >= 0 else 0) - 1
    closes_at_level = level_closes.get(target)
    close_pos = -1
    if closes_at_level:
        c_idx = bisect_right(closes_at_level, start)
        if c_idx < len(closes_at_level):
            close_pos = closes_at_level[c_idx]
    if close_pos == -1:
        f_idx = bisect_right(all_closes, start)
        if f_idx >= len(all_closes):
            return None, start + 1, True
        close_pos = all_closes[f_idx]
    text = _decode_pdf_string_bytes(_unescape_pdf_literal(buf[start + 1 : close_pos]))
    return (text or None), close_pos + 1, False


def _scan_pdf_literal_string(
    buf: bytes, start: int, *, max_steps: int = 256,
) -> tuple[Optional[str], int, bool, bool]:
    """Scan a PDF literal ``(...)`` string (balanced parens per ISO 32000-1 §7.3.4.2, with
    fallback to first unescaped ``)`` for UTF-16BE strings containing raw ``0x28`` bytes).

    Returns ``(text, next_pos, exhausted, needs_index)``. When *needs_index* is True, the caller
    should build :func:`_build_pdf_paren_index` once and re-scan via :func:`_scan_pdf_literal_indexed`
    so adversarial unbalanced inputs like ``b'((a)' * 10_000`` stay strictly O(N log N).
    """
    n = len(buf)
    i = start + 1
    depth = 1
    first_unescaped_close = -1
    steps = 0
    while i < n:
        next_open = buf.find(b"(", i)
        next_close = buf.find(b")", i)
        if next_close == -1:
            break
        steps += 1
        if steps > max_steps:
            return None, start, False, True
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
                return (text or None), next_close + 1, False, False
        i = next_close + 1
    if first_unescaped_close != -1:
        return None, start, False, True
    return None, start + 1, True, False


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
    """Extract decoded literal ``(...)`` and hex ``<...>`` PDF strings in bounded O(N log N) worst-case time."""
    out: list[str] = []
    n = len(buf)
    pos = 0
    next_paren = buf.find(b"(", 0)
    next_lt = buf.find(b"<", 0)
    no_more_parens = next_paren == -1
    no_more_lts = next_lt == -1
    paren_index: Optional[_PdfParenIndex] = None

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
            if paren_index is None:
                text, pos, exhausted, needs_index = _scan_pdf_literal_string(buf, next_paren)
                if needs_index:
                    paren_index = _build_pdf_paren_index(buf)
                    text, pos, exhausted = _scan_pdf_literal_indexed(buf, next_paren, paren_index)
            else:
                text, pos, exhausted = _scan_pdf_literal_indexed(buf, next_paren, paren_index)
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


def _strip_pdf_comments_and_strings(chunk: bytes) -> tuple[bytes, int]:
    """Mask PDF ``%...`` comments and ``(...)`` literal string bodies so spoofed delimiters cannot fool dict parsing.

    Returns ``(masked_bytes, unclosed_depth)`` where ``unclosed_depth > 0`` indicates the slice
    ended inside an unclosed literal string at that nesting depth.
    """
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
            if depth > 0:
                return bytes(out), depth
            out.extend(b"()")
        else:
            out.append(ch)
            i += 1
    return bytes(out), 0


def _is_inside_pdf_comment_line(data: bytes, pos: int) -> bool:
    """True when *pos* lies after an unquoted ``%`` comment introducer on the same line."""
    line_start = max(data.rfind(b"\n", 0, pos), data.rfind(b"\r", 0, pos)) + 1
    if b"%" not in data[line_start:pos]:
        return False
    depth = 0
    i = line_start
    while i < pos:
        ch = data[i]
        if depth == 0 and ch == 0x25:
            return True
        if ch == 0x5C and depth > 0:
            i += 2
            continue
        if ch == 0x28:
            depth += 1
        elif ch == 0x29 and depth > 0:
            depth -= 1
        i += 1
    return False


def _has_closing_paren_before_marker(data: bytes, start: int, initial_depth: int) -> bool:
    """Scan forward up to 64 KiB from *start* for balanced closing ``)`` before ``endstream``/``endobj``."""
    limit = min(len(data), start + _MAX_PDF_STRING_FORWARD_SCAN_BYTES)
    e_stream = data.find(b"endstream", start, limit)
    e_obj = data.find(b"endobj", start, limit)
    if e_stream >= 0 and e_obj >= 0:
        stop = min(e_stream, e_obj)
    elif e_stream >= 0:
        stop = e_stream
    elif e_obj >= 0:
        stop = e_obj
    else:
        stop = limit
    depth = initial_depth
    i = start
    while i < stop:
        ch = data[i]
        if ch == 0x5C:
            i += 2
            continue
        if ch == 0x28:
            depth += 1
        elif ch == 0x29:
            depth -= 1
            if depth == 0:
                return True
        i += 1
    return False


def _extract_stream_dict(window: bytes, stream_pos: int, *, min_pos: int = 0) -> tuple[str, bytes]:
    """Return ``(status, dict_bytes)`` for the ``<< ... >>`` dictionary preceding ``stream``.

    ``status`` is ``"dict"`` (genuine stream dictionary), ``"skip"`` (comment line, PDF Name like
    ``/Tag /stream``, or genuinely closed literal string like ``(Live stream\\nschedule)``), or
    ``"fail_closed"`` (truncated, unbalanced, missing dict, or ambiguous).
    """
    if _is_inside_pdf_comment_line(window, stream_pos):
        return "skip", b""
    raw_start = max(min_pos, stream_pos - 4096)
    hit_line_boundary = raw_start == min_pos or window[raw_start - 1] in (0x0A, 0x0D)
    if not hit_line_boundary:
        floor = max(min_pos, raw_start - 4096)
        nl = max(window.rfind(b"\n", floor, raw_start), window.rfind(b"\r", floor, raw_start))
        if nl >= floor:
            raw_start = nl + 1
            hit_line_boundary = True
    stripped, unclosed_depth = _strip_pdf_comments_and_strings(window[raw_start:stream_pos])
    if unclosed_depth > 0:
        if hit_line_boundary and _has_closing_paren_before_marker(window, stream_pos, unclosed_depth):
            return "skip", b""
        return "fail_closed", b""
    prefix = stripped.rstrip(_PDF_WS)
    if prefix.endswith(b"/"):
        return "skip", b""
    if not prefix.endswith(b">>"):
        return "fail_closed", b""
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
                return "dict", _decode_pdf_names(prefix[idx:])
            idx -= 2
        else:
            idx -= 1
    return "fail_closed", b""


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
        inner = arr.group(1).strip(_PDF_WS)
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


def _decode_flate_filter(body: bytes, max_out: int) -> Optional[bytes]:
    """Bounded FlateDecode inflation (zlib wrapper with raw-deflate fallback). Returns ``None`` to fail closed."""
    for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
        try:
            decomp = zlib.decompressobj(wbits)
            inflated = decomp.decompress(body, max_out + 1)
            if len(inflated) <= max_out and not decomp.unconsumed_tail:
                inflated += decomp.flush(max_out - len(inflated) + 1)
        except zlib.error:
            continue
        if len(inflated) > max_out or decomp.unconsumed_tail:
            return None
        if not decomp.eof:
            continue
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
    """Bounded C-speed Adobe ASCII85 decoder that checks exact output size before allocating."""
    if max_out < 0:
        return None
    stripped = body.lstrip(_PDF_WS)
    if stripped.startswith(b"<~"):
        stripped = stripped[2:]
    eod = stripped.find(b"~>")
    if eod < 0:
        return None
    cleaned = stripped[:eod].translate(None, _PDF_WS)
    if b"z" not in cleaned:
        full, rem = divmod(len(cleaned), 5)
        if rem == 1 or full * 4 + (rem - 1 if rem else 0) > max_out:
            return None
    else:
        pos = 0
        z_count = 0
        group_chars = 0
        while True:
            z_pos = cleaned.find(b"z", pos)
            if z_pos < 0:
                group_chars += len(cleaned) - pos
                break
            span = z_pos - pos
            if (group_chars + span) % 5 != 0:
                return None
            group_chars += span
            z_count += 1
            if (z_count + group_chars // 5) * 4 > max_out:
                return None
            pos = z_pos + 1
        full, rem = divmod(group_chars, 5)
        if rem == 1 or (z_count + full) * 4 + (rem - 1 if rem else 0) > max_out:
            return None
    try:
        decoded = base64.a85decode(cleaned, adobe=False, ignorechars=b"")
    except ValueError:
        return None
    return decoded if len(decoded) <= max_out else None


def _decode_asciihex(body: bytes, max_out: int) -> Optional[bytes]:
    eod = body.find(b">")
    payload = body[:eod] if eod >= 0 else body
    cleaned = payload.translate(None, _PDF_WS)
    if len(cleaned) % 2:
        cleaned += b"0"
    if len(cleaned) // 2 > max_out:
        return None
    try:
        return bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return None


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


def _extract_balanced_pdf_group(buf: bytes, start: int, open_tok: bytes, close_tok: bytes) -> tuple[Optional[bytes], int]:
    """Extract balanced ``<<...>>`` or ``[...]`` starting at *start*, returning ``(slice, end_pos)``."""
    step_open = len(open_tok)
    step_close = len(close_tok)
    if not buf.startswith(open_tok, start):
        return None, start
    depth = 0
    i, n = start, len(buf)
    while i < n:
        if buf.startswith(open_tok, i):
            depth += 1
            i += step_open
        elif buf.startswith(close_tok, i):
            depth -= 1
            i += step_close
            if depth == 0:
                return buf[start:i], i
        else:
            i += 1
    return None, start


def _find_top_level_dict_key(stream_dict: bytes, key: bytes) -> list[int]:
    """Return end positions of *key* appearing at depth 1 of an outer ``<<...>>`` dictionary."""
    if not stream_dict.startswith(b"<<"):
        return []
    hits: list[int] = []
    depth = 0
    i, n = 0, len(stream_dict)
    klen = len(key)
    name_chars = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
    while i < n:
        pair = stream_dict[i : i + 2]
        if pair == b"<<":
            depth += 1
            i += 2
        elif pair == b">>":
            depth = max(0, depth - 1)
            i += 2
        elif depth == 1 and stream_dict.startswith(key, i):
            after = i + klen
            if after >= n or stream_dict[after] not in name_chars:
                hits.append(after)
                i = after
                continue
            i += 1
        else:
            i += 1
    return hits


def _parse_decode_parms_array(arr: bytes) -> Optional[list[Optional[bytes]]]:
    """Parse top-level entries inside ``/DecodeParms [ ... ]``; fail closed on indirect refs or unknown tokens."""
    inner = arr[1:-1]
    items: list[Optional[bytes]] = []
    i, n = 0, len(inner)
    while i < n:
        while i < n and inner[i] in _PDF_WS:
            i += 1
        if i >= n:
            break
        if inner.startswith(b"<<", i):
            sub, end_i = _extract_balanced_pdf_group(inner, i, b"<<", b">>")
            if sub is None:
                return None
            items.append(sub)
            i = end_i
        elif inner.startswith(b"null", i) and (i + 4 >= n or inner[i + 4] in _PDF_WS or inner[i + 4] in b"<[/"):
            items.append(None)
            i += 4
        else:
            return None  # indirect reference (e.g. 5 0 R) or unrecognized entry -> fail closed
    return items


def _extract_decode_parms(stream_dict: bytes, num_filters: int) -> Optional[list[Optional[bytes]]]:
    """Extract per-filter ``/DecodeParms`` dicts matching *num_filters*, or ``None`` to fail closed."""
    if b"/DecodeParms" not in stream_dict and b"/Predictor" not in stream_dict:
        return [None] * num_filters
    if _PDF_INDIRECT_PREDICTOR_RE.search(stream_dict):
        return None
    dp_hits = _find_top_level_dict_key(stream_dict, b"/DecodeParms")
    if len(dp_hits) > 1:
        return None
    if not dp_hits:
        has_pred = any(int(m.group(1)) > 1 for m in _PDF_PREDICTOR_RE.finditer(stream_dict))
        return None if has_pred else [None] * num_filters
    pos = dp_hits[0]
    n = len(stream_dict)
    while pos < n and stream_dict[pos] in _PDF_WS:
        pos += 1
    if stream_dict.startswith(b"null", pos):
        return [None] * num_filters
    if stream_dict.startswith(b"<<", pos):
        sub, _ = _extract_balanced_pdf_group(stream_dict, pos, b"<<", b">>")
        if sub is None:
            return None
        if num_filters == 1:
            return [sub]
        has_pred = any(int(m.group(1)) > 1 for m in _PDF_PREDICTOR_RE.finditer(sub))
        return None if has_pred else [None] * num_filters
    if stream_dict.startswith(b"[", pos):
        arr, _ = _extract_balanced_pdf_group(stream_dict, pos, b"[", b"]")
        if arr is None:
            return None
        items = _parse_decode_parms_array(arr)
        if items is None or len(items) != num_filters:
            return None
        return items
    return None  # indirect /DecodeParms N 0 R or malformed value -> fail closed


def _parse_int_dict_parm(parm_dict: bytes, key: bytes, default: int, lo: int, hi: int) -> Optional[int]:
    """Read an optional positive integer parameter from *parm_dict*, failing closed on ambiguity or indirect refs."""
    key_pat = re.compile(re.escape(key) + rb"(?![A-Za-z0-9._-])")
    hits = list(key_pat.finditer(parm_dict))
    if not hits:
        return default
    if len(hits) > 1:
        return None
    val_pat = re.compile(re.escape(key) + rb"\s*\+?(\d+)(?!\s+\d+\s+R(?![A-Za-z0-9._-]))")
    match = val_pat.search(parm_dict)
    if match is None:
        return None
    val = int(match.group(1))
    return val if lo <= val <= hi else None


def _unfilter_png_row(ftype: int, raw_row: bytes, prev: bytes, bpp: int) -> Optional[bytes]:
    """Reverse one PNG scanline filter (ISO 32000-1 §7.4.4.4 / RFC 2083)."""
    if ftype == 0:
        return raw_row
    row_len = len(raw_row)
    cur = bytearray(row_len)
    if ftype == 1:
        for i in range(row_len):
            left = cur[i - bpp] if i >= bpp else 0
            cur[i] = (raw_row[i] + left) & 0xFF
        return bytes(cur)
    if ftype == 2:
        for i in range(row_len):
            cur[i] = (raw_row[i] + prev[i]) & 0xFF
        return bytes(cur)
    if ftype == 3:
        for i in range(row_len):
            left = cur[i - bpp] if i >= bpp else 0
            cur[i] = (raw_row[i] + ((left + prev[i]) >> 1)) & 0xFF
        return bytes(cur)
    if ftype == 4:
        for i in range(row_len):
            left = cur[i - bpp] if i >= bpp else 0
            up = prev[i]
            up_left = prev[i - bpp] if i >= bpp else 0
            p = left + up - up_left
            pa = abs(p - left)
            pb = abs(p - up)
            pc = abs(p - up_left)
            if pa <= pb and pa <= pc:
                pred = left
            elif pb <= pc:
                pred = up
            else:
                pred = up_left
            cur[i] = (raw_row[i] + pred) & 0xFF
        return bytes(cur)
    return None


def _unfilter_png_predictor(
    data: bytes, *, columns: int, colors: int, bpc: int, max_out: int,
) -> Optional[bytes]:
    """Bounded O(N) PNG predictor un-filtering (predictors 10-15). Returns ``None`` to fail closed."""
    bpp = max(1, (colors * bpc + 7) // 8)
    row_bytes = (columns * colors * bpc + 7) // 8
    stride = row_bytes + 1
    if row_bytes <= 0 or stride <= 1:
        return None
    if not data:
        return b""
    if len(data) % stride != 0:
        return None
    num_rows = len(data) // stride
    out_size = num_rows * row_bytes
    if out_size > max_out:
        return None
    out = bytearray(out_size)
    prev = bytes(row_bytes)
    for row_idx in range(num_rows):
        src_off = row_idx * stride
        dst_off = row_idx * row_bytes
        unfiltered = _unfilter_png_row(data[src_off], data[src_off + 1 : src_off + stride], prev, bpp)
        if unfiltered is None:
            return None
        out[dst_off : dst_off + row_bytes] = unfiltered
        prev = unfiltered
    return bytes(out)


def _apply_pdf_predictor(data: bytes, flt: bytes, parm_dict: Optional[bytes], max_out: int) -> Optional[bytes]:
    """Apply per-filter ``/DecodeParms`` predictor (supports PNG 10-15; fails closed on TIFF/unknown)."""
    if not parm_dict:
        return data
    if _PDF_INDIRECT_PREDICTOR_RE.search(parm_dict):
        return None
    preds = list(_PDF_PREDICTOR_RE.finditer(parm_dict))
    if not preds:
        return data
    if len(preds) > 1:
        return None
    predictor = int(preds[0].group(1))
    if predictor == 1:
        return data
    if not (10 <= predictor <= 15) or flt not in (b"FlateDecode", b"Fl"):
        return None
    columns = _parse_int_dict_parm(parm_dict, b"/Columns", 1, 1, 1_000_000)
    colors = _parse_int_dict_parm(parm_dict, b"/Colors", 1, 1, 16)
    bpc = _parse_int_dict_parm(parm_dict, b"/BitsPerComponent", 8, 1, 16)
    if columns is None or colors is None or bpc not in (1, 2, 4, 8, 16):
        return None
    return _unfilter_png_predictor(
        data,
        columns=columns,
        colors=colors,
        bpc=bpc,
        max_out=min(max_out, _MAX_PDF_PREDICTOR_UNFILTER_BYTES),
    )


def _decode_pdf_filter_chain(
    body: bytes,
    filters: list[bytes],
    decode_parms: list[Optional[bytes]],
    remaining: int,
) -> tuple[Optional[bytes], int]:
    """Apply a declared PDF filter chain with strict byte bounds and per-filter predictor handling.

    Returns ``(decoded_bytes, new_remaining)`` on success, or ``(None, remaining)`` to fail closed.
    """
    if len(filters) > _MAX_PDF_FILTER_CHAIN_DEPTH or len(decode_parms) != len(filters):
        return None, remaining
    cur = body
    for flt, parm_dict in zip(filters, decode_parms):
        decoder = _PDF_FILTER_DECODERS.get(flt)
        if decoder is None:
            return None, remaining  # unsupported filter (e.g. LZWDecode, Crypt): fail closed
        decoded = decoder(cur, remaining)
        if decoded is None:
            return None, remaining
        remaining -= len(decoded)
        unfiltered = _apply_pdf_predictor(decoded, flt, parm_dict, remaining + len(decoded))
        if unfiltered is None:
            return None, remaining
        cur = unfiltered
    return cur, remaining


def _extract_inline_stream_length(top_dict: bytes) -> Optional[int]:
    """Return inline integer ``/Length`` when declared unambiguously once in *top_dict*, else ``None``."""
    if not top_dict or len(_PDF_LENGTH_KEY_RE.findall(top_dict)) != 1:
        return None
    match = _PDF_LENGTH_INT_RE.search(top_dict)
    if match is None:
        return None
    return int(match.group(1))


def _locate_pdf_stream_body(
    data: bytes, body_start: int, stream_dict: bytes,
) -> tuple[bytes, int, int, bool]:
    """Slice one PDF stream body honoring inline ``/Length`` with a strict 64-byte ``endstream`` check.

    Returns ``(body, next_search_pos, next_min_dict_pos, failed_closed)``.
    """
    top_dict = _strip_nested_pdf_dicts(stream_dict) if stream_dict else b""
    length_val = _extract_inline_stream_length(top_dict)
    if length_val is not None:
        if length_val < 0 or length_val > len(data) - body_start:
            return b"", len(data), len(data), True
        body_end = body_start + length_val
        end_match = _PDF_ENDSTREAM_AFTER_LEN_RE.match(data[body_end : body_end + 64])
        if end_match is None:
            return b"", len(data), len(data), True
        end_pos = body_end + end_match.end()
        return data[body_start:body_end], end_pos, end_pos, False
    end_match = _PDF_ENDSTREAM_RE.search(data, body_start)
    if end_match is not None:
        return data[body_start : end_match.start()], end_match.end(), end_match.end(), False
    return data[body_start:], len(data), len(data), False


def _has_embedded_pdf_object(body: bytes) -> bool:
    """True when *body* contains markers of a smuggled PDF object/stream boundary."""
    return b"endstream" in body or (b"endobj" in body and bool(_PDF_OBJ_HEADER_RE.search(body)))


def _is_only_crlf(body: bytes) -> bool:
    """O(1) fast-path check for whether *body* consists solely of CR/LF bytes."""
    if not body:
        return True
    first = body[0]
    if first != 0x0A and first != 0x0D:
        return False
    return not body.strip(b"\r\n")


def _scan_pdf_stream(
    stream_dict: bytes, body: bytes, remaining: int, redactor: Callable[[str], str],
) -> tuple[bool, bytes, int]:
    """Scan one PDF stream; return ``(redacted_or_fail_closed, decoded_bytes, new_remaining)``."""
    top_dict = _strip_nested_pdf_dicts(stream_dict)
    filters = _extract_stream_filters(top_dict)
    if filters is None:
        return True, b"", remaining  # indirect/malformed/duplicate /Filter -> fail closed
    if filters:
        if _PDF_SUBTYPE_IMAGE_RE.search(top_dict) and all(f in _PDF_IMAGE_ONLY_FILTERS for f in filters):
            if _has_embedded_pdf_object(body):
                return True, b"", remaining
            head = body[:16].lstrip(b"\r\n")
            if any(f in (b"DCTDecode", b"DCT") for f in filters) and not head.startswith(b"\xff\xd8\xff"):
                return True, b"", remaining
            if b"JPXDecode" in filters and not (
                head.startswith(b"\x00\x00\x00\x0cjP  ") or head.startswith(b"\xff\x4f\xff\x51")
            ):
                return True, b"", remaining
            return False, b"", remaining
        decode_parms = _extract_decode_parms(stream_dict, len(filters))
        if decode_parms is None:
            return True, b"", remaining
        decoded, remaining = _decode_pdf_filter_chain(body, filters, decode_parms, remaining)
        if decoded is None:
            return True, b"", remaining
        return _scan_pdf_buffer(decoded, redactor), decoded, remaining
    # Unfiltered stream: reject smuggled object/stream markers, try strict zlib, else scan text.
    if _has_embedded_pdf_object(body):
        return True, b"", remaining
    try:
        decomp = zlib.decompressobj()
        inflated = decomp.decompress(body, remaining + 1)
        if len(inflated) <= remaining and not decomp.unconsumed_tail:
            inflated += decomp.flush(remaining - len(inflated) + 1)
    except zlib.error:
        if _PDF_SUBTYPE_IMAGE_RE.search(top_dict):
            return False, b"", remaining
        return _scan_pdf_buffer(body, redactor), b"", remaining
    if len(inflated) > remaining or decomp.unconsumed_tail or (inflated and not decomp.eof):
        return True, b"", remaining
    remaining -= len(inflated)
    return _scan_pdf_buffer(inflated, redactor), inflated, remaining


def _get_monkeypatched_extractor() -> Optional[Callable[[bytes], Optional[str]]]:
    """Return ``tools.media_io._extract_pdf_text_for_redaction`` if a test monkeypatched it."""
    media_io = sys.modules.get("tools.media_io")
    if media_io is None:
        return None
    hook = getattr(media_io, "_extract_pdf_text_for_redaction", None)
    if hook is not None and hook is not _extract_pdf_text_for_redaction:
        return hook
    return None


def _extract_pdf_text_with_status(data: bytes) -> tuple[str, Optional[str]]:
    """Extract rendered PDF text via ``anydoc`` (or a monkeypatched ``tools.media_io`` hook).

    Returns ``(status, text)`` where ``status`` is ``"ok"``, ``"encrypted"``, ``"needs_ocr"``,
    ``"malformed"``, or ``"unavailable"``.
    """
    patched = _get_monkeypatched_extractor()
    if patched is not None:
        text = patched(data)
        return ("ok", text) if isinstance(text, str) else ("unavailable", None)
    try:
        import anydoc  # health: allow PLC0415 -- optional PDF extractor loaded lazily
    except Exception:  # health: allow BLE001 -- optional dependency may be absent or broken
        logger.debug("anydoc unavailable during PDF redaction scan", exc_info=True)
        return "unavailable", None
    try:
        text = anydoc.to_markdown_bytes(data)
    except anydoc.EncryptedError:
        return "encrypted", None
    except anydoc.NeedsOcrError:
        return "needs_ocr", None
    except (anydoc.MalformedError, anydoc.UnsupportedError):
        return "malformed", None
    except Exception:  # health: allow BLE001 -- fail closed for custom-font PDFs when extraction fails
        logger.debug("PDF text extraction failed during redaction scan", exc_info=True)
        return "unavailable", None
    return ("ok", text) if isinstance(text, str) else ("unavailable", None)


def _extract_pdf_text_for_redaction(data: bytes) -> Optional[str]:
    """Extract rendered PDF text via ``anydoc`` for PDFs using custom ``/ToUnicode`` or ``/Differences`` maps."""
    status, text = _extract_pdf_text_with_status(data)
    return text if status == "ok" else None


def pdf_has_redacted_text(data: bytes, redactor: Callable[[str], str]) -> bool:
    """Return True if rendered PDF text, non-stream metadata, or decoded streams contain redactable secrets.

    Fails closed (returns True) on encrypted PDFs (including ``#XX`` name-escaped ``/Encrypt``),
    mismatched/oversized inline ``/Length``, missing or truncated stream dicts, smuggled object
    markers inside image/unfiltered streams, invalid image magic headers, unsupported predictors
    (e.g. TIFF Predictor 2), indirect ``/Filter`` or ``/DecodeParms``, unsupported/malformed/duplicate
    declared filters, unverified custom ``/ToUnicode``/``/Differences`` fonts, or bomb streams.
    """
    if not data:
        return False

    # Layer A: Real xref-aware extraction first.
    anydoc_status = "skipped"
    anydoc_text: Optional[str] = None
    if data[:5] == b"%PDF-" and len(data) <= _MAX_PDF_SCAN_DECOMPRESS_BYTES:
        anydoc_status, anydoc_text = _extract_pdf_text_with_status(data)
        if anydoc_status == "encrypted":
            return True
        if anydoc_status == "ok" and anydoc_text and _text_triggers_redaction(anydoc_text, redactor):
            return True

    # Layer B: Single-pass structural partition + hardened stream scanner.
    remaining = _MAX_PDF_SCAN_DECOMPRESS_BYTES
    pos = 0
    min_dict_pos = 0
    non_stream_start = 0
    non_stream_chunks: list[bytes] = []
    has_custom_font_map = False

    while True:
        stream_match = _PDF_STREAM_START_RE.search(data, pos)
        if stream_match is None:
            break
        status, stream_dict = _extract_stream_dict(data, stream_match.start(), min_pos=min_dict_pos)
        if status == "fail_closed":
            return True
        if status == "skip":
            pos = stream_match.end()
            continue
        non_stream_chunks.append(data[non_stream_start : stream_match.start()])
        body, next_pos, next_min_dict_pos, failed_closed = _locate_pdf_stream_body(
            data, stream_match.end(), stream_dict,
        )
        if failed_closed:
            return True
        pos = next_pos
        min_dict_pos = next_min_dict_pos
        non_stream_start = next_pos
        if not has_custom_font_map and _PDF_CUSTOM_FONT_MAP_RE.search(stream_dict):
            has_custom_font_map = True
        if not body or _is_only_crlf(body):
            continue
        hit, decoded_buf, remaining = _scan_pdf_stream(stream_dict, body, remaining, redactor)
        if hit:
            return True
        if decoded_buf and not has_custom_font_map and _PDF_CUSTOM_FONT_MAP_RE.search(_decode_pdf_names(decoded_buf)):
            has_custom_font_map = True

    non_stream_chunks.append(data[non_stream_start:])
    non_stream_bytes = non_stream_chunks[0] if len(non_stream_chunks) == 1 else b"".join(non_stream_chunks)
    decoded_names = _decode_pdf_names(non_stream_bytes)
    if b"/Encrypt" in non_stream_bytes or b"/Encrypt" in decoded_names:
        return True
    if not has_custom_font_map and _PDF_CUSTOM_FONT_MAP_RE.search(decoded_names):
        has_custom_font_map = True
    if _scan_pdf_buffer(non_stream_bytes, redactor):
        return True
    if has_custom_font_map and (anydoc_status != "ok" or not (anydoc_text or "").strip()):
        return True
    return False
