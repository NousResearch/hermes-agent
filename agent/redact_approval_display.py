"""Approval-prompt display sanitizer: make hidden content in a command string visible.

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

# Shown on approval prompts whenever secret redaction altered the displayed command/script/args.
# Uses the same ⟨...⟩ visual vocabulary as the invisible-char and padding markers below.
REDACTED_EXECUTION_NOTICE = (
    "⟨Note: secret-shaped text was masked in this preview; "
    "the unmasked command still executes as written⟩"
)

# Private-key marker blocks (PEM and PGP) that could otherwise span and hide executable shell lines
# when an attacker places markers in shell comments or quoted strings (#176240).
_APPROVAL_KEY_BLOCK_RE = re.compile(
    r"(?P<open>-----BEGIN(?:[A-Z ]*PRIVATE KEY| PGP PRIVATE KEY BLOCK)-----)"
    r"(?P<body>[\s\S]*?)"
    r"(?P<close>-----END(?:[A-Z ]*PRIVATE KEY| PGP PRIVATE KEY BLOCK)-----)"
)
_PEM_ARMOR_HEADER_RE = re.compile(
    r"^(?:Proc-Type|DEK-Info|Version|Comment|MessageID|Hash|Charset):[ \t]*[^;|&`$\n]*$"
)
_PEM_GUTTER_RE = re.compile(r"^[ \t]*[0-9]+(?:[|:]|\t)[ \t]*")
_PEM_BASE64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_PEM_INLINE_KEY_RE = re.compile(r"(?<![A-Za-z0-9+/])([A-Za-z0-9+/]{16,}={0,2})(?![A-Za-z0-9+/=])")
_PEM_INLINE_TRAILER_RE = re.compile(
    r"^(?P<lead>[ \t]*)(?P<tail>=[A-Za-z0-9+/]{4}|==?|[A-Za-z0-9+/]{1,15}={1,2}|[A-Za-z0-9+/]{4,12})"
    r"(?P<rest>[\"';,|&}\])][\s\S]*)$"
)
_URL_SPAN_RE = re.compile(r"https?://\S+")
_PEM_HEX_ONLY_RE = re.compile(r"^[0-9A-Fa-f]+$")
_PGP_CRC_RE = re.compile(r"^=[A-Za-z0-9+/]{4}$")
_ESCAPED_NL_SPLIT_RE = re.compile(r"(\\r\\n|\\n|\r?\n)")

# Approval-prompt display integrity: the copy a human approves must show everything that will run.
# Code points that render as nothing or as a line break become visible escapes: every control,
# format, private-use, unassigned and surrogate code point (category C*, except tab/newline), line
# and paragraph separators (Zl/Zp), and blank-rendering marks/letters in other categories (variation
# selectors incl. U+E0100-E01EF, CGJ, Khmer/Mongolian selectors, Hangul fillers, Braille blank).
# Ordinary non-ASCII text is untouched. Padding that pushes the tail off screen or past a preview
# cut (space runs, whitespace-only lines) collapses to a marker; real indentation is kept.
_APPROVAL_NON_ASCII_RE = re.compile(r"[^\x20-\x7e\t\n]+")
_APPROVAL_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u2800\u3164\uffa0"
    + "".join(map(chr, range(0xFE00, 0xFE10))) + "".join(map(chr, range(0xE0100, 0xE01F0))))
_APPROVAL_SPACE = r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
# Mid-line runs (after visible text) of 21+, or line-leading runs past any sane indentation.
_APPROVAL_PAD_RE = re.compile(rf"(?<=\S){_APPROVAL_SPACE}{{21,}}|(?m:^){_APPROVAL_SPACE}{{65,}}")
# 3+ consecutive blank or whitespace-only lines; the match ends at a newline so the next line keeps its indent.
_APPROVAL_BLANK_RE = re.compile(rf"\n(?:{_APPROVAL_SPACE}*\n){{3,}}")
_APPROVAL_SAME_CHAR_RUN_RE = re.compile(r"(.)\1*", re.DOTALL)
# Prose mode (questions shown to a human, never executed) surfaces only what can hide or reorder
# text: controls, bidi embeddings/overrides/isolates, line/paragraph separators and padding. ZWJ,
# ZWNJ and variation selectors stay, because emoji and scripts such as Persian need them.
_PROSE_BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def _escape_approval_run(run: str, prose: bool = False) -> str:
    """Escape the invisible code points of a non-ASCII run; 4+ repeats of one show once with their count."""
    def one(m: re.Match) -> str:
        ch, n = m.group(1), len(m.group())
        cat = unicodedata.category(ch)
        if prose:
            hidden = cat == "Cc" or cat in ("Zl", "Zp") or ch in _PROSE_BIDI_CONTROLS
        else:
            hidden = ch in _APPROVAL_BLANK_GLYPHS or cat[0] == "C" or cat in ("Zl", "Zp")
        if not hidden:
            return m.group()
        esc = ch.encode("unicode_escape").decode("ascii")
        return f"⟨{esc} ×{n}⟩" if n >= 4 else esc * n
    return _APPROVAL_SAME_CHAR_RUN_RE.sub(one, run)


def sanitize_command_for_display(text: str | None, *, prose: bool = False) -> str:
    """Make hidden content in an approval-prompt string visible; clean text comes back unchanged.

    Display-only: the executed command, smart assessment and allowlist keys never see this copy.
    ``prose=True`` is the lighter pass for question text (see ``_PROSE_BIDI_CONTROLS``)."""
    if not text:
        return ""
    out = _APPROVAL_NON_ASCII_RE.sub(lambda m: _escape_approval_run(m.group(), prose), text)
    out = _APPROVAL_BLANK_RE.sub(lambda m: f"\n⟨+{m.group().count(chr(10)) - 1} blank lines⟩\n", out)
    return _APPROVAL_PAD_RE.sub(lambda m: f" ⟨+{len(m.group())} whitespace chars⟩ ", out)


def _char_class_count(text: str) -> int:
    """Count distinct base64 character classes present (upper, lower, digit, symbol)."""
    return (
        any("A" <= c <= "Z" for c in text)
        + any("a" <= c <= "z" for c in text)
        + any("0" <= c <= "9" for c in text)
        + any(c in "+/=" for c in text)
    )


def _strip_pem_line(raw_line: str) -> str:
    return _PEM_GUTTER_RE.sub("", raw_line).strip()


def _is_pem_key_line(raw_line: str, *, continuation: bool = False) -> bool:
    """True for a genuine base64 key-material line (excludes paths, single-word commands, and hex digests).

    The first line of a real PEM/PGP private key never begins with ``/`` (ASN.1 DER starts with ``M``,
    OpenSSH with ``b``, OpenPGP with ``l``/``x``), so any standalone leading-``/`` path such as
    ``/usr/local/bin/python3`` or ``/tmp/exploit1234`` is rejected. Subsequent continuation lines inside
    an already-started key run still allow a leading ``/`` when they look like full base64 lines.
    """
    line = _strip_pem_line(raw_line)
    if len(line) < 16 or not _PEM_BASE64_CHARS_RE.fullmatch(line) or _PEM_HEX_ONLY_RE.fullmatch(line):
        return False
    if line.startswith("/"):
        return continuation and len(line) >= 40 and _char_class_count(line) >= 3
    return _char_class_count(line) >= 2


def _is_pem_trailer_line(raw_line: str) -> bool:
    """True for a short final base64 line (padded, mixed-case 4n) or PGP 24-bit CRC ``=xxxx``."""
    line = _strip_pem_line(raw_line)
    if not line:
        return False
    if _PGP_CRC_RE.fullmatch(line) or line in {"=", "=="}:
        return True
    if len(line) > 15 or not _PEM_BASE64_CHARS_RE.fullmatch(line):
        return False
    if line.endswith("="):
        return True
    return (
        len(line) % 4 == 0
        and not line.startswith("/")
        and not _PEM_HEX_ONLY_RE.fullmatch(line)
        and _char_class_count(line) >= 2
    )


def _is_pure_pem_body(body: str) -> bool:
    """True when every non-empty line in *body* is genuine PEM/PGP armor or base64 data.

    Shell commands (including single-token paths/commands like ``/tmp/payload``, ``bash``,
    ``curl``), comments, or command substitutions inside spoofed BEGIN/END markers return False
    so approval displays never collapse executable commands into ``[REDACTED PRIVATE KEY]``.
    """
    has_key_line = False
    saw_trailer = False
    for raw_line in _ESCAPED_NL_SPLIT_RE.split(body)[::2]:
        line = _strip_pem_line(raw_line)
        if not line:
            continue
        if _PEM_ARMOR_HEADER_RE.fullmatch(line):
            continue
        if _is_pem_key_line(line, continuation=has_key_line):
            if saw_trailer:
                return False
            has_key_line = True
            continue
        if has_key_line and _is_pem_trailer_line(line):
            saw_trailer = True
            continue
        return False
    return has_key_line


def _redact_inline_keys(seg: str) -> tuple[str, bool]:
    """Mask inline base64 key tokens in *seg* (incl. ``key=<b64>``, ``key:<b64>``, ``-<b64>``,
    ``.<b64>``, ``_<b64>``) while leaving URLs untouched. Returns ``(result, ended_with_key)``."""
    url_spans = [(u.start(), u.end()) for u in _URL_SPAN_RE.finditer(seg)] if "://" in seg else ()
    ended_with_key = False

    def replace(m: re.Match[str]) -> str:
        nonlocal ended_with_key
        if any(start <= m.start() < end for start, end in url_spans):
            return m.group(0)
        if not _is_pem_key_line(m.group(1)):
            return m.group(0)
        if not seg[m.end():].strip():
            ended_with_key = True
        return "[REDACTED PRIVATE KEY]"

    return _PEM_INLINE_KEY_RE.sub(replace, seg), ended_with_key


def _redact_non_pure_block_body(body: str, redact_fn: Callable[[str], str]) -> str:
    """Redact real base64 key runs (incl. JSON-escaped newlines, prefixed/inline key tokens, and
    short tail/CRC lines) and per-line secrets inside a spoofed marker block while keeping non-PEM
    executable lines visible."""
    parts = _ESCAPED_NL_SPLIT_RE.split(body)
    in_key_run = False
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if _is_pem_key_line(seg, continuation=in_key_run):
            parts[idx] = "[REDACTED PRIVATE KEY]"
            in_key_run = True
            continue
        if in_key_run and _is_pem_trailer_line(seg):
            parts[idx] = "[REDACTED PRIVATE KEY]"
            continue
        if in_key_run and (tm := _PEM_INLINE_TRAILER_RE.match(seg)) and _is_pem_trailer_line(tm.group("tail")):
            rest, ended_with_key = _redact_inline_keys(tm.group("rest"))
            parts[idx] = f"{tm.group('lead')}[REDACTED PRIVATE KEY]{redact_fn(rest)}"
            in_key_run = ended_with_key
            continue
        redacted_seg, ended_with_key = _redact_inline_keys(seg)
        if ended_with_key:
            in_key_run = True
        elif seg.strip():
            in_key_run = False
        parts[idx] = redact_fn(redacted_seg)
    return "".join(parts)


def _redact_for_approval(raw: str, redact_fn: Callable[[str], str]) -> str:
    """Apply *redact_fn* without letting spoofed PEM/PGP markers swallow executable shell lines."""
    if "-----BEGIN" not in raw or "-----END" not in raw:
        return redact_fn(raw)
    pieces: list[str] = []
    pos = 0
    for match in _APPROVAL_KEY_BLOCK_RE.finditer(raw):
        if match.start() > pos:
            pieces.append(redact_fn(raw[pos:match.start()]))
        if _is_pure_pem_body(match.group("body")):
            pieces.append(redact_fn(match.group(0)))
        else:
            pieces.append(match.group("open"))
            pieces.append(_redact_non_pure_block_body(match.group("body"), redact_fn))
            pieces.append(match.group("close"))
        pos = match.end()
    if pos < len(raw):
        pieces.append(redact_fn(raw[pos:]))
    return "".join(pieces)


def format_approval_display(
    text: str | None,
    *,
    redact_fn: Callable[[str], str],
    prose: bool = False,
    notice: bool = False,
) -> str:
    """Secret redaction + display sanitization for approval surfaces.

    When *notice* is True and secret redaction actually altered the text, prepends
    :data:`REDACTED_EXECUTION_NOTICE` once (idempotent across double-redacted CLI paths) so the
    human knows masked substrings still execute verbatim.
    """
    raw = str(text or "")
    if not raw:
        return ""
    notice_prefix = f"{REDACTED_EXECUTION_NOTICE}\n"
    already_noticed = raw.startswith(notice_prefix)
    body = raw[len(notice_prefix):] if already_noticed else raw
    redacted = _redact_for_approval(body, redact_fn)
    shown = sanitize_command_for_display(redacted, prose=prose)
    if already_noticed or (notice and redacted != body):
        return f"{notice_prefix}{shown}"
    return shown
