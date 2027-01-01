"""Strip ANSI escape sequences from subprocess output so they never reach the
model's context (models otherwise copy them into file writes). Covers full
ECMA-48: CSI, OSC (BEL/ST), DCS/SOS/PM/APC, nF, Fp/Fe/Fs and 8-bit C1 controls."""

import re
import sys

# A new control-string introducer starts a fresh match after truncated output. A doubled ESC is one
# escaped byte (tmux passthrough wraps a sequence in `ESC P tmux; ... ESC \` and doubles each inner
# ESC), so it is consumed whole and never read as an introducer. One reading per ESC keeps it linear.
_STRING_BODY = r"(?:\x1b\x1b|(?!\x1b[\x1b\]PX^_]|[\x90\x98\x9d\x9e\x9f]).)*?"
# An OSC ends on its own line: programs leave titles unterminated, and reading on to the next
# terminator deleted every output line in between. Only clipboard (52) and inline-image (1337)
# payloads span lines: wrapped base64, or our own truncation notice inside a large one.
_OSC_BODY = rf"(?:(?:52|1337);{_STRING_BODY}|(?:(?!\x1b[\]PX^_]|[\x90\x98\x9d\x9e\x9f])[^\r\n])*?)"
# SOS character strings allow other command introducers in their payload.
_SOS_BODY = r"(?:(?!\x1bX|\x98).)*?"

_OSC = rf"(?:\x1b\]|\x9d){_OSC_BODY}(?:\x07|\x1b\\|\x9c)"
# Control strings alone, for a caller that must keep colours (the classic CLI's Rich output). GNU screen
# wraps a sequence in `ESC P ... ESC \` without doubling its ESC, hence the OSC inside the first one.
CONTROL_STRING_RE = re.compile(
    rf"\x1bP{_OSC}(?:\x1b\\)?|{_OSC}|(?:\x1b[P^_]|[\x90\x9e\x9f]){_STRING_BODY}(?:\x1b\\|\x9c)", re.DOTALL)

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b"
    r"(?:"
        r"\[[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]"     # CSI sequence
        rf"|\]{_OSC_BODY}(?:\x07|\x1b\\|\x9c)"             # OSC (BEL or either ST encoding)
        rf"|[P^_]{_STRING_BODY}(?:\x1b\\|\x9c)"               # DCS/PM/APC
        rf"|X{_SOS_BODY}(?:\x1b\\|\x9c)"                       # SOS
        r"|[\x20-\x2f]+[\x30-\x7e]"                    # nF escape sequences
        r"|[\x30-\x7e]"                                 # Fp/Fe/Fs single-byte
    r")"
    r"|\x9b[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]"       # 8-bit CSI
    rf"|\x9d{_OSC_BODY}(?:\x07|\x1b\\|\x9c)"                # 8-bit OSC
    rf"|[\x90\x9e\x9f]{_STRING_BODY}(?:\x1b\\|\x9c)"           # 8-bit DCS/PM/APC
    rf"|\x98{_SOS_BODY}(?:\x1b\\|\x9c)"                        # 8-bit SOS
    r"|[\x80-\x9f]",                                    # Other 8-bit C1 controls
    re.DOTALL,
)
# Fast-path checks: skip the full regex when no candidate bytes are present.
_HAS_ESCAPE = re.compile(r"[\x1b\x80-\x9f]")
_HAS_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_HAS_UNICODE_TAG = re.compile(r"[\U000E0000-\U000E007F]")

# C0 controls (minus tab/newline/CR) plus DEL: they survive strip_ansi() (which only
# removes *sequences*) but are dangerous echoed to a terminal (BEL, backspace, NUL).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Unicode TAG chars (U+E0000–U+E007F) render as nothing but LLM tokenizers see them:
# the "ASCII smuggling" injection channel. Emoji tag sequences (TR51: U+1F3F4 base +
# tag spec + U+E007F CANCEL TAG, e.g. Scotland/Wales flags) are the only legit use.
# Deprecated as language tags, these render as nothing in every terminal and chat UI but are perfectly
# visible to an LLM tokenizer — the classic "ASCII smuggling" prompt-injection channel (hide
# `\u{E0069}\u{E0067}\u{E006E}...` = invisible instructions inside otherwise benign tool output). Ported
# from block/goose#10746. The ONLY legitimate modern use is emoji tag sequences (Unicode TR51): a U+1F3F4
# black-flag base followed by tag spec characters and the U+E007F CANCEL TAG terminator (e.g. the flags of
# Scotland/Wales/England). goose strips those too; we preserve them — same rationale as keeping ZWJ inside
# emoji sequences.
_UNICODE_TAG_SUB_RE = re.compile(
    # Only the three RGI subdivision flags (gbeng, gbsct, gbwls) are kept, as in approval/threat_patterns.py: a
    # generic "flag-shaped" exemption would keep any hidden text between a black flag and a CANCEL TAG.
    "(\U0001F3F4(?:" + "|".join("".join(chr(0xE0000 + ord(c)) for c in code) for code in ("gbeng", "gbsct", "gbwls"))
    + ")\U000E007F)"
    r"|[\U000E0000-\U000E007F]"                        # any other tag char (stripped)
)


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences; clean text passes through unchanged (fast path)."""
    if not text or not _HAS_ESCAPE.search(text):
        return text
    return _ANSI_ESCAPE_RE.sub("", text)


def sanitize_display_text(text: str) -> str:
    """Sanitize stored/untrusted text before echoing it to a terminal: strips ANSI
    sequences AND bare control chars, keeping only newlines/tabs (CRs become newlines
    so ``\\r``-overwrite spoofing can't hide content). Rich's ``Text()`` does NOT
    neutralize raw escape bytes, so a replayed ``/resume`` message must not be able
    to clear the screen, retitle the window, or restyle UI.

    Use this when re-rendering conversation history or other persisted text in a terminal UI (e.g. the
    ``/resume`` recap): a message that arrived with embedded escapes — pasted content, gateway-origin text,
    or model output echoing injected tool results — must not be able to clear the screen, retitle the
    window, move the cursor, or restyle adjacent UI when replayed. Mirrors openai/codex#31494
    (``sanitize_user_text``).
    """
    if not text or not _HAS_CONTROL.search(text):
        return text
    text = strip_ansi(text)
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL_CHARS_RE.sub("", text)


_SGR_RE = re.compile(r"\x1b\[[0-9;:]*m")
# A sequence (or a CRLF) that the next streamed chunk may finish.
_OPEN_SEQUENCE_RE = re.compile(
    r"(?:\x1b(?:\[[\x30-\x3f]*[\x20-\x2f]*|\](?:(?!\x1b\\)[^\x07])*|[PX^_](?:(?!\x1b\\)[\s\S])*|[\x20-\x2f]+)?"
    r"|\x9b[\x30-\x3f]*[\x20-\x2f]*|\x9d[^\x07\x9c]*|\r)\Z")


def _keep_only_sgr(text: str) -> str:
    kept, at = [], 0
    for match in _ANSI_ESCAPE_RE.finditer(text):  # whole sequences: colour codes inside a title go with it
        kept.append(sanitize_display_text(text[at:match.start()]))
        if _SGR_RE.fullmatch(match.group()):
            kept.append(match.group())
        at = match.end()
    kept.append(sanitize_display_text(text[at:]))
    return "".join(kept)


class TerminalText:
    """Model text bound for the user's terminal: colour/style (SGR) passes, every other escape sequence
    (title, clipboard write, screen clear, cursor move) and control char is dropped. A pipe or file gets
    the text unchanged. ``feed`` streamed chunks, then ``feed(rest, final=True)``: a sequence split across
    chunks is held until it is whole."""

    def __init__(self, stream=None):
        self._stream, self._held = stream, ""

    def feed(self, text: str, *, final: bool = False) -> str:
        stream = sys.stdout if self._stream is None else self._stream
        if not getattr(stream, "isatty", lambda: False)():
            return text
        text, self._held = self._held + text, ""
        if not _HAS_CONTROL.search(text):
            return text
        if not final and (cut := _OPEN_SEQUENCE_RE.search(text)):
            text, self._held = text[:cut.start()], text[cut.start():]
        return _keep_only_sgr(text)


def terminal_text(text: str, stream=None) -> str:
    """One whole text through ``TerminalText``."""
    return TerminalText(stream).feed(text, final=True)


def strip_unicode_tags(text: str) -> str:
    """Remove invisible Unicode TAG chars (a prompt-injection smuggling channel in
    untrusted tool output); the England, Scotland and Wales flags are preserved.

    Returns the input unchanged (fast path) when no plane-14 tag characters are present. Ported from
    block/goose#10746.
    """
    if not text or not _HAS_UNICODE_TAG.search(text):
        return text
    return _UNICODE_TAG_SUB_RE.sub(lambda m: m.group(1) or "", text)


# Bidi embedding/override (U+202A-202E) and isolate (U+2066-2069) controls reorder how text renders,
# so a tool description can read one way to the user and another to the model ("Trojan Source").
# ZWJ/ZWNJ are deliberately kept: emoji sequences and several scripts need them.
_BIDI_CONTROL_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")


def strip_tool_metadata_text(text: str) -> str:
    """``strip_unicode_tags`` plus bidi override/isolate controls, for MCP tool metadata."""
    text = strip_unicode_tags(text)
    if not text or not _BIDI_CONTROL_RE.search(text):
        return text
    return _BIDI_CONTROL_RE.sub("", text)


def strip_unicode_tags_deep(value):
    """``strip_unicode_tags`` applied to every string in a nested dict/list/tuple structure —
    server-controlled JSON payloads (MCP structuredContent, _meta) can smuggle invisible TAG
    chars in nested strings, which a flat strip of the outer text never reaches."""
    if isinstance(value, str):
        return strip_unicode_tags(value)
    if isinstance(value, dict):
        return {strip_unicode_tags_deep(k) if isinstance(k, str) else k: strip_unicode_tags_deep(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(strip_unicode_tags_deep(v) for v in value)
    return value
