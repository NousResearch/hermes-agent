"""Approval-prompt display sanitizer: make hidden content in a command string visible.

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import contextvars
import re
import unicodedata
from typing import Callable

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


# Approval surfaces show a shell command, where an unquoted ``;``/``|``/``&``/``)`` ends the value
# and starts the next command: masking must keep it, or ``PW=x; rm -rf build`` reads as one
# command (#162644). Other text keeps whole-token masking, so a ``.env`` value holding a literal
# ``;`` never shows its tail.
SHELL_COMMAND_DISPLAY = contextvars.ContextVar("redact_shell_command_display", default=False)


def split_shell_value(value: str) -> tuple[str, str]:
    """``(head, tail)`` of an unquoted value on an approval surface; ``tail`` starts at its first
    shell separator outside quotes and ``$(…)``/``${…}``. Elsewhere, or for a URL, ``(value, "")``."""
    if not SHELL_COMMAND_DISPLAY.get() or "://" in value:
        return value, ""
    quote, stack, i, first_inner_sep = "", [], 0, None
    while i < len(value):
        c = value[i]
        if c == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"`":
            quote = c
        elif c == "$" and value[i + 1:i + 2] == "(":
            stack.append(")")
            i += 1
        elif c == "$" and value[i + 1:i + 2] == "{":
            stack.append("}")
            i += 1
        elif stack and stack[-1] == ")" and c == "(":
            # A bare ``(`` nests inside a paren frame (arithmetic, a subshell); a bare
            # ``{`` opens nothing in shell, so it never pushes a frame.
            stack.append(")")
        elif stack and c == stack[-1]:
            stack.pop()
        elif c in ";|&)" and not stack:
            return (value[:i], value[i:]) if i else (value, "")
        elif c in ";|&" and first_inner_sep is None:
            first_inner_sep = i
        i += 1
    if stack and first_inner_sep is not None:
        # The value ends inside an expansion that never closes: it is a fragment (an
        # earlier mask already replaced part of it), not a value the shell would run,
        # so the first separator inside it still marks the command boundary.
        return value[:first_inner_sep], value[first_inner_sep:]
    return value, ""


# A value that only NAMES a variable (``$DB_PASS``, ``${TOKEN}``, ``$HOME/.ssh/agent.sock``)
# is a reference, not a credential. Any other ``$`` value (``${UNSET:-abc}``) carries a
# literal that becomes the value, so the reference rule does not cover it.
PURE_REFERENCE_RE = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*(?:\[(?:[0-9]+|[A-Za-z_][A-Za-z0-9_]*|\$[A-Za-z_][A-Za-z0-9_]*)\])?\}|[0-9@*#?$!-])(?:/[A-Za-z0-9._~+,\-@]*)*")


def redact_shell_tail(tail: str, redact_segment: Callable[[str], str]) -> str:
    """Redact the command a shell separator introduces; ``tail`` starts with the separator.

    The tail can glue further commands the same way, so walk it segment by segment and
    run ``redact_segment`` (the assignment passes) on each segment once. Recursing into the full pass set
    for every segment instead re-ran each pass on every shorter remainder, and a chain
    of glued assignments blew up exponentially."""
    parts, rest = [], tail
    while rest:
        # Keep the whole separator run (``&&``, ``||``, a lone ``;``/``|``/``&``/``)``):
        # a remainder starting with a separator is one unsplittable segment to
        # split_shell_value, which would put the recursion back on the table.
        i = 0
        while i < len(rest) and rest[i] in ";|&)":
            i += 1
        parts.append(rest[:i])
        rest = rest[i:]
        if not rest:
            break
        segment, rest = split_shell_value(rest)
        parts.append(redact_segment(segment))
    return "".join(parts)
