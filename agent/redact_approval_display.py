"""Approval-prompt display: mask a command's secrets without hiding what runs, and make hidden
content in it visible. Re-exported by ``agent.redact``."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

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


# An unquoted ``;``/``|``/``&``/``)`` ends a shell value and ``$(…)`` runs a command, but the masking
# rules read a value up to the next space: ``PW=x; rm -rf build`` showed as one command (#162644).
# So a command is masked piece by piece, with each substitution standing in as a variable reference.
SUBSTITUTION_MARK = "${HERMES_SUB_"
_MARK_RE = re.compile(r"\$\{HERMES_SUB_(\d+)\}")
_STRUCTURE = (";", "|", "&", "(", ")", "`")
_ECHO_RE = re.compile(r"(\s*(?:echo|printf)\s+(?:-\w+\s+)*)(?!-)([^\s$`;|&<>()]+|'[^']*'|\"[^\"$`\\]*\")(\s*)")
_MAX_NESTING = 40
_HEREDOC_RE = re.compile(r"""<<(-?)[ \t]*((?:'[^'\n]*'|"[^"\n]*"|\\.|[\w.+-])+)""")
_QUOTED_RE = re.compile(r"'[^']*+'")
_ANSI_C_QUOTED_RE = re.compile(r"'(?:\\.|[^'\\])*+'", re.DOTALL)
_GUARD = "x "  # keeps a piece that does not start a command from matching the start-of-line rules


def mask_around_substitutions(value: str) -> str:
    """``***`` for each literal part of a masked value; the substitutions in it stay."""
    parts = _MARK_RE.split(value)
    return "".join(f"{SUBSTITUTION_MARK}{part}}}" if i % 2 else "***" * bool(part)
                   for i, part in enumerate(parts)) or "***"


def is_glued_substitution(value: str) -> bool:
    """``$(cmd)literal``: not a bare reference, part of the value is written out."""
    return SUBSTITUTION_MARK in value and _MARK_RE.sub("", value) != ""


def _heredocs_end(text: str, i: int, heredocs: list[tuple[str, str]]) -> int:
    """Where the here-document bodies that begin after the line break at *i* end: the text's end when one never does."""
    for dash, word in heredocs:
        last = re.compile(rf"^{dash and chr(9) + '*'}{re.escape(word)}$", re.MULTILINE).search(text, i + 1)
        if not last:
            return len(text)
        i = last.end()
    return i


def _is_group_paren(text: str, i: int, begin: int, parens: list[str]) -> bool:
    """Track the parenthesis at *i* in *parens*; whether it opens or closes a subshell."""
    if text[i] == "(":
        starts = i == begin or text[i - 1] in " \t\n;&|(`"
        parens.append("math" if starts and text.startswith("((", i) else "group" if starts else "word")
        return starts
    # A subshell's end is followed by an operator; ``(curl https://u:a)b@host)`` is still one word.
    return (parens.pop() if parens else "") != "word" and text[i + 1:i + 2] in ("", *" \t\n;&|)<>`")


def _scan(text: str, i: int, closer: str, depth: int) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Read shell text from *i* to *closer*: its end (-1 when it never closes), and the spans of the
    separators and command substitutions on this level. The body of a here-document is not split, nor what
    follows an unclosed quote. A parenthesis inside a word (``pw=a(b)c``) separates nothing."""
    separators: list[tuple[int, int]] = []
    substitutions: list[tuple[int, int]] = []
    parens: list[str] = []
    heredocs: list[tuple[str, str]] = []
    begin, braces, quoted, n = i, 0, False, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == closer and not quoted and not parens and not braces:
            return i, separators, substitutions
        if c == '"':
            quoted = not quoted
        elif c == "`" or text.startswith("$(", i):
            start = i + (1 if c == "`" else 2)
            end = _scan(text, start, "`" if c == "`" else ")", depth + 1)[0] if depth < _MAX_NESTING else -1
            if end < 0:
                break
            substitutions.append((i, end + 1))
            i = end
        elif text.startswith("${", i):
            braces += 1
            i += 1
        elif c == "}" and braces:
            braces -= 1
        elif quoted:
            pass
        elif c == "'":
            literal = (_ANSI_C_QUOTED_RE if text[i - 1:i] == "$" else _QUOTED_RE).match(text, i)
            if not literal:
                break
            i = literal.end() - 1
        elif braces:
            pass
        elif c == "#" and (i == begin or text[i - 1] in " \t\n;&|()"):
            i = text.find("\n", i)
            if i < 0:
                break
            continue
        elif c == "\n" and heredocs:
            i, heredocs = _heredocs_end(text, i, heredocs), []
            continue
        elif text.startswith("<<", i):
            opened = None if "math" in parens or text.startswith("<<<", i) else _HEREDOC_RE.match(text, i)
            if opened:
                heredocs.append((opened.group(1), re.sub(r"""['"\\]""", "", opened.group(2))))
            i = opened.end() if opened else i + (3 if text.startswith("<<<", i) else 2)
            continue
        elif c in ";|&" or c in "()" and _is_group_paren(text, i, begin, parens):
            separators.append((i, i + 1))
        i += 1
    return -1, separators, substitutions


def redact_shell_text(text: str, redact: Callable[[str], str], *, _depth: int = 0) -> str:
    """*redact* applied to a shell command without losing its separators or substitutions."""
    if not _depth:
        from agent.redact import _redact_exact_values
        text = _redact_exact_values(text)  # a registered value may itself hold a separator
        text = text.replace(SUBSTITUTION_MARK, "${HERMES-SUB_")  # only we write that one
    whole = redact(text)
    swallowed = any(whole.count(mark) < text.count(mark) for mark in _STRUCTURE)
    if not swallowed and "$(" not in text and "`" not in text:
        return whole
    _, separators, substitutions = _scan(text, 0, "", _depth)
    out, pos, index = [], 0, 0
    for start, end in [*separators, (len(text), len(text))]:
        inner = []
        while index < len(substitutions) and substitutions[index][0] < start:
            inner.append(substitutions[index])
            index += 1
        starts_command = not pos or swallowed and text[pos - 1] in ";|&"
        out += [_redact_piece(text, pos, start, inner, redact, starts_command, _depth), text[start:end]]
        pos = end
    return "".join(out)


def _redact_piece(text: str, start: int, end: int, substitutions: list[tuple[int, int]],
                  redact: Callable[[str], str], starts_command: bool, depth: int) -> str:
    def masked(piece: str) -> str:
        shown = piece if starts_command else _GUARD + piece
        shown = redact(shown)
        return shown if starts_command else shown.removeprefix(_GUARD)

    parts, pos = [], start
    for i, (a, b) in enumerate(substitutions):
        parts += [text[pos:a], f"{SUBSTITUTION_MARK}{i}}}"]
        pos = b
    piece = "".join(parts) + text[pos:end]
    shown = masked(piece) if piece.strip() else piece
    if any(f"{SUBSTITUTION_MARK}{i}}}" not in shown for i in range(len(substitutions))):
        plain = masked(text[start:end])  # a rule the real text does not trigger took the reference
        if all(text[a:b] in plain for a, b in substitutions):
            return plain
    template = shown
    for i, (a, b) in enumerate(substitutions):
        mark, opener = f"{SUBSTITUTION_MARK}{i}}}", "`" if text[a] == "`" else "$("
        body = text[a + len(opener):b - 1]
        # ``PW=$(echo hunter2)`` is ``PW=hunter2``: masked when the rules would mask that.
        if (echo := _ECHO_RE.fullmatch(body)) and (literal := echo.group(2).strip("'\"")):
            if masked(piece.replace(mark, literal)) != template.replace(mark, literal):
                body = f"{echo.group(1)}***{echo.group(3)}"
        run = opener + redact_shell_text(body, redact, _depth=depth + 1) + text[b - 1]
        # A rule that masks the whole value drops the reference: still say what it runs.
        shown = shown.replace(mark, run) if mark in shown else f"{shown} ⟨masked value runs {run}⟩"
    return shown
