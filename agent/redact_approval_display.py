"""Approval-prompt display: mask a command's secrets without hiding what runs, and make hidden
content in it visible. Re-exported by ``agent.redact``."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from itertools import count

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
# ``echo`` or ``printf``, also by absolute path or through ``command``, ``builtin`` or ``env`` (with plain options).
_ABSOLUTE_PATH = r"(?:/[\w./+-]*/)?"
_ECHO_RE = re.compile(
    rf"\s*(?:(?:command(?:[ \t]+-p)?|builtin|{_ABSOLUTE_PATH}env(?:[ \t]+(?:-i|-u[ \t]*\w+|\w+=[\w./:,@%+-]*))*)"
    rf"(?:[ \t]+--)?[ \t]+)*{_ABSOLUTE_PATH}(?:echo(?:\s+-[neE]+)*|(printf)(?:\s+--)?)(?=\s)")
_WORD = r"""(?:\$'(?:\\.|[^'\\])*'|'[^']*'|"(?:\\.|[^"\\])*"|\$\{[^}]*\}|\\[^\n]|[^\s'"\\<>;|&()])++"""
# One operand, or a redirection and its target; anything else ends the ``echo``.
_OPERAND_RE = re.compile(rf"((?:[ \t\r]|\\\n)*)(?:(\d*>>?&?[ \t]*{_WORD})|({_WORD}))", re.DOTALL)
_REFERENCE_RE = re.compile(r"\$(?:\w+|\{\w+\})")  # a variable, or the stand-in for a substitution
_FORMAT_SPEC_RE = re.compile(r"%[-+ #0]*[\d*]*(?:\.[\d*]+)?[a-zA-Z%]|\\[a-z0]")
_MAX_JUDGED = 8  # operands of one ``echo`` tried in place of its substitution, longest first
_MAX_NESTING = 40
_BRACED = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"
# A word from its first variable on, and what in it is syntax rather than a written-out literal.
_REFERENCE_WORD_RE = re.compile(rf"""\$(?:\w+|{_BRACED})(?:\$?{_BRACED}|[^\s"'`;|&<>(){{}}])*""")
_REFERENCE_SYNTAX_RE = re.compile(r"""(\$\{\w+(?::?[-=+?])?|\$\w+|[{}"'\s]+)""")
_HEREDOC_RE = re.compile(r"""<<(-?)[ \t]*((?:'[^'\n]*'|"[^"\n]*"|\\.|[\w.+-])+)""")
_QUOTED_RE = re.compile(r"'[^']*+'")
_ANSI_C_QUOTED_RE = re.compile(r"'(?:\\.|[^'\\])*+'", re.DOTALL)
_WORD_RE = re.compile(r"[^\s\"'=]+")
_WORK_PER_CHAR, _WORK_FLOOR = 4, 1_000_000  # characters masked per command, a fraction of a second
# Keeps a piece that does not start a command from matching the start-of-line rules without naming a
# program for the assignment scan either: a word in front of ``KEY= value`` makes it a data argument.
# A ``|`` separates nothing else: a ``;`` starts the semicolon-delimited connection-string reading.
_GUARD = "| "


class ShellCommand(str):
    """Display text of a shell command, tagged by whoever knows the action type; other text is never read as
    shell. ``masked``: already masked, and masking it again would take the next command for part of a value.
    ``source``: the original text, when it was masked without ``force``. A surface that asks for ``force`` masks
    that instead, once (``forced``), and not at the gate, whose decision must not depend on it.
    Any copy that loses the tag (JSON, formatting) is masked again as plain text."""
    __slots__ = ("forced", "masked", "source")

    def __new__(cls, text: str, masked: bool = False, source: str | None = None):
        self = super().__new__(cls, text)
        self.masked, self.source, self.forced = masked, source, None
        return self


class _OverBudget(Exception):
    """The command holds more pieces than are worth masking one by one."""


def mask_around_substitutions(value: str) -> str:
    """``***`` for each literal part of a masked value; the substitutions in it stay."""
    parts = _MARK_RE.split(value)
    return "".join(f"{SUBSTITUTION_MARK}{part}}}" if i % 2 else "***" * bool(part)
                   for i, part in enumerate(parts)) or "***"


def is_glued_substitution(value: str) -> bool:
    """``$(cmd)literal``: not a bare reference, part of the value is written out."""
    return SUBSTITUTION_MARK in value and _MARK_RE.sub("", value) != ""


def literal_part(value: str) -> str:
    """What is written out in a value that starts with a substitution; any other value as it is."""
    return value.startswith(SUBSTITUTION_MARK) and _MARK_RE.sub("", value) or value


def _mask_reference_literals(shown: str, redact: Callable[[str], str]) -> str:
    """Mask an opaque literal inside or after a variable reference, as in ``API_TOKEN=${API_TOKEN:-literal}``, when
    *redact* would hide it written there alone. The reference and a default such as ``changeme`` stay."""
    from agent.redact import _looks_like_opaque_credential

    def one(m: re.Match) -> str:
        parts = _REFERENCE_SYNTAX_RE.split(m.group())
        for i in range(0, len(parts), 2):
            literal = parts[i]
            if literal != "***" and _looks_like_opaque_credential(literal):
                alone = shown[:m.start()] + literal + shown[m.end():]
                if redact(alone).count(literal) < alone.count(literal):
                    parts[i] = "***"
        return "".join(parts)

    return _REFERENCE_WORD_RE.sub(one, shown)


def _heredocs_end(text: str, i: int, heredocs: list[tuple[str, str]],
                  bodies: list[tuple[int, int]] | None = None) -> int:
    """Where the here-document bodies that begin after the line break at *i* end: the text's end when one
    never does. *bodies* collects each body's span."""
    for dash, word in heredocs:
        last = re.compile(rf"^{dash and chr(9) + '*'}{re.escape(word)}$", re.MULTILINE).search(text, i + 1)
        if bodies is not None:
            bodies.append((i + 1, last.start() if last else len(text)))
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


def _scan(text: str, i: int, closer: str, depth: int,
          bodies: list[tuple[int, int]] | None = None) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Read shell text from *i* to *closer*: its end (-1 when it never closes), and the spans of the
    separators and command substitutions on this level. The body of a here-document is not split, nor what
    follows an unclosed quote. A parenthesis inside a word (``pw=a(b)c``) separates nothing. *bodies*
    collects this level's here-document bodies; a ``$(…)`` body is read by its own recursive scan."""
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
            i, heredocs = _heredocs_end(text, i, heredocs, bodies), []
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


def _mask_heredoc(body: str, redact: Callable[[str], str]) -> str:
    """A here-document body is the file's content, not the command's own words, so *redact* masks it as
    plain text; a literal written into a ``${…}`` fallback is masked with it."""
    return _mask_reference_literals(redact(body), redact)


def redact_shell_text(text: str, redact: Callable[[str], str],
                      plain_redact: Callable[[str], str] | None = None) -> str:
    """*redact* applied to a shell command without losing its separators or substitutions; *plain_redact*
    masks here-document bodies, a file's content rather than the command's own words (#179755). A command
    that would take too long piece by piece is masked whole, as plain text is."""
    from agent.redact import _redact_exact_values
    text = _redact_exact_values(text)  # a registered value may itself hold a separator
    # Only we write the mark: the same text in the command gets a name of that length the command does not use.
    taken = set(re.findall(r"\$\{HERMES_(\d+)_", text))
    own = next(name for n in count() if (name := f"{n:03}") not in taken)
    text = text.replace(SUBSTITUTION_MARK, f"${{HERMES_{own}_")
    left = _WORK_PER_CHAR * len(text) + _WORK_FLOOR

    def bounded(part: str) -> str:
        nonlocal left
        left -= len(part)
        if left < 0:
            raise _OverBudget
        return redact(part)

    def bounded_plain(part: str) -> str:
        nonlocal left
        left -= len(part)
        if left < 0:
            raise _OverBudget
        return (plain_redact or redact)(part)

    try:
        shown = _redact_shell(text, lambda part: _mask_reference_literals(bounded(part), bounded), 0, bounded_plain)
    except _OverBudget:  # the whole text at once, with the body reading a here-document needs
        shown = (plain_redact or redact)(text)
    return shown.replace(f"${{HERMES_{own}_", SUBSTITUTION_MARK)


def _redact_shell(text: str, redact: Callable[[str], str], depth: int,
                  plain_redact: Callable[[str], str] | None = None) -> str:
    bodies: list[tuple[int, int]] = []
    _scan(text, 0, "", depth, bodies)
    if bodies:
        out, pos = [], 0
        for start, end in bodies:
            out += [_redact_command(text[pos:start], redact, depth, plain_redact),
                    _mask_heredoc(text[start:end], plain_redact or redact)]
            pos = end
        return "".join(out) + _redact_command(text[pos:], redact, depth, plain_redact)
    return _redact_command(text, redact, depth, plain_redact)


def _redact_command(text: str, redact: Callable[[str], str], depth: int,
                    plain_redact: Callable[[str], str] | None) -> str:
    whole = redact(text)
    swallowed = any(whole.count(mark) < text.count(mark) for mark in _STRUCTURE)
    if not swallowed and "$(" not in text and "`" not in text:
        return whole
    _, separators, substitutions = _scan(text, 0, "", depth)
    out, pos, index = [], 0, 0
    for start, end in [*separators, (len(text), len(text))]:
        inner = []
        while index < len(substitutions) and substitutions[index][0] < start:
            inner.append(substitutions[index])
            index += 1
        starts_command = not pos or swallowed and text[pos - 1] in ";|&"
        out += [_redact_piece(text, pos, start, inner, redact, starts_command, depth, plain_redact), text[start:end]]
        pos = end
    return "".join(out)


def _mask_glued(shown: str, sources: list[str], plain: Callable[[], str]) -> str:
    """Mask the literal parts next to a substitution that *plain*, the real text masked, does not show:
    ``API_TOKEN=$(id)Ab12Cd34xy`` is too short to judge without the ``$(id)``."""
    seen: list[str] = []

    def one(m: re.Match) -> str:
        if SUBSTITUTION_MARK not in m.group():
            return m.group()
        parts = _MARK_RE.split(m.group())
        # Plain text reads a value up to a space, so it says nothing about what follows ``$(cat file)``.
        if not any(parts[::2]) or any(re.search(r"\s", sources[int(i)]) for i in parts[1::2]):
            return m.group()
        if not seen:
            seen.append(plain())
        return "".join(f"{SUBSTITUTION_MARK}{part}}}" if i % 2 else part if part in seen[0] else "***"
                       for i, part in enumerate(parts))

    return _WORD_RE.sub(one, shown) if sources else shown


def _mask_operands(body: str, depth: int) -> tuple[str, list[str]]:
    """*body* with what a leading ``echo`` or ``printf`` writes out masked, and those literals. Variables,
    substitutions, a bare format such as ``%s`` and everything after the ``echo`` stay."""
    command = _ECHO_RE.match(body)
    if not command or depth > _MAX_NESTING:
        return body, []
    substitutions = _scan(body, 0, "", depth)[2]
    parts, pos = [], 0
    for i, (a, b) in enumerate(substitutions):
        parts += [body[pos:a], f"{SUBSTITUTION_MARK}{i}}}"]
        pos = b
    text = "".join(parts) + body[pos:]
    pos, is_format, literals = command.end(), bool(command.group(1)), []
    shown = text[:pos]
    while operand := _OPERAND_RE.match(text, pos):
        space, redirection, word = operand.groups()
        pos = operand.end()
        literal = "" if redirection else re.sub("[\"']", "", _REFERENCE_RE.sub("", word))
        if is_format and not redirection:
            is_format = False
            literal = literal if re.search(r"\w", _FORMAT_SPEC_RE.sub("", literal)) else ""
        if literal:
            literals.append(literal)
            word = mask_around_substitutions(word)
        shown += space + (redirection or word)
    rest = text[pos:]
    for i, (a, b) in enumerate(substitutions):
        mark, run = f"{SUBSTITUTION_MARK}{i}}}", body[a:b]
        rest = rest.replace(mark, run)
        if mark in shown:  # an operand of this ``echo``, so what it writes out ends up in the same value
            start = 1 if run[0] == "`" else 2
            inner, more = _mask_operands(run[start:-1], depth + 1)
            shown, literals = shown.replace(mark, run[:start] + inner + run[-1]), literals + more
    return shown + rest, literals


def _operand_names_credential(literal: str) -> bool:
    """Whether an echoed operand is a ``key= value`` pair the text rules call a secret (``password=
    hunter2``): config data the command writes out, so it is masked as text rather than read as shell.
    The same gate as the assignment passes: a key naming a credential is not enough for a value that is
    plainly not one (``token=local``), and the shell's own reading calls ``key= value`` empty anyway."""
    from agent.redact import _should_redact_assignment

    parts = re.split(r"[=:]", literal, maxsplit=1)
    if len(parts) < 2:
        return False
    key, value = parts[0].strip(), parts[1].strip()
    return bool(value) and _should_redact_assignment(key, value, check_keyword=True)


def _redact_piece(text: str, start: int, end: int, substitutions: list[tuple[int, int]],
                  redact: Callable[[str], str], starts_command: bool, depth: int,
                  plain_redact: Callable[[str], str] | None = None) -> str:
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
    shown = _mask_glued(shown, [text[a:b] for a, b in substitutions], lambda: masked(text[start:end]))
    template = shown
    for i, (a, b) in enumerate(substitutions):
        mark, opener = f"{SUBSTITUTION_MARK}{i}}}", "`" if text[a] == "`" else "$("
        body = text[a + len(opener):b - 1]
        # ``PW=$(echo hunter2 | rev)`` writes a password out: masked when the rules would mask ``PW=hunter2``,
        # or took the whole value. What a literal's own shape hides is left to the body's masking below.
        hidden, literals = _mask_operands(body, depth + 1)
        literal_redact = plain_redact or redact  # an echoed operand is data, not a command line
        if mark not in template or any(
                masked(piece.replace(mark, literal)) != template.replace(mark, literal_redact(literal))
                or _operand_names_credential(literal)
                for literal in sorted(set(literals), key=len)[-_MAX_JUDGED:]):
            body = hidden
        run = opener + _redact_shell(body, redact, depth + 1, plain_redact) + text[b - 1]
        # A rule that masks the whole value drops the reference: still say what it runs.
        shown = shown.replace(mark, run) if mark in shown else f"{shown} ⟨masked value runs {run}⟩"
    return shown


def redact_approval_display(text: str | None, *, force: bool = False, prose: bool = False, is_command: bool = False) -> str:
    """Secret redaction plus :func:`sanitize_command_for_display`, for every approval surface. Only a shell
    command (*is_command*, or tagged :class:`ShellCommand`) is read as shell, and it is masked once."""
    from agent.redact import _redact_enabled, _redact_exact_values, redact_sensitive_text
    if isinstance(text, ShellCommand) and text.masked:
        if not force or text.source is None:
            return ShellCommand(_redact_exact_values(text), masked=True, source=text.source)
        if text.forced is None:
            text.forced = redact_approval_display(text.source, force=True, prose=prose, is_command=True)
        return ShellCommand(_redact_exact_values(text.forced), masked=True)
    if not (is_command or isinstance(text, ShellCommand)):
        return sanitize_command_for_display(redact_sensitive_text(str(text or ""), force=force), prose=prose)
    source, masked = str(text or ""), force or _redact_enabled()
    shown = redact_shell_text(source, lambda t: redact_sensitive_text(t, force=force, command=True),
                              lambda t: redact_sensitive_text(t, force=force))
    return ShellCommand(sanitize_command_for_display(shown, prose=prose), masked=masked,
                        source=source if masked and not force else None)
