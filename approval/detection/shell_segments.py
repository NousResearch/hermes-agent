"""Where a simple command starts and ends, for the structural scans of the approval detector.

Split out of :mod:`approval.detection.patterns` (size cap); that module imports them back.
"""

import bisect
import os
import re

from approval.detection import parser_budget as _parser_budget
from approval.detection.parser_budget import _scan_shell
from approval.detection.shell_tokens import _shell_tokens_with_spans

_GREP_NAMES = frozenset({"grep", "egrep", "fgrep"})
_UNSCANNABLE_RE = re.compile(r"""(?<!<)<<(?!<)|\$'|(?<![\w$-])case(?![\w-])|\\#""")
# What can make the quote-context read differ from the flat one (or launches a command only it sees).
_SECOND_READ_RE = re.compile(r"""\$\(|[`<>]|x[\\\n'"]*a[\\\n'"]*r[\\\n'"]*g[\\\n'"]*s""")
_ONE_STRING_RE = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*\"""")
# Text of a word that cannot start a command: escapes, single quotes, double quotes without one inside.
_INERT_TEXT_RE = re.compile(r"""\\.|'[^']*'|"(?:\\.|(?!\$\()[^"\\`])*\"""")


def _iter_top_level_shell_segments(command: str):
    """Yield top-level command segments in one left-to-right pass."""
    start = 0
    for kind, i, j, quote in _scan_shell(command, comments=True):
        if kind == "comment" or (kind == "char" and quote is None and command[i] in ";&|\n"):
            if start < i:
                yield command[start:i]
            start = j
    if start < len(command):
        yield command[start:]


def _is_redirection_operator_char(command: str, i: int, redirect_end: int) -> bool:
    """Whether the unquoted ``&``/``|`` at *i* is part of a redirection (``2>&1``, ``<&3``, ``&>f``,
    ``>|f``), not a separator. *redirect_end* is the offset after the last unquoted, unescaped
    ``<``/``>`` (a quoted or escaped one is a literal)."""
    if command[i] == "&":
        return redirect_end == i or command.startswith(">", i + 1)
    return command[i] == "|" and redirect_end == i and command[i - 1] == ">"


def _split_top_level(command: str, subst: str) -> tuple[list[str], bool]:
    """Split *command* at unquoted separators -> ``(segments, closed)``; *closed* says the final
    quote state is balanced."""
    segments: list[str] = []
    start, state, redirect_end = 0, None, -1
    for kind, i, j, quote in _scan_shell(command, subst=subst, comments=True):
        state = (None if quote else command[i]) if kind == "quote" else quote
        unquoted = kind == "char" and quote is None
        separator = (unquoted and command[i] in ";&|\n"
                     and not _is_redirection_operator_char(command, i, redirect_end))
        redirect_end = j if unquoted and command[i] in "<>" else -1
        if kind == "comment" or separator:
            if start < i:
                segments.append(command[start:i])
            start = j
    if start < len(command):
        segments.append(command[start:])
    return segments, state is None


# What the scanners' substitution matcher can misread: a `)` it takes for the closer (`case` pattern,
# comment, heredoc body, `$((`, `${x:-)}`, `$'...'`) or quoting it does not nest.
_UNPLAIN_RE = re.compile(r"""#|<<(?!<)|\$'|\$\(\(|\$\{(?![A-Za-z_0-9@*?]+\})|(?<![\w$-])case(?![\w-])""")


def _plain_substitution_end(command: str, pos: int, closer: str) -> int | None:
    """Offset after the *closer* of the substitution body starting at *pos*, reading nested quotes and
    substitutions the way the shell does; None when the body holds anything this cannot vouch for."""
    quote, depth = None, 0
    while pos < len(command):
        char = command[pos]
        if quote == "'":
            quote = None if char == "'" else quote
        elif char == "\\":
            # Detection normalization strips escapes, turning these into real quotes and parentheses.
            if closer == "`" or command.startswith(("(", ")", "'", '"', "`", "$"), pos + 1):
                return None
            pos += 1
        elif char == closer == "`" and quote is None:
            return pos + 1
        elif _UNPLAIN_RE.match(command, pos) and (quote is None or char == "$"):
            return None
        elif char == "`" or command.startswith("$(", pos):
            if closer == "`" and char == "`":
                return None
            opener = 1 if char == "`" else 2
            end = _plain_substitution_end(command, pos + opener, "`" if opener == 1 else ")")
            if end is None:
                return None
            pos = end
            continue
        elif char == quote:
            quote = None
        elif quote is None and char in "'\"":
            quote = char
        elif quote is None and char == "(":
            depth += 1
        elif quote is None and char == ")":
            if depth == 0:
                return pos + 1 if closer == ")" else None
            depth -= 1
        pos += 1
    return None


def _substitutions_are_plain(command: str) -> bool:
    """Whether every ``$(...)`` / backtick span ends where the scanners think it does."""
    _parser_budget.charge(len(command))
    for kind, i, j, _ in _scan_shell(command, subst="uq", comments=True):
        if kind == "subst":
            backtick = command[i] == "`"
            if _plain_substitution_end(command, i + (1 if backtick else 2), "`" if backtick else ")") != j:
                return False
        elif kind == "char" and command[i] in "$`" and (command[i] == "`" or command.startswith("$(", i)):
            return False  # an opener the matcher could not close
    return True


def _iter_quote_context_segments(command: str):
    """Yield top-level command segments, a quoted substitution being a quote context of its own."""
    # A "$(...)" or backtick span inside double quotes starts a fresh quote context, so it stays in
    # one piece: `echo "$(grep -c "a|b" f)"` must not be cut at the pattern's `|`, which left grep
    # with an unterminated quote and an unconditional "malformed payload" block.
    segments, closed = _split_top_level(command, "q")
    if not (closed and _substitutions_are_plain(command)):
        # A quote left open after skipping a substitution, or a substitution whose end is in doubt,
        # gives the fresh-context reading no authority: read the quotes flat, which keeps failing closed.
        segments, _ = _split_top_level(command, "")
    yield from segments


def _fd_prefix_start(segment: str, i: int) -> int:
    """Where the redirection at *i* starts: its ``2`` / ``{name}`` prefix when that is a word of its
    own, else *i*. Walks back over the prefix only, so a long run of operators stays linear."""
    start = i
    if i and segment[i - 1] == "}":
        start = i - 1
        while start and (segment[start - 1].isalnum() or segment[start - 1] == "_"):
            start -= 1
        if not start or segment[start - 1] != "{":
            return i
        start -= 1
    else:
        while start and segment[start - 1].isdigit():
            start -= 1
    return start if not start or segment[start - 1] in " \t" else i


def _blank_shell_redirections(segment: str) -> str:
    """*segment* (one command) with each redirection (fd prefix, operator and target) blanked: the
    shell removes them wherever they sit, so they are not in the program's argv and cannot end its
    option parsing (``bash 2>/dev/null -c ...``)."""
    spans: list[tuple[int, int]] = []
    operator_at = target_at = None  # start of the redirection being read; start of its target word
    redirect_end = -1
    for kind, i, j, quote in _scan_shell(segment, subst="uq", brace=True, comments=True):
        unquoted = kind == "char" and quote is None
        char = segment[i] if unquoted else ""
        if operator_at is not None:
            # Still in the operator: `>>`, `<<<`, `<<-`, `>&`, `<>`, `>|`.
            if target_at is None and i == redirect_end and char and (
                    char in "<>&|" or (char == "-" and segment[operator_at:i].endswith("<<"))):
                redirect_end = j
                continue
            if target_at is None:
                if char.isspace():
                    continue
                target_at = i
            if not (char and (char.isspace() or char in "<>&|()")):
                continue
            spans.append((operator_at, i))
            operator_at = target_at = None
        if char and (char in "<>" or (char == "&" and segment.startswith(">", j))):
            if segment.startswith("(", j):
                continue  # `<(...)` / `>(...)` is an argument (process substitution)
            operator_at, redirect_end = _fd_prefix_start(segment, i), j
    if operator_at is not None:
        spans.append((operator_at, len(segment)))
    parts, previous = [], 0
    for start, end in spans:
        parts.append(segment[previous:start])
        previous = end
    return " ".join([*parts, segment[previous:]])


def _shell_command_segment(command: str, start: int) -> str:
    """Bound a candidate to its command, preserving quoted argument bytes. The ``&``/``|`` of a
    redirection is part of the command, not a separator."""
    end = len(command)
    redirect_end = -1
    for kind, i, j, quote in _scan_shell(command, start, subst="uq", brace=True, comments=True):
        unquoted = kind == "char" and quote is None
        if unquoted and command[i] in "&|" and _is_redirection_operator_char(command, i, redirect_end):
            continue
        redirect_end = j if unquoted and command[i] in "<>" else -1
        if kind == "comment" or (unquoted and command[i] in ";&|\n)`"):
            end = i
            break
    return command[start:end].strip()


def _detection_reads(command: str) -> tuple[str, ...]:
    """The texts every scanner reads: the command, and its copy with data grep words blanked. The
    copy only ADDS a read, so a mistake in making it cannot hide anything from a scanner."""
    return tuple(dict.fromkeys((command, _neutralize_grep_separators(command))))


def _neutralize_grep_separators(command: str) -> str:
    """*command* with each quoted word holding ``;`` ``&`` ``|`` of a ``grep`` in a double-quoted
    substitution overwritten by ``_`` (same length, no quotes).

    The flat scanners read ``"$(grep "a|b" f)"`` with the quote parity inverted: they call the grep
    word unterminated (an unconditional refusal) and cannot see the commands beside it. In this copy
    the line reads as if the word were ``a_b``. Unbalanced quotes, a substitution whose end is
    unclear or a word that can expand a command leave it alone. So does everything from a word that
    opens one (``<(``, ``>(``, ``$(``, a backtick): what follows may be that command's program."""
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans,
    )

    if "grep" not in command or '"' not in command or ("$(" not in command and "`" not in command):
        return command
    # What _scan_shell or the scanners (``\#`` reads as a comment to them) misread: leave the line alone.
    if _UNSCANNABLE_RE.search(command):
        return command
    segments, closed = _split_top_level(command, "q")
    if not (closed and _substitutions_are_plain(command)):
        return command
    quoted = [(i, j) for kind, i, j, _ in _scan_shell(command, subst="q", comments=True) if kind == "subst"]
    if not quoted:
        return command
    starts = [i for i, _ in quoted]
    chars, offset = list(command), 0
    for segment in segments:
        segment_at = command.find(segment, offset)
        offset = segment_at + len(segment)
        for start, _, word in _iter_shell_command_word_spans(segment):
            if os.path.basename(_deobfuscate_shell_word_for_detection(word)).lower() not in _GREP_NAMES:
                continue
            for index, (_, begin, end, _) in enumerate(_shell_tokens_with_spans(segment, start) or []):
                raw, at = segment[begin:end], segment_at + begin
                rest = _INERT_TEXT_RE.sub("", raw)
                if "(" in rest or "`" in rest:
                    break
                k = bisect.bisect_right(starts, at) - 1
                if not index or k < 0 or at >= quoted[k][1] or not _ONE_STRING_RE.fullmatch(raw):
                    continue
                # A word that could expand a command stays visible, in either quoting.
                if not any(c in raw for c in ";&|") or any(c in raw for c in ("`", "$(", "${", "\n")):
                    continue
                chars[at:at + len(raw)] = "_" * len(raw)
    return "".join(chars)
