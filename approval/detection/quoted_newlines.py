"""Quote-aware newline masking for :mod:`approval.detection.patterns` (detection-only, no approval state)."""

import re
from bisect import bisect_left
from collections.abc import Iterable, Iterator

from approval.detection.ansi_c import _is_shell_comment_start
from approval.detection.parser_budget import _scan_shell


def _mask_quoted_newlines(command: str) -> str:
    """Replace raw newlines inside single/double quotes with a space (detection-only).
    A quoted newline is DATA to the shell, yet the flat ``_CMDPOS`` class treats every raw ``\\n``
    as a command start, so multi-line quoted arguments (commit messages, heredoc text) tripped the
    hardline blocklist when a data line began with e.g. ``sudo reboot``. Quote tracking mirrors
    ``_iter_shell_command_starts``. Unquoted newlines pass through and ``_mark_command_starts``
    still re-inserts newlines at genuine starts; an unclosed quote absorbs following newlines
    exactly as the shell would, so masking them cannot hide a runnable command."""
    if "\n" not in command and "\r" not in command:
        return command
    return _mask_quoted_newlines_span(command, 0, len(command))


def _mask_quoted_newlines_span(command: str, start: int, end: int) -> str:
    """``_mask_quoted_newlines`` over ``command[start:end]``. A ``$(...)`` / backtick substitution
    inside double quotes is EXECUTABLE, not data: its body is re-scanned with a fresh quote state so a
    newline that separates commands inside it survives as a command boundary. Masking it as quoted
    data turned ``"$(grep x f\nreboot)"`` into ``... f reboot)``, which no later stage can tell from an
    operand; the pre-fix scanner only caught it by refusing the whole command as malformed."""
    out: list[str] = []
    for kind, i, j, quote in _scan_shell(command, start, end, subst="q", comments=True):
        if kind == "subst":
            # j is the index just past the closer; keep the opener and closer, recurse into the body.
            body_start = i + (2 if command.startswith("$(", i) else 1)
            body_end = j - 1
            out.append(command[i:body_start])
            out.append(_mask_quoted_newlines_span(command, body_start, body_end))
            out.append(command[body_end:j])
        elif quote and kind == "char" and command[i] in "\r\n":  # a CR too: PowerShell rules treat it as a break
            out.append(" ")
        else:
            out.append(command[i:j])
    return "".join(out)


def with_plain_redirects(sources: Iterable[str]) -> Iterator[str]:
    """Each command, then its copy with ``>|`` spelled ``>`` when that differs, so a clobbering write
    goes through every pass a plain one does. The copy is scanned in addition, never instead."""
    for source in sources:
        yield source
        plain = _clobber_as_plain_redirect(source)
        if plain != source:
            yield plain


_CLOBBER_RE = re.compile(r">(?:\\\n)*\|")


def _clobber_as_plain_redirect(command: str) -> str:
    """Spell bash's noclobber-overriding ``>|`` as ``>``, the form every redirect rule anchors on.
    Only an operator the shell would act on: quoted text, comments, an escaped ``\\>`` and a literal
    heredoc body stay as they are. A backslash-newline between ``>`` and ``|`` is no separator to bash."""
    from approval.detection.wrappers import literal_heredoc_bodies

    if not _CLOBBER_RE.search(command):
        return command
    # A quote in a heredoc body (`don't`) is not shell syntax for the lines after it, so the command
    # is scanned with its bodies blanked and each body on its own.
    bars, kept, cursor = [], [], 0
    for start, end in _heredoc_bodies(command):
        bars += _clobber_bars(command, start, end)
        kept += [command[cursor:start], " " * (end - start)]
        cursor = end
    outside = "".join(kept) + command[cursor:]
    bars = sorted(bars + _clobber_bars(outside, 0, len(outside)))
    literal = literal_heredoc_bodies(command) if bars else []
    pieces, cursor = [], 0
    for at in bars:
        if not any(start <= at < end for start, end in literal):
            pieces.append(command[cursor:at])
            cursor = at + 1
    return "".join(pieces) + command[cursor:]


_HEREDOC_OPENER_RE = re.compile(r"(?<!<)<<(-?)[ \t]*(?:\\?([\w.!-]++)(?![]}])|'([^'\n]+)'|\"([^\"\n]+)\")")


def _heredoc_bodies(command: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each heredoc body that has its terminator line, wherever the opener stands:
    ``"$(cat <<'EOF'`` too, which a quote-aware scan cannot reach past a body holding a quote."""
    if "<<" not in command:
        return []
    starts = _line_starts(command)
    bodies: list[tuple[int, int]] = []
    header_end = resume = -1
    for opener in _HEREDOC_OPENER_RE.finditer(command):
        if opener.start() > header_end:
            if opener.start() < resume:
                continue  # inside an earlier body: text, not a redirection
            header_end = command.find("\n", opener.end())
            if header_end < 0:
                break
            resume = header_end + 1
        if (end := _heredoc_end(starts, opener, resume)) is not None:
            bodies.append((resume, end))
            resume = end + 1
    return bodies


def _line_starts(command: str) -> dict[str, list[int]]:
    """Where each line of *command* starts, by its text; a tab-indented one also under one tab, for ``<<-``."""
    starts: dict[str, list[int]] = {}
    at = 0
    for line in command.split("\n"):
        starts.setdefault(line, []).append(at)
        if line.startswith("\t"):
            starts.setdefault("\t" + line.lstrip("\t"), []).append(at)
        at += len(line) + 1
    return starts


def _heredoc_end(starts: dict[str, list[int]], opener: re.Match, body: int) -> int | None:
    """Where the terminator line of *opener*'s heredoc, whose body starts at *body*, begins."""
    word = opener[2] or opener[3] or opener[4]
    closers = [starts.get(word, [])] + ([starts.get("\t" + word, [])] if opener[1] else [])
    return min((c[k] for c in closers if (k := bisect_left(c, body)) < len(c)), default=None)


# `$$` is the shell's pid, so a brace or quote after it opens no expansion. `${ cmd; }` runs its text as commands.
_CODE_TOKEN_RE = re.compile(
    _HEREDOC_OPENER_RE.pattern
    + r"""|\\[\s\S]|\$\$|\$'(?:\\[\s\S]|[^'\\])*+'|\$?\(\(?|\$\{(?![\s|])|\$\[|(?<=\w)\[(?=[^\n]{0,200}\])|[]})'"`#\n]"""
)
# What can be open: a string, commands in parentheses, arithmetic, `${...}` outside and inside a string, and
# `$[...]` or the subscript of `a[...]`. In all but the two in parentheses, `#`, `(` and `<<` are plain text.
_CLOSER = {'"': '"', "(": ")", "+": ")", "{": "}", '"{': "}", "[": "]"}
_PLAIN_INSIDE = frozenset({'"', "{", '"{', "["})
# `a[` opens a subscript only where a command can start; in `echo a["k]=v"` the bracket is plain text.
# One with no `]` on its line, as in the `case` pattern `item[*)`, opens nothing.
_COMMAND_NAME_RE = re.compile(
    r"(?:\A|(?<!\\)[\n;&|]|(?<![\\=])\(|(?<![^\s;&|(])(?:[{!]|do|then|else|elif|if|while|until|time)[ \t])[ \t]*[A-Za-z_]\w*\Z"
)


def _is_plain_bracket(command: str, at: int, top: str) -> bool:
    """Whether the ``[`` at *at* opens nothing. Inside ``$[...]`` or a subscript every one has its own ``]``."""
    return top != "[" and not _COMMAND_NAME_RE.search(command, max(0, at - 200), at)


def _opened_by(token: str, top: str) -> list[str]:
    """What *token* opens inside *top*, the innermost open construct; nothing when it is plain text there."""
    if token == '"':
        return ['"']
    if token == "${":
        return ['"{' if top in ('"', '"{') else "{"]
    if token.endswith("["):
        return [] if top in _PLAIN_INSIDE - {"["} else ["["]  # `${s#a[}` ends at its brace
    if not token.endswith("(") or (token[0] == "(" and top in _PLAIN_INSIDE):
        return []
    return ["+", "+"] if token.endswith("((") else ["+" if top == "+" and token == "(" else "("]


def heredoc_bodies_in_code(command: str, *, bash: bool) -> list[tuple[int, int]]:
    """The :func:`_heredoc_bodies` whose ``<<`` the shell acts on: not one in quotes, a comment or ``${...}``, an
    escaped one or the shift of ``$((1<<n))``. Dropping the lines after those would cut quoted text open. The walk
    skips each body it finds, so a quote in one does not change how the rest is read. The ``'`` of
    ``"${v:-it's}"`` opens a string in *bash* and is an apostrophe in sh and zsh."""
    if "<<" not in command:
        return []
    starts = _line_starts(command)
    bodies: list[tuple[int, int]] = []
    pending: list[re.Match] = []
    inside: list[str] = []  # what is open, innermost last: a backtick or a key of _CLOSER
    backtick = -1  # where in *inside* the open backtick is
    pos = 0
    while token := _CODE_TOKEN_RE.search(command, pos):
        at, pos, text = token.start(), token.end(), token[0]
        top = inside[-1] if inside else ""
        # `$'it\'s'` ends at its last quote
        if text[0] == "\\" or text == "$$" or (text.startswith("$'") and top != '"'):
            continue
        if text == "[" and _is_plain_bracket(command, at, top):
            continue
        if text == "`" and backtick >= 0:
            del inside[backtick:]
            backtick = -1
        elif text == "`":
            backtick = len(inside)
            inside.append(text)
        elif text == _CLOSER.get(top):
            inside.pop()
        elif opened := _opened_by(text, top):
            inside += opened
        elif text == "'" and top != '"' and (bash or top != '"{'):
            pos = command.find("'", pos) + 1 or len(command)
        elif top in _PLAIN_INSIDE:
            pos = at + 1
        elif text == "#":
            if _is_shell_comment_start(command, at):
                comment = re.compile(r"[^\n`]*" if backtick >= 0 else r"[^\n]*").match(command, at)
                pos = comment.end() if comment else pos
        elif text == "\n":
            for opener in pending:
                if (end := _heredoc_end(starts, opener, pos)) is not None:
                    bodies.append((pos, end))
                    pos = command.find("\n", end) + 1 or len(command)
            pending = []
        elif text.startswith("<<") and top != "+":
            pending.append(token)
    return bodies


def _clobber_bars(command: str, start: int, end: int) -> list[int]:
    """Offsets of each ``|`` that belongs to a ``>|`` operator in ``command[start:end]``."""
    bars: list[int] = []
    after_redirect = False
    for kind, i, j, quote in _scan_shell(command, start, end, subst="q", comments=True):
        if kind == "subst":  # runs even inside double quotes, with its own quote state
            bars += _clobber_bars(command, i + (2 if command.startswith("$(", i) else 1), j - 1)
        elif after_redirect and kind == "esc" and command[i:j] == "\\\n":
            continue
        elif after_redirect and kind == "char" and quote is None and command[i] == "|":
            bars.append(i)
        after_redirect = kind == "char" and quote is None and command[i] == ">"
    return bars
