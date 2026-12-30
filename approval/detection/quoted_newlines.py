"""Quote-aware newline masking for :mod:`approval.detection.patterns` (detection-only, no approval state)."""

import re
from bisect import bisect_left
from collections.abc import Iterable, Iterator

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


# A `#` that starts a word only once its line is joined: the scanner would not take it for a comment.
# A match starts at the first pair of a run, which keeps long runs linear.
_JOINED_COMMENT_RE = re.compile(r"(?<![^\s;&|()<>])(?<!(?<!\\)\\\n)(?:\\\n)+(?=#)")


def join_continued_lines(command: str) -> str:
    """Join lines at a backslash-newline only where the shell does: not in single quotes, after a comment or after an
    escaped backslash. A CR before the newline counts as part of it."""
    command = _JOINED_COMMENT_RE.sub("", command.replace("\\\r\n", "\\\n"))
    return _join_continued_lines_span(command, 0, len(command)) if "\\\n" in command else command


def _join_continued_lines_span(command: str, start: int, end: int) -> str:
    out: list[str] = []
    for kind, i, j, _ in _scan_shell(command, start, end, subst="q", comments=True):
        if kind == "subst":  # runs even inside double quotes, with its own quote state
            body = i + (2 if command.startswith("$(", i) else 1)
            out += [command[i:body], _join_continued_lines_span(command, body, j - 1), command[j - 1:j]]
        elif command[i:j] != "\\\n":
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


_HEREDOC_OPENER_RE = re.compile(r"(?<!<)<<(-?)[ \t]*(?:\\?([\w.-]+)|'([^'\n]+)'|\"([^\"\n]+)\")")


def _heredoc_bodies(command: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each heredoc body that has its terminator line, wherever the opener stands:
    ``"$(cat <<'EOF'`` too, which a quote-aware scan cannot reach past a body holding a quote."""
    if "<<" not in command:
        return []
    starts: dict[str, list[int]] = {}
    at = 0
    for line in command.split("\n"):
        starts.setdefault(line, []).append(at)
        if line.startswith("\t"):
            starts.setdefault("\t" + line.lstrip("\t"), []).append(at)
        at += len(line) + 1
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
        word = opener[2] or opener[3] or opener[4]
        closers = [starts.get(word, [])] + ([starts.get("\t" + word, [])] if opener[1] else [])
        found = [c[k] for c in closers if (k := bisect_left(c, resume)) < len(c)]
        if found:
            bodies.append((resume, min(found)))
            resume = min(found) + 1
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
