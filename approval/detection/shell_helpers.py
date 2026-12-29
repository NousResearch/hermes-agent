"""Calls of shell functions and aliases defined in the same command, written out (detection-only).

``f(){ rm "$@"; }; f -rf X`` keeps the verb in the definition and its arguments at the call, so no rule
sees both (#150329). :func:`inline_shell_helpers` puts them together (``{ rm -rf X; }``) and the detector
scans that text in addition to the command. Only what the call would run is added, so a harmless helper
stays quiet. Not followed: ``shift``, ``set --``, arrays, parameters edited in the body (``${1%/}`` counts as
``$1``), and helpers from an earlier command or a sourced file.
"""

import bisect
import re

from approval.detection.parser_budget import _scan_shell
from approval.detection.patterns import (
    _SHELL_REDIRECTION_RE, _deobfuscate_shell_word_for_detection, _iter_shell_command_starts,
    _iter_shell_command_word_spans, _read_shell_word, _shell_command_segment, _skip_shell_whitespace,
    _strip_shell_word_syntax,
)

_NAME = r"[^\s(){};&|<>'\"$`\\=#]++"
_HELPER_HINT_RE = re.compile(r"\balias\s|\bfunction\s|\(\s*+\)\s*+[{(]")
_FUNCTION_HEAD_RE = re.compile(rf"(?:function\s++({_NAME})(?:\s*+\(\s*+\))?|({_NAME})\s*+\(\s*+\))\s*+([{{(])")
_ALIAS_RE = re.compile(r"alias(?=\s)")
_ALIAS_VALUE_RE = re.compile(rf"({_NAME})=(.*)", re.DOTALL)
_PARAMETER_RE = re.compile(r"\$(?:([@*1-9])|\{([@*]|[1-9]\d*+)(?::([1-9]\d*+)\}|[^}]{0,200}+\}))")
_MAX_NESTED_HELPERS = 3
# Enough for real helpers, and read to the end within the detector's scan budget.
_MAX_WRITTEN_CHARS = 8_192


def _group_end(command: str, start: int) -> int | None:
    """Offset of the brace or parenthesis closing the group whose body begins at *start*."""
    opener, closer, depth = command[start - 1], {"{": "}", "(": ")"}[command[start - 1]], 1
    for kind, i, _, quote in _scan_shell(command, start, subst="uq", brace=True, comments=True):
        if kind == "char" and quote is None:
            depth += (command[i] == opener) - (command[i] == closer)
            if depth == 0:
                return i
    return None


def _definitions(command: str, starts: list[int]) -> dict[str, tuple[str, bool]]:
    """``name -> (text, is_function)`` of each alias and each function that uses its arguments
    (without them the body is literal and is read where it stands)."""
    found = {}
    for start in starts:
        if head := _FUNCTION_HEAD_RE.match(command, start):
            end = _group_end(command, head.end())
            if end is not None and _PARAMETER_RE.search(command, head.end(), end):
                found[head[1] or head[2]] = (command[head.end() - 1:end + 1], True)
        elif alias := _ALIAS_RE.match(command, start):
            pos = alias.end()
            while (word := _read_shell_word(command, pos))[2]:
                pos = word[1]
                if value := _ALIAS_VALUE_RE.fullmatch(word[2]):
                    found[value[1]] = (_strip_shell_word_syntax(value[2]), False)
    return found


def _arguments(call: str, pos: int) -> list[str]:
    """The argument words of *call* after *pos*, as written; redirections are not arguments."""
    words = []
    while True:
        if redirect := _SHELL_REDIRECTION_RE.match(call, _skip_shell_whitespace(call, pos)):
            pos = _read_shell_word(call, redirect.end())[1]
            continue
        _, pos, word = _read_shell_word(call, pos)
        if not word:
            return words
        words.append(word)


def _with_arguments(body: str, words: list[str]) -> str:
    """*body* with ``$1``, ``$@`` ... replaced by *words*. A parameter that fills its quotes (``"$@"``) becomes
    the words as written; one inside a longer quoted text stays quoted text."""
    parts, resume = [], 0
    for kind, i, j, quote in _scan_shell(body):
        if i < resume:
            continue
        match = _PARAMETER_RE.match(body, i) if kind == "char" and body[i] == "$" and quote != "'" else None
        name = (match[1] or match[2] or "") if match else ""
        if match is None or (name.isdigit() and int(name) > len(words)):
            parts.append(body[i:j])
            continue
        chosen = [words[int(name) - 1]] if name.isdigit() else words[int(match[3] or 1) - 1:]
        resume = match.end()
        if quote and parts[-1] == '"' and body.startswith('"', resume):
            parts.pop()
            resume += 1
        elif quote:
            chosen = [re.sub(r'["\\$`]', "", _strip_shell_word_syntax(word)) for word in chosen]
        parts.append(" ".join(chosen))
    return "".join(parts)


def _pipeline_starts(command: str, starts: list[int]) -> list[int]:
    """For each command start, where its pipeline begins: a sink rule needs the fetch before ``| f``."""
    begins: list[int] = []
    for start in starts:
        before = start - 1
        while before >= 0 and command[before].isspace():
            before -= 1
        piped = begins and before > 0 and command[before] == "|" and command[before - 1] != "|"
        begins.append(begins[-1] if piped else start)
    return begins


def _written_out(source: str, helpers: dict[str, tuple[str, bool]]):
    """Yield one line per call of a helper in *source*."""
    starts = sorted(_iter_shell_command_starts(source))
    begins = _pipeline_starts(source, starts)
    for start, end, word in _iter_shell_command_word_spans(source):
        helper = helpers.get(_deobfuscate_shell_word_for_detection(word))
        if helper is None:
            continue
        text, is_function = helper
        call = _shell_command_segment(source, start)
        if not is_function:
            text += call[end - start:]
        elif words := _arguments(call, end - start):
            text = _with_arguments(text, words)
        else:
            continue
        yield source[begins[bisect.bisect_right(starts, start) - 1]:start] + text


def inline_shell_helpers(command: str) -> str:
    """One line per distinct call in *command* of a function or alias it defines, with the call written out;
    empty when there is none. Past the limits the remaining calls stay as the command spells them."""
    if not _HELPER_HINT_RE.search(command):
        return ""
    helpers = _definitions(command, sorted(_iter_shell_command_starts(command)))
    lines: dict[str, None] = {}
    room, source = _MAX_WRITTEN_CHARS, command
    for _ in range(_MAX_NESTED_HELPERS if helpers else 0):
        written = []
        for line in _written_out(source, helpers):
            if line in lines:
                continue
            room -= len(line)
            if room < 0:
                return "\n".join(lines)
            lines[line] = None
            written.append(line)
        source = "\n".join(written)
    return "\n".join(lines)
