"""Calls of shell functions and aliases defined in the same command, written out (detection-only).

``f(){ rm "$@"; }; f -rf X`` keeps the verb in the definition and its arguments at the call, so no rule
sees both (#150329). :func:`inline_shell_helpers` puts them together (``{ rm -rf X; }``) and the detector
scans that text in addition to the command. Only what the call would run is added, so a harmless helper
stays quiet. Not followed: ``shift``, ``set --``, arrays, parameters edited in the body (``${1%/}`` counts as
``$1``), ``<(...)`` arguments, the splitting of an unquoted ``$1``, quoted text that the body hands to
another shell, and helpers from an earlier command or a sourced file.
"""

import bisect
import re

from approval.detection.fetch_exec import heredoc_scan_sources
from approval.detection.parser_budget import ParserBudgetExceeded, _scan_shell, parser_budget
from approval.detection.patterns import (
    _CONTENT_RULE_DESCRIPTIONS, _MALFORMED_EXEC_DESCRIPTION, _PARSER_LIMIT_DESCRIPTION, _SHELL_CARRIER_NAMES,
    _SHELL_NAMES_RE, _SHELL_REDIRECTION_RE, _deobfuscate_shell_word_for_detection, _detect_hardline_command,
    _iter_dangerous_descriptions, _iter_shell_command_starts, _iter_shell_command_word_spans, _read_shell_word,
    _shell_command_segment, _skip_shell_whitespace, _strip_shell_word_syntax,
)

_NAME = r"[^\s(){};&|<>'\"$`\\=#]++"
_HELPER_HINT_RE = re.compile(r"\balias\s|\bfunction\s|\(\s*+\)\s*+[{(]")
_FUNCTION_HEAD_RE = re.compile(rf"(?:function\s++({_NAME})(?:\s*+\(\s*+\))?|({_NAME})\s*+\(\s*+\))\s*+([{{(])")
_ALIAS_RE = re.compile(r"alias(?=\s)")
_ALIAS_VALUE_RE = re.compile(rf"({_NAME})=(.*)", re.DOTALL)
_PARAMETER_RE = re.compile(r"\$(?:([@*1-9])|\{([@*]|[1-9]\d*+)(?::([1-9]\d*+)\}|[^}]{0,200}+\}))")
# Forwarded words that make a quoted argument code: `run bash -c "..."`, `run su - root -c "..."`.
_CODE_CARRIERS = _SHELL_CARRIER_NAMES - {"."} | {"su", "runuser", "env", "osascript", "powershell", "pwsh", "cmd"}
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
    """``name -> (text, is_function)`` of each function and alias."""
    found = {}
    for start in starts:
        if head := _FUNCTION_HEAD_RE.match(command, start):
            end = _group_end(command, head.end())
            if end is not None:
                found[head[1] or head[2]] = (command[head.end() - 1:end + 1], True)
        elif alias := _ALIAS_RE.match(command, start):
            pos = alias.end()
            while (word := _read_shell_word(command, pos))[2] and "\n" not in command[pos:word[0]]:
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


def _as_argument(word: str) -> str:
    """*word* as the call passes it. Text in quotes is one argument: its spaces and ``;`` become commas, or it
    would read as a command where the rules lose track of the quotes (``notify "done; ..."``). Code in ``$(...)``
    still runs and stays."""
    if not re.search(r"['\"]", word) or "$(" in word or "`" in word:
        return word
    return re.sub(r"[\s;&|()<>]", ",", word)


def _with_arguments(body: str, words: list[str]) -> str:
    """*body* with ``$1``, ``$@`` ... replaced by *words*. A parameter that fills its quotes (``"$@"``) becomes
    the words as written; one inside a longer quoted text stays quoted text. A text past the size limit is
    dropped."""
    parts, size, resume = [], 0, 0
    for kind, i, j, quote in _scan_shell(body, subst="uq", comments=True):
        if i < resume:
            continue
        match = _PARAMETER_RE.match(body, i) if kind == "char" and body[i] == "$" and quote != "'" else None
        name = (match[1] or match[2] or "") if match else ""
        if kind == "subst":  # quotes start afresh inside `$(...)`
            inner = i + (1 if body[i] == "`" else 2)
            parts.append(body[i:inner] + _with_arguments(body[inner:j - 1], words) + body[j - 1:j])
        elif match is None or (name.isdigit() and int(name) > len(words)):
            parts.append(body[i:j])
        else:
            chosen = [words[int(name) - 1]] if name.isdigit() else words[int(match[3] or 1) - 1:]
            chosen = " ".join(chosen)
            resume = match.end()
            if quote and parts[-1] == '"' and body.startswith('"', resume):
                parts.pop()
                resume += 1
            elif quote:
                chosen = re.sub(r'["\\`;&|()<>\n]', "", _strip_shell_word_syntax(chosen))
            parts.append(chosen)
        size += len(parts[-1])
        if size > _MAX_WRITTEN_CHARS:
            return ""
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
        pipeline = source[begins[bisect.bisect_right(starts, start) - 1]:start]
        if not is_function:
            text += call[end - start:]
        elif words := _arguments(call, end - start):
            if not any(word.rsplit("/", 1)[-1].lower() in _CODE_CARRIERS for word in words):
                words = [_as_argument(word) for word in words]
            text = _with_arguments(text, words)
        elif "|" not in pipeline:
            continue  # nothing to fill in: the body is read where it stands
        yield pipeline + text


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


def _read(command: str, scan, unread):
    """What *scan* returns under a step budget of its own, *unread* when it cannot finish."""
    try:
        with parser_budget(command):
            return scan()
    except (ParserBudgetExceeded, RecursionError):
        return unread


def _calls_text(command: str) -> str:
    return _read(command, lambda: "\n".join(filter(None, map(
        inline_shell_helpers, heredoc_scan_sources(command, _SHELL_NAMES_RE, floors=False)))), "")


def _first_rule(command: str, scan) -> str | None:
    description = _read(command, scan, None)
    return None if description in (_PARSER_LIMIT_DESCRIPTION, _MALFORMED_EXEC_DESCRIPTION) else description


def helper_calls_finding(command: str) -> str | None:
    """The rule found in the calls of functions and aliases that *command* defines, written out. An extra read
    with budgets of its own: when it cannot finish, the verdict on the command as written stands. A hardline
    rule is a question here, never a refusal: the written-out text is a guess at what the call runs, and a
    wrong refusal could not be approved."""
    # One budget per rule set: the hardline rules can spend theirs on text the ordinary rules read cheaply.
    return (text := _calls_text(command)) and (
        _first_rule(command, lambda: _detect_hardline_command(text)[1])
        or _first_rule(command, lambda: next(_iter_dangerous_descriptions(text), None))) or None


def helper_calls_consent_keys(command: str) -> list[str]:
    """The rules in those calls that a remembered approval of another rule must not cover: a hardline rule and
    every content-level rule."""
    if not (text := _calls_text(command)):
        return []
    hardline = _first_rule(command, lambda: _detect_hardline_command(text)[1])
    content = _read(command, lambda: list(_iter_dangerous_descriptions(text, only=_CONTENT_RULE_DESCRIPTIONS)), [])
    return [hardline, *content] if hardline else content
