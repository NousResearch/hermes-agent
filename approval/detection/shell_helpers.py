"""Calls of shell functions and aliases defined in the same command, written out (detection-only).

``f(){ rm "$@"; }; f -rf X`` keeps the verb in the definition and its arguments at the call, so no rule
sees both (#150329). :func:`inline_shell_helpers` puts them together (``{ rm -rf X; }``) and the detector
scans that text in addition to the command. Only what the call would run is added, so a harmless helper
stays quiet. ``${1:+word}``, ``${1:-word}``, both without the colon, and ``${1/text/new}`` with a literal text
are filled in; any other edit counts as the argument itself (``${1%/}`` and ``${1/[a-z]/new}`` as ``$1``). Not
followed: ``shift``, ``set --``, arrays, ``<(...)`` arguments, the splitting of an unquoted ``$1``, a ``$1`` inside
longer quoted text that the body hands to another shell, a program behind ``xargs`` or the like that reads ``$1``
as code, a loop or ``if`` piped into a helper, a redefinition that only some runs or a later loop pass reach, and
helpers from an earlier command or a sourced file.
"""

import bisect
import re
from itertools import chain

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.fetch_exec import heredoc_scan_sources
from approval.detection.parser_budget import ParserBudgetExceeded, _scan_shell, memo, parser_budget
from approval.detection.patterns import (
    _CONTENT_RULE_DESCRIPTIONS, _MALFORMED_EXEC_DESCRIPTION, _PARSER_LIMIT_DESCRIPTION, _SHELL_CARRIER_NAMES,
    _SHELL_NAMES_RE, _SHELL_REDIRECTION_RE, _deobfuscate_shell_word_for_detection, _detect_hardline_command,
    _iter_dangerous_descriptions, _iter_shell_command_starts, _iter_shell_command_word_spans, _read_shell_word,
    _shell_command_segment, _skip_shell_whitespace, _strip_shell_word_syntax,
)

_NAME = r"[^\s(){};&|<>'\"$`\\=#]++"
_HELPER_HINT_RE = re.compile(r"\balias\s|\bfunction\s|\(\s*+\)\s*+[{(]")
# The same before comments and line continuations are taken out.
_RAW_HELPER_HINT_RE = re.compile(r"\balias\s|\bfunction\s|\([\s\\]*+\)")
_FUNCTION_HEAD_RE = re.compile(rf"(?:function\s++({_NAME})(?:\s*+\(\s*+\))?|({_NAME})\s*+\(\s*+\))\s*+([{{(])")
_ALIAS_RE = re.compile(r"alias(?=\s)")
_ALIAS_VALUE_RE = re.compile(rf"({_NAME})=(.*)", re.DOTALL)
_PARAMETER_RE = re.compile(r"\$(?:([@*1-9])|\{([@*]|[1-9]\d{0,3}+(?!\d))"
                           r"(?::([1-9]\d{0,3}+)\}|((?:\$\{[^{}]{0,200}+\}|[^}]){0,200}+)\}))")
_ALTERNATE_RE = re.compile(r"(:?)\+(.*)", re.DOTALL)
_DEFAULT_RE = re.compile(r"(:?)-(.*)", re.DOTALL)
_DEFAULT_HINT_RE = re.compile(r"\$\{[@*\d]++:?-")
# `/text/new` and `//text/new` with a text that is no pattern and holds no quote.
_LITERAL_EDIT_RE = re.compile(r"""/(/?)((?![#%])(?:[^\\/*?\[$`'"]|\\[^'"])++)(?:/(.*))?""", re.DOTALL)
# The `)` after this ends a pattern (`case $1 in -v)`, `;; *)`), not a subshell.
_CASE_PATTERN_RE = re.compile(r"(?:(?:^|[;&|({\n]|\b(?:do|then|else)\s)\s*+case\s[^;\n]{1,100}\sin|;;&?|;&)"
                              r"\s++(?!esac\b)[^();\n]{1,100}\Z")
# Found by its text, also inside quotes (`-m "$(cat <<'EOF' ...)"`): the copy without it is an extra read.
_HEREDOC_RE = re.compile(r"""((?<!<)<<(-)?+[ \t]*+(['"\\]?+)([^\s;&|<>()'"\\]++)[^\n]*+\n)(?:.*\n)*?(?(2)\t*)\4(?=\n|\Z)""")
_SUBSTITUTION_RE = re.compile(r"\$\([^()]*\)")
_PLAIN_WORD_RE = re.compile(r"[\w./:=@%+-]+")
# Programs that read a quoted argument as code, at the call (`run bash -c "..."`, `run su - root -c "..."`)
# or in the body (`db(){ sqlite3 app.db "$1"; }`).
_CODE_CARRIERS = _SHELL_CARRIER_NAMES - {"."} | {
    "su", "runuser", "env", "osascript", "powershell", "pwsh", "cmd", "sqlite3", "ssh", "flock"}
_MAX_NESTED_HELPERS = 3
# Enough for real helpers, and read to the end within the detector's scan budget.
_MAX_WRITTEN_CHARS = 8_192


def _is_case_pattern_end(command: str, pos: int) -> bool:
    return "esac" in command and bool(_CASE_PATTERN_RE.search(command, max(pos - 200, 0), pos))


def _group_end(command: str, start: int) -> int | None:
    """Offset of the brace or parenthesis closing the group whose body begins at *start*."""
    opener, closer, depth = command[start - 1], {"{": "}", "(": ")"}[command[start - 1]], 1
    for kind, i, _, quote in _scan_shell(command, start, subst="uq", brace=True, comments=True):
        if kind == "char" and quote is None and not (command[i] == ")" and _is_case_pattern_end(command, i)):
            depth += (command[i] == opener) - (command[i] == closer)
            if depth == 0:
                return i
    return None


def _scopes(command: str, places: list[int], *, subshells: bool) -> list[tuple[int, int]]:
    """For each of the sorted *places*, the innermost ``$(...)``, backticks or ``<(...)`` around it, with
    *subshells* also ``(...)``: where its text begins, and the offset of its closing delimiter. A command start
    can fall on that delimiter (``$(a;)``) and is still inside."""
    spans: list[tuple[int, int]] = []

    def scan(start: int, end: int) -> None:
        opened: list[int] = []
        resume = 0
        for kind, i, j, quote in _scan_shell(command, start, end, subst="uq", comments=True):
            if i < resume:
                continue
            if kind == "subst":
                inner = i + (1 if command[i] == "`" else 2)
                # The scanner ends `$(f(){ ...; }; f)` at the `)` of `f()`.
                close = _group_end(command, inner) if command[i] == "$" else None
                resume = j if close is None else min(close, end) + 1
                spans.append((inner, resume - 1))
                scan(inner, resume - 1)
            elif kind == "char" and quote is None and command[i] == "(":
                opened.append(i)
            elif kind == "char" and quote is None and command[i] == ")" and opened and not _is_case_pattern_end(command, i):
                opener = opened.pop()
                if subshells or command[max(opener - 1, 0)] in "<>":
                    spans.append((opener + 1, i))

    scan(0, len(command))
    spans.sort(reverse=True)
    around, found = [(0, len(command) + 1)], []
    for place in places:
        while spans and spans[-1][0] <= place:
            around.append(spans.pop())
        while around[-1][1] < place:
            around.pop()
        found.append(around[-1])
    return found


class _Helpers:
    """The functions and aliases *command* defines, and which of them a call at a given place runs."""

    def __init__(self, command: str) -> None:
        self.found: dict[str, list[tuple[int, str, bool]]] = {}  # name -> (position, text, is_function), in order
        self.bodies: list[tuple[int, int]] = []
        for start in sorted(_iter_shell_command_starts(command)):
            if head := _FUNCTION_HEAD_RE.match(command, start):
                end = _group_end(command, head.end())
                if end is not None:
                    if not self.bodies or start > self.bodies[-1][1]:  # the outermost ones, in order
                        self.bodies.append((start, end))
                    self._add(head[1] or head[2], start, command[head.end() - 1:end + 1], True)
            elif alias := _ALIAS_RE.match(command, start):
                pos = alias.end()
                while (word := _read_shell_word(command, pos))[2] and "\n" not in command[pos:word[0]]:
                    pos = word[1]
                    if value := _ALIAS_VALUE_RE.fullmatch(word[2]):
                        self._add(value[1], start, _strip_shell_word_syntax(value[2]), False)
        # Only a name defined more than once makes the place of a call matter. A definition in a substitution
        # or subshell ends with it; one in a function body counts wherever the function is called.
        places = sorted({entry[0] for entries in self.found.values() if len(entries) > 1 for entry in entries})
        self.until = {place: scope[1] for place, scope in zip(places, _scopes(command, places, subshells=True))
                      if not self._in_body(place)}
        self.redefined = sorted({*places, *self.until.values()})

    def _add(self, name: str, start: int, text: str, is_function: bool) -> None:
        self.found.setdefault(name, []).append((start, text, is_function))

    def _in_body(self, pos: int) -> bool:
        before = bisect.bisect_left(self.bodies, (pos,)) - 1
        return before >= 0 and pos < self.bodies[before][1]

    def moment(self, pos: int) -> tuple[int, bool]:
        """When a call at *pos* runs: the last place before it where a definition begins or ends to count, and
        whether later ones can count too because the call stands in a function body."""
        before = bisect.bisect_right(self.redefined, pos)
        return self.redefined[before - 1] if before else -1, bool(self.redefined) and self._in_body(pos)

    def called(self, name: str, moment: tuple[int, bool]) -> list[tuple[int, str, bool]]:
        """The definitions of *name* that a call at *moment* may run."""
        entries, (now, in_body) = self.found[name], moment
        earlier = [entry for entry in entries if entry[0] <= now < self.until.get(entry[0], now + 1)]
        later = [entry for entry in entries if entry[0] > now] if in_body or not earlier else []
        return earlier[-1:] + later or entries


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
    if not re.search(r"['\"]", word):
        return word
    return "".join(word[i:j] if kind == "subst" else re.sub(r"[\s;&|()<>]", ",", word[i:j])
                   for kind, i, j, _ in _scan_shell(word, subst="uq"))


def _is_code_carrier(word: str, after: str) -> bool:
    """Whether *word* names a program that reads code; *after* is the word behind it."""
    # Only the part after a quoted or substituted directory counts: `"/c/Program Files"/Git/bin/bash`.
    word = re.split(r"[\"')`](?=/)", word)[-1]
    if re.search(r"\s", re.sub(r"\\.", "", word)):
        return False  # a message that ends in a path, not a program
    name = _deobfuscate_shell_word_for_detection(word).rsplit("/", 1)[-1].lower()
    # `env printf ...` leaves it to the program it runs; `env -S "..."` and `env "$@"` can hold code.
    return name in _CODE_CARRIERS and (name != "env" or bool(after) and not re.match(r"[\w./~]", after))


def _has_code_carrier(words: list[str]) -> bool:
    after = ""
    for word in reversed(words):
        if _is_code_carrier(word, after):
            return True
        after = word
    return False


def _code_spans(body: str) -> list[tuple[int, int]]:
    """Where *body* names a program that reads its arguments as code, with those arguments."""
    spans = []
    for start, end, word in _iter_shell_command_word_spans(body):
        if _is_code_carrier(word, "-"):
            segment = _shell_command_segment(body, start)
            if _has_code_carrier([word, *_arguments(segment, end - start)]):
                spans.append((start, start + len(segment)))
    return spans


def _chosen(match: re.Match[str], words: list[str]) -> list[str]:
    """The arguments a parameter names, before any edit."""
    name = match[1] or match[2]
    first = int(name if name.isdigit() else match[3] or 1) - 1
    return words[first:first + 1] if name.isdigit() else words[first:]


def _used_default(operand: str, chosen: list[str]) -> str | None:
    """The word of ``${1:-word}`` or ``${1-word}`` where the shell takes it instead of the argument."""
    default = _DEFAULT_RE.fullmatch(operand)
    is_set = default and (any(map(_strip_shell_word_syntax, chosen)) if default[1] else chosen)
    return default[2] if default and not is_set else None


def _is_body_text(match: re.Match[str], words: list[str]) -> bool:
    """Whether a parameter puts text of the body there (``"${1:+word}"``), not words of the call
    (``"${@+"$@"}"``)."""
    operand = match[4] or ""
    alternate = _ALTERNATE_RE.fullmatch(operand)
    text = alternate[2] if alternate else _used_default(operand, _chosen(match, words))
    if text is None:
        return False
    word = _PARAMETER_RE.fullmatch(text.strip('"'))
    return not word or not _expanded(word, words) or _is_body_text(word, words)


def _expanded(match: re.Match[str], words: list[str], in_code: bool = False) -> str | None:
    """The text a parameter stands for in a call with *words*; None for a missing argument."""
    name, operand, chosen = match[1] or match[2], match[4] or "", _chosen(match, words)
    if alternate := _ALTERNATE_RE.fullmatch(operand):
        is_set = any(map(_strip_shell_word_syntax, chosen)) if alternate[1] else chosen
        return _with_arguments(alternate[2], words, words, in_code) if is_set else ""
    if (default := _used_default(operand, chosen)) is not None:
        return _with_arguments(default, words, words, in_code)
    if not chosen and name.isdigit():
        return None
    if edit := _LITERAL_EDIT_RE.fullmatch(operand):
        old, new = re.sub(r"\\(.)", r"\1", edit[2]), _with_arguments(edit[3] or "", words, words, in_code)
        if not in_code:  # text to the shell, where the rules would read an operator
            new = re.sub(r"[;&|()<>\n]", ",", new)
        if sum(word.count(old) for word in chosen) * len(new) <= _MAX_WRITTEN_CHARS:
            chosen = [word.replace(old, new, -1 if edit[1] else 1) for word in chosen]
    return " ".join(chosen)


def _with_arguments(body: str, words: list[str], code_words: list[str], in_code: bool = False) -> str:
    """*body* with ``$1``, ``$@`` ... replaced by *words*, or by *code_words* where a program in
    the body reads them as code. A parameter that fills its quotes (``"$@"``) becomes the words as written; one
    inside a longer quoted text stays quoted text. With *in_code* such a program reads all of *body*. A text
    past the size limit is dropped."""
    parts, size, resume = [], 0, 0
    code = memo(_code_spans, body) if words != code_words or "${" in body else []
    for kind, i, j, quote in _scan_shell(body, subst="uq", comments=True):
        if i < resume:
            continue
        match = _PARAMETER_RE.match(body, i) if kind == "char" and body[i] == "$" and quote != "'" else None
        is_code = match is not None and (in_code or any(a <= i < b for a, b in code))
        chosen = match and _expanded(match, code_words if is_code else words, is_code)
        if kind == "subst":  # quotes start afresh inside `$(...)`
            inner = i + (1 if body[i] == "`" else 2)
            parts.append(body[i:inner] + _with_arguments(body[inner:j - 1], words, code_words) + body[j - 1:j])
        elif match is None or chosen is None:
            parts.append(body[i:j])
        else:
            resume = match.end()
            # A single plain word reads the same without its quotes (`git "${1:-push}"`).
            is_text = _is_body_text(match, words) and not _PLAIN_WORD_RE.fullmatch(chosen)
            if quote and not is_text and parts[-1] == '"' and body.startswith('"', resume):
                parts.pop()
                resume += 1
            elif quote and not (is_text and _SUBSTITUTION_RE.fullmatch(chosen)):
                syntax = r'["\\`]' if is_code and is_text else r'["\\`;&|()<>\n]'
                chosen = re.sub(syntax, "", _strip_shell_word_syntax(chosen))
            parts.append(chosen)
        size += len(parts[-1])
        if size > _MAX_WRITTEN_CHARS:
            return ""
    return "".join(parts)


def _pipeline_starts(command: str, starts: list[int]) -> list[int]:
    """For each command start, where its pipeline begins. The commands of a substitution are apart from those
    around it: ``curl "$(a; b)" | f`` is one pipeline."""
    scopes: dict[tuple[int, int], list[int]] = {}
    for start, scope in zip(starts, _scopes(command, starts, subshells=False)):
        scopes.setdefault(scope, []).append(start)
    begins = {start: begin for inside in scopes.values()
              for start, begin in zip(inside, _scope_pipeline_starts(command, inside))}
    return [begins[start] for start in starts]


def _scope_pipeline_starts(command: str, starts: list[int]) -> list[int]:
    """The same for the *starts* of one scope: a sink rule needs the fetch before ``| f``, also when either
    side is a group (``{ ...; } | f``, ``... | { f; }``)."""
    begins: list[int] = []
    openers: list[tuple[int, int]] = []  # groups whose end is not looked up yet, with their pipeline's begin
    ends: dict[int, int] = {}  # end of a group -> begin of its pipeline
    for start in starts:
        before = start - 1
        while before >= 0 and command[before].isspace():
            before -= 1
        begin, last, operator = start, starts[len(begins) - 1], command[max(before - 1, 0):before + 1]
        # The `&` of `2>&1` and `&>` starts no command of its own.
        redirects = operator in (">&", "<&") or operator != "&&" and command.startswith("&>", before)
        if begins and (redirects or operator == "|&" or operator[-1:] == "|" and operator != "||"):
            for opener, group_begin in openers:
                if (end := _group_end(command, opener + 1)) is not None:
                    ends[end] = group_begin
            openers.clear()
            begin = min(begins[-1], *(ends.get(i, start) for i in range(last, start)))
        elif begins and before == last and command[last] in "{(" and begins[-1] < last:
            begin = begins[-1]  # the first command of a group reads what is piped into the group
        begins.append(begin)
        if command[start] in "{(":
            openers.append((start, begin))
    return begins


def _written_out(source: str, helpers: _Helpers, moment: tuple[int, bool] | None, as_written: bool):
    """Yield ``(line, as_code, moment, is_read)`` per call of a helper in *source*, which runs at *moment* (None:
    the command itself, where each call has its own). *as_code* is the helper's text with the arguments as
    written: a helper it calls may read them as code. In a source that is such text (*as_written*) a message
    would read as commands, so the rules read only the calls that hand an argument to a program that reads code."""
    starts = sorted(_iter_shell_command_starts(source))
    begins = _pipeline_starts(source, starts)
    for start, end, word in _iter_shell_command_word_spans(source):
        name = _deobfuscate_shell_word_for_detection(word)
        if name not in helpers.found or _FUNCTION_HEAD_RE.match(source, start):
            continue
        call = _shell_command_segment(source, start)
        pipeline = "" if as_written else source[begins[bisect.bisect_right(starts, start) - 1]:start]
        code_words = _arguments(call, end - start)
        words = code_words if _has_code_carrier(code_words) else [_as_argument(word) for word in code_words]
        at = moment or helpers.moment(start)
        for _, body, is_function in helpers.called(name, at):
            as_code = text = body if is_function else body + call[end - start:]
            if is_function and (words or _DEFAULT_HINT_RE.search(body)):
                as_code, text = (_with_arguments(body, chosen, code_words) for chosen in (code_words, words))
            elif is_function and "|" not in pipeline:
                continue  # nothing to fill in: the body is read where it stands
            is_read = not as_written or _has_code_carrier(code_words) or any(
                not is_function or _PARAMETER_RE.search(body, *span) for span in _code_spans(body if is_function else text))
            yield pipeline + text, as_code, at, is_read


def _plain_lines(text: str) -> str:
    """*text* without its comments and line continuations, as the shell reads it: a backslash-newline in single
    quotes or in a comment is none."""
    if "\\\n" not in text and "#" not in text:
        return text
    parts = []
    for kind, i, j, _ in _scan_shell(text, subst="uq", comments=True):
        if kind == "subst":
            inner = i + (1 if text[i] == "`" else 2)
            parts.append(text[i:inner] + _plain_lines(text[inner:j - 1]) + text[j - 1:j])
        elif kind != "comment" and (kind != "esc" or text[i + 1] != "\n"):
            parts.append(text[i:j])
    return "".join(parts)


def inline_shell_helpers(command: str) -> list[str]:
    """One text per distinct call in *command* of a function or alias it defines, with the call written out.
    Past the limits the remaining calls stay as the command spells them."""
    command = _plain_lines(expand_ansi_c_quotes(command))
    if not _HELPER_HINT_RE.search(command):
        return []
    helpers = _Helpers(command)
    lines: dict[str, None] = {}
    seen: set[tuple[str, str, tuple[int, bool], bool]] = set()
    room = _MAX_WRITTEN_CHARS
    sources: dict[tuple[tuple[int, bool] | None, bool], list[str]] = {(None, False): [command]}
    for _ in range(_MAX_NESTED_HELPERS if helpers.found else 0):
        written: dict[tuple[tuple[int, bool] | None, bool], list[str]] = {}
        for (moment, as_written), texts in sources.items():
            # An argument as written can leave a quote open, which must not reach into the next text.
            for line, as_code, at, is_read in chain.from_iterable(
                    _written_out(text, helpers, moment, as_written) for text in (texts if as_written else ["\n".join(texts)])):
                if (line, as_code, at, is_read) in seen:
                    continue
                room -= 1 if line in lines else len(line)
                if room < 0:
                    return list(lines)
                seen.add((line, as_code, at, is_read))
                if is_read:
                    lines[line] = None
                    written.setdefault((at, False), []).append(line)
                if not (is_read and line.endswith(as_code)):
                    written.setdefault((at, True), []).append(as_code)
        sources = written
    return list(lines)


def _read(command: str, scan, unread):
    """What *scan* returns under a step budget of its own, *unread* when it cannot finish."""
    try:
        with parser_budget(command):
            return scan()
    except (ParserBudgetExceeded, RecursionError):
        return unread


def _calls_text(command: str) -> str:
    """Every helper call of *command* written out, one per line. An apostrophe in a heredoc body hides the calls
    after it, so the command is read without its bodies first, then with those that a shell may run."""
    sources = heredoc_scan_sources(command, _SHELL_NAMES_RE, floors=False)
    bare = _HEREDOC_RE.sub(r"\1", command) if _RAW_HELPER_HINT_RE.search(command) else command
    # The copy without bodies has a budget of its own, so that it costs the other read nothing.
    lines = _read(command, lambda: inline_shell_helpers(bare), []) if bare not in (command, *sources) else []
    lines += _read(command, lambda: [line for source in sources for line in inline_shell_helpers(source)], [])
    return "\n".join(dict.fromkeys(lines))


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
