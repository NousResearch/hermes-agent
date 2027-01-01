"""``printf '\\x72…' | sh`` / ``echo -e '\\162…' | sh``: a script spelled in character escapes and piped to a shell.

The decode-and-execute rules in :mod:`approval.detection.patterns` cover base64, xxd, tr and openssl.
Here the printing command does the decoding, and normalization drops the backslashes. So each escape is
swapped for a marker character first, and the marked command is read through the same variants as every
other rule (inert heredoc bodies dropped, line continuations and split words joined).
"""

import re
from collections.abc import Callable, Iterable, Iterator

from approval.detection.parser_budget import separate_budget

ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION = "pipe escape-encoded text to shell (possible command obfuscation)"

_MARK = "\ue000"  # private use: no normalization step changes it
# An escape may be spelled over adjacent quotes and line continuations, which the shell joins (`'\x7''4'`, `'\x7'4`).
_JOIN = r"(?:['\"]|\\\n)"
# Outside single quotes the backslash itself is written `\\`, and one before a digit is dropped (`\\x7\4`). Not read:
# a quote right after a single backslash, which is nearly always the quote of `'grep '\''127.0.0.1'`.
_BARE_JOIN = r"(?:['\"]|\\\n|\\(?=[0-9A-Fa-f]))"
_CODE = r"(?:x(?:{0}*+[0-9A-Fa-f]){{1,2}}|u(?:{0}*+[0-9A-Fa-f]){{1,4}}|U(?:{0}*+[0-9A-Fa-f]){{1,8}}" \
        r"|0(?:{0}*+[0-7]){{3}}|[0-7](?:{0}*+[0-7]){{1,2}})"
# `'%s'` with its quotes spelled as escapes (awk's `printf "mv \047%s\047 …"`) is how generated commands quote a name.
# Only a bare name: the path rules would not recognise `\047/etc/%s\047`.
_QUOTED_NAME = r"(?<!\w)(?P<quote>\\{1,2}(?:0?47|x27|0?42|x22))[\w-]*+%s[\w.-]*+(?P=quote)(?!\w)"
_ESCAPE_RE = re.compile(
    rf"{_QUOTED_NAME}|(?<!\\)\\\\{_JOIN}*+{_CODE.format(_BARE_JOIN)}|\\{_CODE.format(_JOIN)}")
_PRINT_RE = re.compile(r"(?<![\w-])(?:printf|echo)\b")  # not `find -printf`
# One piece of a pipeline stage: a quoted string, a word, a redirect's `&` or `|`, or one other character. A printing
# word always starts a piece. No match: the pipeline ends here, or `_PIPE_RE` matches.
_PIECE_RE = re.compile(r"'[^']*+'|\"[^\"]*+\"|[\w-]++|[^\S\n]++|[^|;&\n]|(?<=[<>])&|&(?=>)|(?<=>)\|")
_PIPE_RE = re.compile(r"\|(?!\|)&?\s*+")
# An argument of the shell: a redirect (its fd and direction are named) or a word; `$(…)`, `<(…)` and quotes are whole.
# A `#` word starts a comment.
_NESTED = r"\((?:[^()]|\((?:[^()]|\([^()]*+\))*+\))*+\)"
_WORD = rf"(?:'[^']*+'|\"[^\"]*+\"|`[^`]*+`|[$<>]{_NESTED}|[^\s;&|<>()`'\"])++"
_ARG_RE = re.compile(rf"[^\S\n]*+(?:(?P<fd>[0-9]*+|&)(?P<op><<<|<&|>&|>>|>\||<(?!\()|>(?!\())[^\S\n]*+)?(?P<word>(?!#){_WORD})")
_STDIN_PATHS = frozenset({"0", "/dev/stdin", "/dev/fd/0"})


def _runs_its_stdin(text: str, pos: int) -> bool:
    """Whether the shell whose arguments start at *pos* runs its stdin: `-s`, or no script operand
    (`| bash -e build.sh`) and no other stdin (`| sh < build.sh`). A lone `-n` only checks the syntax; another
    option next to it may undo that. Each argument is read once."""
    value_next, options = False, []
    if text[pos:pos + 1] in tuple("'\"`"):  # the quote of `ssh host "… | sh"` ends the command
        return True
    while arg := _ARG_RE.match(text, pos):
        pos, word = arg.end(), re.sub("['\"]", "", arg["word"])
        if not arg["op"] and word[:1] in ("-", "+"):
            options.append(word)
        if arg["op"]:
            if arg["op"].startswith("<") and arg["fd"] in ("", "0") and word not in _STDIN_PATHS:
                return False
        elif value_next:
            value_next = False
        elif word[:1] not in ("-", "+"):
            return word in _STDIN_PATHS and options != ["-n"]
        elif word.startswith("--"):
            value_next = word in ("--rcfile", "--init-file")
        elif "s" in word:
            return True
        else:
            value_next = word[-1] in "oO"
    return options != ["-n"]


def _pipes_marked_text(text: str, shell_re: re.Pattern[str]) -> bool:
    """Whether a pipeline prints marked text into a shell.

    Every printing word is read as the start of a command, with quotes paired from there on. So a word in a comment
    or in quotes hides no later command, and a script in quotes (`ssh host "printf … | sh"`) is read too. A reading
    that reaches a place an earlier one passed stops there, which keeps the scan linear: the earlier one read the
    same text and more, so it is marked if this one is."""
    seen: set[int] = set()
    for printed in _PRINT_RE.finditer(text):
        pos, marked = printed.start(), False
        while pos not in seen:
            seen.add(pos)
            if piece := _PIECE_RE.match(text, pos):
                pos, marked = piece.end(), marked or _MARK in piece[0]
            elif marked and (pipe := _PIPE_RE.match(text, pos)):
                pos = pipe.end()
                if (shell := shell_re.match(text, pos)) and _runs_its_stdin(text, shell.end()):
                    return True
            else:
                break
    return False


def _mark(match: re.Match[str]) -> str:
    """The marker for an escape that spells a space or a visible character; `\\012`, `\\x1b` and other controls stay.
    Quotes inside the escape are kept, so the text around it still pairs."""
    if match["quote"]:
        return match[0]
    code = re.sub(r"[^0-9A-Za-z]", "", match[0])
    if (int(code[1:], 16) if code[0] in "xuU" else int(code, 8)) < 32:
        return match[0]
    return _MARK + re.sub(r"[^'\"]", "", match[0])


def escaped_output_findings(
        command: str, variants: Callable[[str], Iterable[str]], shell_re: re.Pattern[str]) -> Iterator[str]:
    # The extra pass over the variants is only for the rare command that prints an escape and has a pipe.
    if "|" not in command or (marked := _ESCAPE_RE.sub(_mark, command)) == command:
        return
    # Its work has its own bound: a long script that fits the scan's budget once must not run out of it here.
    with separate_budget(command):
        found = any(_pipes_marked_text(variant, shell_re) for variant in variants(marked))
    if found:
        yield ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION
