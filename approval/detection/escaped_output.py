"""``printf '\\x72…' | sh`` / ``echo -e '\\162…' | sh``: a script spelled in character escapes and piped to a shell.

The decode-and-execute rules in :mod:`approval.detection.patterns` cover base64, xxd, tr and openssl.
Here the printing command does the decoding, and normalization drops the backslashes. So each escape is
swapped for a marker character first, and the marked command is read through the same variants as every
other rule (inert heredoc bodies dropped, line continuations and split words joined).
"""

import re
from collections.abc import Callable, Iterable, Iterator

ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION = "pipe escape-encoded text to shell (possible command obfuscation)"

_MARK = "\ue000"  # private use: no normalization step changes it
_ESCAPE_RE = re.compile(r"\\(?:x([0-9A-Fa-f]{1,2})|u([0-9A-Fa-f]{1,4})|U([0-9A-Fa-f]{1,8})|(0[0-7]{3}|[0-7]{2,3}))")
_PRINT_RE = re.compile(r"(?<![\w-])(?:printf|echo)\b")  # not `find -printf`
# One pipeline stage. Quotes are paired from the printing word on, so an apostrophe in an earlier comment hides nothing.
_STAGE_RE = re.compile(r"(?:[^|;&\n'\"]|'[^']*+'|\"[^\"]*+\"|['\"]|(?<=[<>])&|&(?=>)|(?<=>)\|)*+")
_PIPE_RE = re.compile(r"\|(?!\|)&?\s*+")
# An argument of the shell: a redirect (its fd and direction are named) or a word; `$(…)`, `<(…)` and quotes are whole.
# A `#` word starts a comment.
_NESTED = r"\((?:[^()]|\((?:[^()]|\([^()]*+\))*+\))*+\)"
_WORD = rf"(?:'[^']*+'|\"[^\"]*+\"|`[^`]*+`|[$<>]{_NESTED}|[^\s;&|<>()`'\"])++"
_ARG_RE = re.compile(rf"[^\S\n]*+(?:(?P<fd>[0-9]*+|&)(?P<op><<<|<&|>&|>>|>\||<(?!\()|>(?!\())[^\S\n]*+)?(?P<word>(?!#){_WORD})")
_STDIN_PATHS = frozenset({"0", "/dev/stdin", "/dev/fd/0"})


def _runs_its_stdin(text: str, pos: int) -> bool:
    """Whether the shell whose arguments start at *pos* runs its stdin: `-s`, or no script operand
    (`| bash -e build.sh`) and no other stdin (`| sh < build.sh`). Each argument is read once."""
    value_next = False
    if text[pos:pos + 1] in tuple("'\"`"):  # the quote of `ssh host "… | sh"` ends the command
        return True
    while arg := _ARG_RE.match(text, pos):
        pos, word = arg.end(), arg["word"].strip("'\"")
        if arg["op"]:
            if arg["op"].startswith("<") and arg["fd"] in ("", "0") and word not in _STDIN_PATHS:
                return False
        elif value_next:
            value_next = False
        elif word[:1] not in ("-", "+"):
            return word in _STDIN_PATHS
        elif word.startswith("--"):
            value_next = word in ("--rcfile", "--init-file")
        elif "s" in word:
            return True
        else:
            value_next = word[-1] in "oO"
    return True


def _pipes_marked_text(text: str, shell_re: re.Pattern[str]) -> bool:
    """Whether a pipeline prints marked text into a shell. Each stage is read once: linear."""
    pos = 0
    while printed := _PRINT_RE.search(text, pos):
        pos, marked = printed.start(), False
        while stage := _STAGE_RE.match(text, pos):
            word = _PRINT_RE.search(text, pos, stage.end())
            marked = marked or bool(word and text.find(_MARK, word.end(), stage.end()) >= 0)
            pos = stage.end()
            if (pipe := _PIPE_RE.match(text, pos)) is None:
                break
            pos = pipe.end()
            if marked and (shell := shell_re.match(text, pos)) and _runs_its_stdin(text, shell.end()):
                return True
        pos = max(pos, printed.end())
    return False


def _mark(match: re.Match[str]) -> str:
    """The marker for an escape that spells a space or a visible character; `\\012`, `\\x1b` and other controls stay."""
    digits = match[1] or match[2] or match[3]
    return _MARK if (int(digits, 16) if digits else int(match[4], 8)) >= 32 else match[0]


def escaped_output_findings(
        command: str, variants: Callable[[str], Iterable[str]], shell_re: re.Pattern[str]) -> Iterator[str]:
    # The extra pass over the variants is only for the rare command that prints an escape and has a pipe.
    if "|" not in command or (marked := _ESCAPE_RE.sub(_mark, command)) == command:
        return
    if any(_pipes_marked_text(variant, shell_re) for variant in variants(marked)):
        yield ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION
