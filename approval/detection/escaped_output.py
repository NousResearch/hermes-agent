"""``printf '\\x72…' | sh`` / ``echo -e '\\162…' | sh``: a script spelled in character escapes and piped to a shell.

The decode-and-execute rules in :mod:`approval.detection.patterns` cover base64, xxd, tr and openssl.
Here the printing command does the decoding, and normalization drops the backslashes. So each escape is
swapped for a marker character first, and the marked command is read through the same variants as every
other rule (inert heredoc bodies dropped, grep patterns masked, split words joined).
"""

import re
from collections.abc import Callable, Iterable, Iterator

from approval.detection.pipe_launchers import _PIPE_WRAPPERS_RE

ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION = "pipe escape-encoded text to shell (possible command obfuscation)"

_MARK = "\ue000"  # private use: no normalization step changes it
_ESCAPE_RE = re.compile(r"\\(?:[xuU]([0-9A-Fa-f]{1,8})|(0[0-7]{3}|[0-7]{2,3}))")
_PRINT_RE = re.compile(r"(?<![\w-])(?:printf|echo)\b")  # not `find -printf`
_H = r"[^\S\n]"  # a line continuation is already joined in the variants
# One pipeline stage. Quotes are paired from the printing word on, so an apostrophe in an earlier comment hides nothing.
_STAGE_RE = re.compile(r"(?:[^|;&\n'\"]|'[^']*+'|\"[^\"]*+\"|['\"]|(?<=[<>])&|&(?=>)|(?<=>)\|)*+")
_PIPE_RE = re.compile(r"\|(?!\|)&?\s*+")


def shell_reads_stdin_re(shell_token_re: str) -> re.Pattern[str]:
    """What follows a pipe into a shell that runs its stdin: `-s`, or no script operand after its options
    and output redirects (`| bash -e build.sh` and `| sh < build.sh` do not run the piped text)."""
    option = rf"{_H}++(?:(?-i:[-+][a-zA-Z]*[oO]){_H}++\w++|--(?:rcfile|init-file){_H}++[^\s;&|]++|[-+][^\s;&|<>)`'\"]*+)"
    redirect = rf"{_H}*+(?:[0-9]*+>>?|&>>?){_H}*+(?:&[0-9-]|[^\s;&|<>()`]++)"
    return re.compile(
        rf"(?:[({{]\s*+)*+{_PIPE_WRAPPERS_RE}{shell_token_re}['\"]?"
        rf"(?:(?:{option}|{redirect})*?{_H}++(?-i:-[a-zA-Z]*s)[a-zA-Z]*+(?![\w-])"
        rf"|(?:{option}|{redirect})*+{_H}*+(?:$|[;&|)}}\n`'\"#]|/dev/(?:stdin|fd/0)\b))", re.IGNORECASE)


def _mark(match: re.Match[str]) -> str:
    """The marker for an escape that spells a visible character; `\\012`, `\\x1b` and other controls stay."""
    code = int(match[1], 16) if match[1] else int(match[2], 8)
    return _MARK if code > 32 else match[0]


def _pipes_marked_text(text: str, sink_re: re.Pattern[str]) -> bool:
    """Whether a pipeline prints marked text into a shell. Each stage is read once: linear."""
    pos = 0
    while printed := _PRINT_RE.search(text, pos):
        pos, marked = printed.start(), False
        while True:
            stage = _STAGE_RE.match(text, pos)
            assert stage is not None  # it matches the empty string
            word = _PRINT_RE.search(text, pos, stage.end())
            marked = marked or bool(word and text.find(_MARK, word.end(), stage.end()) >= 0)
            pos = stage.end()
            if (pipe := _PIPE_RE.match(text, pos)) is None:
                break
            pos = pipe.end()
            if marked and sink_re.match(text, pos):
                return True
        pos = max(pos, printed.end())
    return False


def escaped_output_findings(
        command: str, variants: Callable[[str], Iterable[str]], sink_re: re.Pattern[str]) -> Iterator[str]:
    # The extra pass over the variants is only for the rare command that prints an escape and has a pipe.
    if "|" not in command or (marked := _ESCAPE_RE.sub(_mark, command)) == command:
        return
    if any(_pipes_marked_text(variant, sink_re) for variant in variants(marked)):
        yield ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION
