"""``printf '\\x72…' | sh`` / ``echo -e '\\162…' | sh``: a script spelled in character escapes and piped to a shell.

The decode-and-execute rules in :mod:`approval.detection.patterns` cover base64, xxd, tr and openssl.
Here the printing command does the decoding, and detection variants drop the backslashes, so this rule
reads the raw command.
"""

import re
from collections.abc import Callable, Iterator

from approval.detection.pipe_launchers import _PIPE_WRAPPERS_RE

ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION = "pipe escape-encoded text to shell (possible command obfuscation)"

_PRINT_RE = re.compile(r"\b(?:printf|echo)\b")
_ESCAPE_RE = re.compile(r"\\(?:[xuU][0-9A-Fa-f]|[0-7]{2})")
# What ends a pipeline, or a pipe inside it. The `&` of `2>&1`, `&>f` and `|&`, and the `|` of `>|`, are neither.
_BOUNDARY_RE = re.compile(r"\|\||&&|[;\n]|(?<![<>&|])&(?!>)|(?P<pipe>(?<!>)\|&?)")


def shell_reads_stdin_re(shell_token_re: str) -> re.Pattern[str]:
    """A pipe into a shell that runs its stdin: no script operand (`| sh build.sh` reads data)."""
    return re.compile(
        rf"\|&?\s*+(?:[({{]\s*+)*+{_PIPE_WRAPPERS_RE}{shell_token_re}['\"]?"
        r"(?=\s*+(?:$|[-;&|)}]|[0-9]*+[<>]|/dev/(?:stdin|fd/0)\b))", re.IGNORECASE)


def _pipes_escaped_text(command: str, masked: str, sink_re: re.Pattern[str]) -> bool:
    """Whether a pipeline prints character escapes into a shell. *masked* is *command* with quoted
    content blanked at the same offsets, so a separator inside quotes splits nothing. Each stage is
    read once: linear."""
    stage, escaped = 0, False
    for boundary in _BOUNDARY_RE.finditer(masked):
        if boundary["pipe"] is None:
            escaped = False
        else:
            printed = _PRINT_RE.search(masked, stage, boundary.start())
            escaped = escaped or bool(printed and _ESCAPE_RE.search(command, printed.end(), boundary.start()))
            if escaped and sink_re.match(command, boundary.start()):
                return True
        stage = boundary.end()
    return False


def escaped_output_findings(command: str, mask_quotes: Callable[[str], str], sink_re: re.Pattern[str]) -> Iterator[str]:
    # The first tests are cheap and let ordinary commands skip the quote-masking pass.
    if ("|" in command and _ESCAPE_RE.search(command) and _PRINT_RE.search(command)
            and _pipes_escaped_text(command, mask_quotes(command), sink_re)):
        yield ESCAPED_OUTPUT_TO_SHELL_DESCRIPTION
