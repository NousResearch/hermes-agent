"""Which files a shell command prints: the operands of its file readers (moved from agent.redact).

Terminal redaction asks two things of them: is one a secret-bearing file (agent.redact decides, per operand),
and does the command print a file at all, in which case its lines are that file's text and not a program's output.
"""

from __future__ import annotations

import re

from agent.redact_command_segments import _command_segments

# Commands that read file contents to stdout, plus the filter readers (``grep``/``awk``/``sed``)
# the model reaches for on config files. A secret-bearing target (``.env`` per AGENTS.md,
# a shell rc/profile, Hermes' own ``config.yaml`` where ``hermes mcp add --env`` writes
# tokens) is a credential dump, so the ENV/YAML assignment pass must run. Arbitrary
# ``config.yaml`` / source files stay on the code_file path (``MAX_TOKENS: 100``).
_FILE_READ_COMMANDS = frozenset({
    "cat", "head", "tail", "type", "bat", "less", "more", "nl",
    "zcat", "tac", "view", "batcat", "grep", "awk", "sed", "get-content", "gc",
})
# PowerShell binds a parameter value with a colon: ``Get-Content -Path:~\_netrc`` (also via the
# ``cat``/``type``/``gc`` aliases). Not applied to the pattern-first filters, whose positional count matters.
_PS_COLON_PARAM_RE = re.compile(r"-[A-Za-z]+:(.+)")
# Filter readers take a PATTERN/program as their first positional; only the operands after
# it are files, so ``grep .bashrc app.py`` must not gate on the pattern.
_PATTERN_FIRST_COMMANDS = frozenset({"grep", "awk", "sed"})
_OUTPUT_OR_HEREDOC_RE = re.compile(r"\d*(?:>|<<)")


def file_read_operands(command: str | None) -> list[list[str]]:
    """The file operands of each reader segment in ``command``, one list per reader, in order."""
    if not command or not isinstance(command, str):
        return []
    readers = []
    for seg in _command_segments(command):
        tokens = seg.split()  # not shlex: it mangles Windows paths (``C:\Users\...\.env``)
        if not tokens:
            continue
        reader = tokens[0].rsplit("/", 1)[-1].lower()
        if reader not in _FILE_READ_COMMANDS:
            continue
        positional = [
            arg if not arg.startswith("-") else m.group(1)
            for arg in tokens[1:]
            if not arg.startswith("-")
            or (reader not in _PATTERN_FIRST_COMMANDS and (m := _PS_COLON_PARAM_RE.fullmatch(arg)))
        ]
        readers.append(positional[1:] if reader in _PATTERN_FIRST_COMMANDS else positional)
    return readers


def prints_a_file(command: str | None) -> bool:
    """True when a reader in ``command`` names a file to print. A reader that only filters a pipe
    (``env | grep KEY``) names none, and one whose first operand is a redirection or a here-document
    (``cat > app.py <<EOF``) writes or echoes its input, so what follows it is not known to be a file."""
    return any(operands and not _OUTPUT_OR_HEREDOC_RE.match(operands[0]) for operands in file_read_operands(command))
