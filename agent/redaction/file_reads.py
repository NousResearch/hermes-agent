"""Which files a shell command prints: the operands of its file readers (moved from agent.redact).

Terminal redaction asks two things of them: is one a secret-bearing file (agent.redact decides, per operand),
and does the command print a file at all, in which case its lines are that file's text and not a program's output.
"""

from __future__ import annotations

import re

from agent.redact_command_segments import _piped_command_segments

# Commands that read file contents to stdout, plus the filter readers (``grep``/``awk``/``sed``)
# the model reaches for on config files. A secret-bearing target (``.env`` per AGENTS.md,
# a shell rc/profile, Hermes' own ``config.yaml`` where ``hermes mcp add --env`` writes
# tokens) is a credential dump, so the ENV/YAML assignment pass must run. Arbitrary
# ``config.yaml`` / source files stay on the code_file path (``MAX_TOKENS: 100``).
_FILE_READ_COMMANDS = frozenset({
    "cat", "head", "tail", "type", "bat", "less", "more", "nl",
    "zcat", "tac", "view", "batcat", "grep", "egrep", "fgrep", "rg", "awk", "mawk", "sed", "get-content", "gc",
})
# PowerShell binds a parameter value with a colon: ``Get-Content -Path:~\_netrc`` (also via the
# ``cat``/``type``/``gc`` aliases). Not applied to the pattern-first filters, whose positional count matters.
_PS_COLON_PARAM_RE = re.compile(r"-[A-Za-z]+:(.+)")
# Filter readers take a PATTERN/program as their first positional; only the operands after
# it are files, so ``grep .bashrc app.py`` must not gate on the pattern.
_PATTERN_FIRST_COMMANDS = frozenset({"grep", "egrep", "fgrep", "rg", "awk", "mawk", "sed"})
_OUTPUT_OR_HEREDOC_RE = re.compile(r"\d*(?:>|<<)")
_QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
# ``<<EOF``, ``<<-'EOF'``, ``<<\EOF``, ``<<< text``; not the shift in ``$((1<<20))``.
_FED_RE = re.compile(r"<<(?:<|-?[ \t]*[A-Za-z_\\])")


def _readers(command: str | None) -> list[tuple[bool, str, list[str]]]:
    """Each reader segment in ``command``: whether a pipe feeds it, its name, its positional operands."""
    if not command or not isinstance(command, str):
        return []
    readers = []
    for piped, seg in _piped_command_segments(command):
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
        # A here-document or here-string on the reader's own line feeds it like a pipe does, also after a
        # pattern or an option value (``grep KEY <<EOF``). A later line's here-document is another command's.
        fed = bool(_FED_RE.search(_QUOTED_RE.sub("Q", seg.split("\n", 1)[0])))
        readers.append((piped or fed, reader, positional))
    return readers


def file_read_operands(command: str | None) -> list[list[str]]:
    """The file operands of each reader segment in ``command``, one list per reader, in order."""
    return [positional[1:] if reader in _PATTERN_FIRST_COMMANDS else positional
            for _, reader, positional in _readers(command)]


def prints_a_file(command: str | None) -> bool:
    """True when a reader in ``command`` prints a file. A reader a pipe feeds (``env | grep -m 1 KEY``)
    filters that pipe, whatever its options look like. One whose first operand is a redirection or a
    here-document (``cat > app.py <<EOF``) writes or echoes its input, so what follows it is not known
    to be a file. Any other operand counts, a filter's pattern too: ``grep -rn KEY`` prints files."""
    return any(not piped and positional and not _OUTPUT_OR_HEREDOC_RE.match(positional[0])
               for piped, _, positional in _readers(command))
