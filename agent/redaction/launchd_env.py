"""Masks the ``NAME => value`` environment lines ``launchctl print`` writes.

A launchd job's environment often holds its API keys. ``=>`` also appears in Perl, PHP and Ruby source,
so the pass runs only for output of that command.
"""

import re

from agent.redact_command_segments import _command_segments

# Matched at the start of one simple command; ``sudo`` may come first with its options (``-u root``).
_COMMAND_RE = re.compile(r"[({\s]*(?:sudo\s+(?:-\S+\s+(?:\w+\s+(?=/bin/|launchctl\s))?)*)?(?:/bin/)?launchctl\s+print\s")
_ENV_LINE_RE = re.compile(r"^([ \t]*+)([A-Za-z_]\w{0,100}+)([ \t]*+=>[ \t]*+)(\S.*)$", re.MULTILINE)


def _lists_launchd_env(command: str) -> bool:
    # The splitter knows quotes but not newlines, which end a command just as ``;`` does.
    return any(_COMMAND_RE.match(part) for part in _command_segments(command.replace("\n", ";")))


def redact_launchd_env(output: str, command: str | None, mask, should_redact_assignment) -> str:
    """Mask the value (the rest of the line) of each variable whose name marks a credential.

    The policy helpers are agent.redact's own, passed in so this module never imports the facade back."""
    if "=>" not in output or not isinstance(command, str) or not _lists_launchd_env(command):
        return output

    def _sub(m: "re.Match[str]") -> str:
        indent, name, arrow, value = m.groups()
        if not should_redact_assignment(name, value, check_keyword=True):
            return m.group(0)
        return f"{indent}{name}{arrow}{mask(value)}"

    return _ENV_LINE_RE.sub(_sub, output)
