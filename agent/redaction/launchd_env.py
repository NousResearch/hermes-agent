"""Masks the ``NAME => value`` environment lines ``launchctl print`` writes.

A launchd job's environment often holds its API keys. ``=>`` also appears in Perl, PHP and Ruby source,
so the pass runs only for output of that command.
"""

import re

_COMMAND_RE = re.compile(r"\blaunchctl\s+print\b")
_ENV_LINE_RE = re.compile(r"^([ \t]*+)([A-Za-z_]\w{0,100}+)([ \t]*+=>[ \t]*+)(\S.*)$", re.MULTILINE)


def redact_launchd_env(output: str, command: str | None, mask, should_redact_assignment) -> str:
    """Mask the value (the rest of the line) of each variable whose name marks a credential.

    The policy helpers are agent.redact's own, passed in so this module never imports the facade back."""
    if "=>" not in output or not isinstance(command, str) or not _COMMAND_RE.search(command):
        return output

    def _sub(m: "re.Match[str]") -> str:
        indent, name, arrow, value = m.groups()
        if not should_redact_assignment(name, value, check_keyword=True):
            return m.group(0)
        return f"{indent}{name}{arrow}{mask(value)}"

    return _ENV_LINE_RE.sub(_sub, output)
