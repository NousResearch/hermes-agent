"""Env-dump detection beyond ``env``/``printenv`` segments, and a command-independent backstop.

``redact_terminal_output`` runs the ENV-assignment pass only when the command is classified as an
env dump. Two real leak shapes slipped past that classifier: an interpreter one-liner / heredoc
reading the process environment (``python -c "...os.environ..."`` printing ``NAME = value``), and
output whose command was not recognised at all. ``command_reads_environment`` covers the first;
``redact_all_caps_secret_lines`` is the backstop for the second.
"""

import re

# An interpreter one-liner / heredoc that reads the process environment prints it as
# ``NAME=value`` / ``NAME = value`` / ``{'NAME': 'value'}`` — an env dump in all but name.
_ENV_READER_RE = re.compile(r"os\.environ\b|\bgetenv\s*\(|process\.env\b|%ENV\b|\$ENV\{|(?i:\benv:)")
_INTERPRETER_RE = re.compile(
    r"(?<![\w.-])(?:python[0-9.]*|py|node(?:js)?|perl|ruby|php|deno|bun|tsx|powershell|pwsh)"
    r"(?:\.exe)?(?![\w-])",
    re.IGNORECASE,
)


def command_reads_environment(command: str) -> bool:
    """True when an interpreter in ``command`` reads the process environment. Checked on the raw
    command on purpose: a heredoc body fed to ``python -`` is where such a read lives."""
    return bool(_ENV_READER_RE.search(command) and _INTERPRETER_RE.search(command))


_SEPARATOR = r"(?P<sep>[ \t]+=[ \t]*|[ \t]*=[ \t]+|[ \t]*:[ \t]+)"
# Values that name something instead of holding it: a path, a CONSTANT_NAME, a dotted.reference.
_NON_OPAQUE_VALUE_RE = re.compile(r"[./~].*|[A-Z][A-Z0-9_]*|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_LINE_RE: "re.Pattern[str] | None" = None


def _line_re() -> "re.Pattern[str]":
    global _LINE_RE
    if _LINE_RE is None:
        from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

        _LINE_RE = re.compile(
            rf"^(?P<lead>[ \t]*{_LINE_NUMBER_GUTTER}(?:export[ \t]+)?)"
            r"(?P<key>[A-Z][A-Z0-9_]{1,100})"
            rf"{_SEPARATOR}"
            r"(?P<value>[A-Za-z0-9_./+=-]{20,})[ \t]*$",
            re.MULTILINE,
        )
    return _LINE_RE


def redact_all_caps_secret_lines(text: str) -> str:
    """Mask a line that is ONLY an ALL_CAPS secret-named key, a spaced ``=`` or a ``:`` separator,
    and an opaque unquoted value (>= 20 chars): an env/settings dump whatever printed it. Source
    code keeps lowercase names or quoted literals, and unspaced ``KEY=value`` stays with the
    command-aware gate (project source/YAML reads are left alone upstream)."""
    if "=" not in text and ":" not in text:
        return text
    from agent.redact import _ENV_LOOKUP_VALUE_RE, _key_has_secret_keyword

    def _sub(m: "re.Match[str]") -> str:
        value = m.group("value")
        if (not _key_has_secret_keyword(m.group("key")) or _ENV_LOOKUP_VALUE_RE.match(value)
                or _NON_OPAQUE_VALUE_RE.fullmatch(value)):
            return m.group(0)
        return f"{m.group('lead')}{m.group('key')}{m.group('sep')}***"

    return _line_re().sub(_sub, text)
