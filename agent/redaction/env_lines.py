"""The rest of a credential's line in ``env`` output and ``.env`` / shell rc reads.

``env`` prints ``DB_PASSWORD=first second`` raw and a .env quotes it, but the assignment pass in agent/redact.py ends a
value at its first space. This pass runs before it and masks a value of several words as a whole. A value of one word
is left to the general passes.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER
from agent.redaction.as_read import as_read

# ``declare -x NAME="value"`` is what bash's ``export`` prints. A file read may be numbered (``cat -n .env``).
_LINE_RE = re.compile(
    rf"^([ \t]*{_LINE_NUMBER_GUTTER}(?:(?:export|declare[ \t]+-[A-Za-z-]+)[ \t]+)?)([A-Z_][A-Z0-9_]*)=([^\S\n]*)(\S.*)$",
    re.MULTILINE)
_GENERAL_VALUE_RE = re.compile(r"""(['"]?)(\S+)\1""")  # the value as the general pass (_ENV_ASSIGN_RE) reads it
_AUTH_SCHEMES = ("bearer", "basic")
_REPLACED = "«redacted"  # how the marker starts that stands for a registered value
_OPAQUE_VALUE = "0" * 32  # what such a marker stands for: a credential under any name that can hold one


@as_read
def mask_env_values_with_spaces(text: str, should_redact: Callable[..., bool], *, env_file: bool) -> str:
    """*text* with each credential of several words masked to the end of its line, a command after it in a shell rc
    included. ``should_redact(name, value)`` is agent.redact's assignment gate. In an *env_file* it gets the word the
    general pass would, so a line that pass leaves readable (a path, a ``$(command ...)``, a title) stays so, and a
    ``#`` after the first word starts a comment; ``env`` prints values raw, so there it is part of the value. A word
    that an earlier pass replaced as a registered value counts as a credential."""
    def _line(m: re.Match[str]) -> str:
        head, key, blanks, value = m.groups()
        body = value.rstrip()  # a CRLF file keeps its line ends
        first, *rest = body.split()
        quote = first[0] if first[0] in "'\"" else ""
        open_quote = bool(quote) and (len(first) == 1 or first[-1] != quote)
        # The key-block pass needs the BEGIN line to find the lines below it.
        if not rest or "PRIVATE KEY" in body:
            return m[0]
        # In a file a ``#`` starts a comment after one word, and after blanks with no word before it.
        if env_file and ((blanks and first[0] == "#") or (rest[0].startswith("#") and not open_quote)):
            return m[0]
        bare = first.strip("'\"")
        # A file's quotes are shell syntax; ``env`` prints a value raw: a quote that closes inside the word is data.
        judged = [next(_GENERAL_VALUE_RE.finditer(first))[2] if env_file else first if open_quote else bare]
        if bare.lower() in _AUTH_SCHEMES:
            judged.append(rest[0].strip("'\""))
        judged = [_OPAQUE_VALUE if word.strip("'\"").startswith(_REPLACED) else word for word in judged]
        if not any(should_redact(key, word, check_keyword=True) for word in judged):
            return m[0]
        if not open_quote or body[-1] != quote:
            quote = ""
        return f"{head}{key}={blanks}{quote}***{quote}{value[len(body):]}"

    return _LINE_RE.sub(_line, text)
