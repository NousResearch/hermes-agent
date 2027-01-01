"""The rest of a credential's line in ``env`` output and ``.env`` / shell rc reads.

``env`` prints ``DB_PASSWORD=first second`` raw and a .env quotes it, but the assignment pass in agent/redact.py ends a
value at its first space. This pass judges the lines as they were and masks a value of several words as a whole in what
the *general* passes return: they need the whole line to find a quoted flag or header value that goes on below it. They
run once, on the text as it is, so they hide what they hide without this pass. A value of one word is left to them.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER
from agent.redaction.as_read import _has_noise, _strip

# ``declare -x NAME="value"`` is what bash's ``export`` prints. A file read may be numbered (``cat -n .env``).
_LINE_RE = re.compile(
    rf"^([ \t]*{_LINE_NUMBER_GUTTER}(?:(?:export|declare[ \t]+-[A-Za-z-]+)[ \t]+)?)([A-Z_][A-Z0-9_]*)=([^\S\n]*)(\S.*)$")
_GENERAL_VALUE_RE = re.compile(r"""(['"]?)(\S+)\1""")  # the value as the general pass (_ENV_ASSIGN_RE) reads it
_AUTH_SCHEMES = ("bearer", "basic")
# What stands alone under a name ending in ``AUTHORIZATION`` and is no credential: a setting (``REQUIRE_AUTHORIZATION=1``),
# a scheme without its token, nothing.
_SETTING_RE = re.compile(
    r"""\s*+(['"]?)(?:true|false|yes|no|on|off|null|none|[01]|enabled|disabled|required|optional|basic|bearer|negotiate)?\1\s*""",
    re.IGNORECASE)
_REPLACED = "«redacted"  # how the marker starts that stands for a registered value
_OPAQUE_VALUE = "0" * 32  # what such a marker stands for: a credential under any name that can hold one


def gate_name(name: str, value: str) -> str:
    """The name to judge *value* under. Only where a whole line is read is ``*AUTHORIZATION`` a credential name: the general
    pass would hide the first word (``Bearer``) and with it what the header passes need to find the token."""
    return "AUTH" if f"_{name}".endswith("_AUTHORIZATION") and not _SETTING_RE.fullmatch(value) else name


def mask_env_values_with_spaces(text: str, should_redact: Callable[..., bool], *, env_file: bool,
                                general: Callable[[str], str] = str) -> str:
    """*text* with each credential of several words masked to the end of its line, a command after it in a shell rc
    included. ``should_redact(name, value)`` is agent.redact's assignment gate. In an *env_file* it gets the word the
    general pass would, so a line that pass leaves readable (a path, a ``$(command ...)``, a title) stays so, and a
    ``#`` after the first word starts a comment; ``env`` prints values raw, so there it is part of the value. A word
    in which an earlier pass replaced a registered value counts as a credential."""
    def _line(m: re.Match[str]) -> tuple[str, str] | None:
        head, key, blanks, value = m.groups()
        body = value.rstrip()  # a CRLF file keeps its line ends
        first, *rest = body.split()
        quote = first[0] if first[0] in "'\"" else ""
        open_quote = bool(quote) and (len(first) == 1 or first[-1] != quote)
        name = gate_name(key, body)
        # The key-block pass needs the BEGIN line to find the lines below it.
        if not (rest or name != key) or "PRIVATE KEY" in body or (env_file and blanks and first[0] == "#"):
            return None
        if env_file and rest and rest[0].startswith("#") and not open_quote:  # a comment after one word
            if gate_name(key, first) == key:
                return None
            body, rest = first, []
        bare = first.strip("'\"")
        # A file's quotes are shell syntax; ``env`` prints a value raw: a quote that closes inside the word is data.
        judged = [next(_GENERAL_VALUE_RE.finditer(first))[2] if env_file else first if open_quote else bare]
        if rest and name != key and _SETTING_RE.fullmatch(bare):  # the words after it decide, a file may refer to them
            judged = [rest[0].strip("'\"") if env_file and rest[0].startswith("$") else body]
        elif rest and bare.lower() in _AUTH_SCHEMES:
            judged.append(rest[0].strip("'\""))
        judged = [_OPAQUE_VALUE if _REPLACED in word else word for word in judged]
        if not any(should_redact(name, word, check_keyword=True) for word in judged):
            return None
        if (rest and not open_quote) or body[-1] != quote:
            quote = ""
        return f"{head}{key}={blanks}{quote}***{quote}", value[len(body):]  # line-end blanks or a comment

    # A name or a value can hold colour codes or characters that show nothing: a line is judged and found as it reads.
    read = _strip if _has_noise(text) else str
    lines: defaultdict[tuple[str, str], deque[tuple[str, str] | None]] = defaultdict(deque)  # by line start and name, in their order
    for m in filter(None, map(_LINE_RE.match, map(read, text.split("\n")))):
        lines[m[1], m[2]].append(_line(m))
    shown = [(line, _LINE_RE.match(read(line))) for line in general(text).split("\n")]
    found = Counter((m[1], m[2]) for _, m in shown if m)

    def _mask(line: str, m: re.Match[str] | None) -> str:
        masks = lines[m[1], m[2]] if m else None
        if not m or not masks:
            return line
        end = "\r" if line.endswith("\r") else ""
        if len(masks) != found[m[1], m[2]]:  # a general pass took one of these lines, so nobody can tell which are left
            return f"{m[1]}{m[2]}=***{end}" if any(masks) else line
        found[m[1], m[2]] -= 1
        if (mask := masks.popleft()) is None:
            return line
        # A comment stays only if the general passes, which saw it with its line, left it as it was.
        return mask[0] + (mask[1] if m[0].endswith(mask[1]) else end)

    return "\n".join(_mask(line, m) for line, m in shown)
