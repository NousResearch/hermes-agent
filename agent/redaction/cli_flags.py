"""Command-line secret flag patterns and multiline quoted-argument masking."""

import re
from collections.abc import Callable, Iterator

# Command-line credentials. ``--password=…``, ``--token …`` and ``docker login -p …`` reach
# the approval card and the chat egress verbatim because the ENV passes only look at
# ``NAME=value`` (issue #143982). The flag name is kept so the reader still knows what was
# passed; only the value is masked. ``-p`` is scoped to a container ``login`` because
# everywhere else it is a port or a path.
# Adjacent quoted and bare pieces form one shell word. Even an empty pair can be
# the start of a credential (shlex.quote of a value starting with an apostrophe).
# Require a word boundary before accepting the match. Bound both the quoted
# bodies and the number of pieces so a broken quote falls back to its own line.
_QUOTED_FLAG_VALUE = (
    r"""(?=["'])(?:"(?:\\[\s\S]|[^"\\]){0,512}+"|'[^']{0,512}+'|\\[^\n]|[^\s"'\\;|&()<>]++){1,32}+"""
    r"""(?=$|[\s;|&()<>])|["'][^\n]*+|\S+"""
)
_CLI_SECRET_FLAG_NAMES = (r"(?:password|passwd|passphrase|pass|token|api[-_]?key|apikey"
                          r"|client[-_]?secret|access[-_]?key|account[-_]?key|auth[-_]?token|session[-_]?token"
                          r"|secret|bearer|credential)s?")
_CLI_SECRET_FLAG_RE = re.compile(
    # Right after a closer a single dash is code: ``(\d+)-token``, ``${n}-token`` (#153484). ``--`` stays
    # a flag there (``run(a)--token=x``), and either form does after ``,;/`` (``a,-token x``).
    rf"(?P<flag>(?:(?<![\w-])--|(?<![\w\-)}}\]])-){_CLI_SECRET_FLAG_NAMES})"
    r"(?P<sep>\s*=|\s+)"
    rf"(?P<value>{_QUOTED_FLAG_VALUE})",
    re.IGNORECASE,
)
_CLI_LOGIN_P_RE = re.compile(
    r"(?P<flag>\b(?:docker|podman|nerdctl)\s+login\b[^\n;|&]*?\s-p\s*)"
    rf"(?P<value>{_QUOTED_FLAG_VALUE})"
)
# The same flags as quoted argument-list items (``['cmd','-token','x']``, ``["docker", "login", "-p", "x"]``),
# where neither rule above sees a separator. The value is one word that is not the next flag (``"-c"``), a dict
# key (``{"api_key": "--api-key", "base_url": …}``) or a word/metavar (``@click.option("--token", "token")``).
_ARGV_ITEM_VALUE = r"\"(?!-)(?:\\.|[^\"\\\s]){1,512}+\"|'(?!-)(?:\\.|[^'\\\s]){1,512}+'"
_CLI_SECRET_ARGV_RE = re.compile(
    rf"(?P<flag>(?P<q>['\"])(?:--?{_CLI_SECRET_FLAG_NAMES}"
    r"|(?:docker|podman|nerdctl)(?P=q)\s*,\s*(?P=q)login(?P=q)[^\n\])]*?(?P=q)-p)(?P=q))"
    r"(?P<sep>\s*,\s*)"
    rf"(?P<value>{_ARGV_ITEM_VALUE})(?!\s*:)",
    re.IGNORECASE,
)

# Cheap pre-gates: every flag the regexes above can match contains one of these.
_CLI_SECRET_FLAG_GATE = re.compile(r"-{1,2}[A-Za-z]")
_CLI_LOGIN_GATE = re.compile(r"(?:docker|podman|nerdctl)\s+login\b", re.IGNORECASE)

# The marker can already be there when a gateway renders a second time.
_LINE_END = re.compile(r"""(['"])(?:\*\*\*|«redacted-secret»)?\r?(?=\n)""")


def _closing_quotes(text: str) -> Iterator[int]:
    """Track quoted segments across lines, including quotes inside a shell word.

    Only a quote pair around a single-line argument can end a flag mention.
    Count other pairs too so their closing quote cannot start a false pair.
    """
    opened = None
    escaped = False
    line_start = 0
    for i, ch in enumerate(text):
        if ch == "\n":
            line_start = i + 1
        if escaped:
            escaped = False
        elif ch == "\\" and (opened is None or text[opened] != "'"):
            escaped = True
        elif opened is not None:
            if ch == text[opened]:
                if opened == line_start or (opened > line_start and text[opened - 1] in " \t=;|&("):
                    yield i
                opened = None
        elif ch in "'\"":
            opened = i


def mask_cli_flags(pattern: re.Pattern[str], text: str, render: Callable[[re.Match[str]], str],
                   mask: Callable[[str], str]) -> str:
    """Resume matching at the next command if a quoted match crossed two shell words.

    A plain regex substitution would consume the next command through its first
    quote. Advance the quote scanner only for potential line boundaries,
    without rescanning the prefix for each flag.
    """
    if "\n" not in text:
        return pattern.sub(render, text)
    pieces = []
    cursor = 0
    closers = _closing_quotes(text)
    closer = -1
    while match := pattern.search(text, cursor):
        start = match.start("value")
        boundary = _LINE_END.match(text, start)
        if boundary:
            while closer < start:
                closer = next(closers, len(text))
        if boundary and closer == start:
            pieces.extend((text[cursor:start + 1], mask("")))
            cursor = boundary.end()
        else:
            pieces.extend((text[cursor:match.start()], render(match)))
            cursor = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces)
