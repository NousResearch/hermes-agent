"""Credential-store line masking for agent.redact (#124999).

``.netrc``, ``.pgpass``, ``.npmrc`` and INI stores (``.pypirc``, ``~/.aws/credentials``) have no
``KEY=value`` shape the assignment passes understand. These passes run only for a source already
classified as secret-bearing (``_is_secret_file_arg``). Also home to the rendered-line grammar
(``_SECRET_CFG_NAMES``, ``_LINE_NUMBER_GUTTER``) that agent/redact.py's anchored passes share.
"""

import re

_SECRET_CFG_NAMES = r"(?:api[ _.\-]?key|token|secret|passwd|password|credential|auth)"
# Rendered line-number prefix: ``5|line`` (read_file), ``6:line`` (grep -n), ``7-line`` (grep -A/-B/-C
# context lines) and ``     8\tline`` (cat -n / nl: right-aligned number + TAB). Callers put the ONLY
# leading ``[ \t]*`` in front of it — stacking a second whitespace run around an optional gutter made
# the anchored passes quadratic on long indented lines (2s per 5k spaces).
_LINE_NUMBER_GUTTER = r"(?:[0-9]+(?:[|:\-]|\t)[ \t]*)?"

# AWS ``credential_process`` (``~/.aws/config`` / ``~/.aws/credentials``) holds the helper command that
# fetches the credential, not the secret. Only the key of such a line below an INI ``[section]`` header is
# exempt, so a ``.env`` / shell rc / config.yaml key of that name keeps the assignment gate. The command
# itself still goes through every pass: vendor prefixes, ``--flag`` secrets, ``sh -c 'SECRET=x'``.
# A section name never starts with whitespace, while a shell test ``[ -f x ]`` always does.
_INI_SECTION_RE = re.compile(rf"^[ \t]*{_LINE_NUMBER_GUTTER}\[[^\[\]\s][^\[\]\r\n]*\][ \t]*+$", re.MULTILINE)
_AWS_CREDENTIAL_PROCESS_KEY_RE = re.compile(
    rf"^[ \t]*{_LINE_NUMBER_GUTTER}credential_process[ \t]*+=[ \t]*+", re.MULTILINE)


def aws_credential_process_keys(text: str) -> list[tuple[int, int]]:
    """Spans of the ``credential_process =`` keys that follow an INI section header."""
    if "credential_process" not in text or not (header := _INI_SECTION_RE.search(text)):
        return []
    return [m.span() for m in _AWS_CREDENTIAL_PROCESS_KEY_RE.finditer(text, header.end())]


def outside_spans(text: str, spans: list[tuple[int, int]], fn) -> str:
    """Apply ``fn`` to the text between ``spans``; the spans themselves are kept verbatim. A segment
    that follows a span is mid-line, so it is passed behind a NUL that ``^``-anchored passes cannot
    take for a line start."""
    out, pos = [], 0
    for start, end in spans:
        segment = text[pos:start]
        out += [fn("\0" + segment)[1:] if pos else fn(segment), text[start:end]]
        pos = end
    return "".join(out) + (fn("\0" + text[pos:])[1:] if pos else fn(text))


# Credential-store lines that have no ``KEY=value`` shape, so the assignment passes miss them:
# ``.netrc`` (``machine h login u password X``), ``.pgpass`` (``host:port:db:user:X``)
# and ``.npmrc`` (``//registry/:_authToken=X``); a netrc password may be a quoted token with
# spaces. ``.git-credentials`` URL userinfo is masked by _redact_userinfo_passwords on every read.
# They run only for a source already classified as secret-bearing. Each is shaped so ``.env``,
# shell rc and config.yaml lines do not match: ``PATH=/a:/b:/c:/d:/e`` carries ``=`` in its first
# field and a ``# password ...`` comment does not start with a netrc keyword.
# A netrc line is ``keyword value`` pairs, several ``machine`` entries may share one line.
_NETRC_LINE_RE = re.compile(
    rf"^([ \t]*{_LINE_NUMBER_GUTTER})((?:machine|default|login|account|port|password)\b[^\r\n]*)", re.MULTILINE,
)
_NETRC_KEYWORDS = ("machine", "login", "password", "account", "port")
# A token may hold a backslash escape, as netrc parsers read it: an escaped quote inside a quoted token
# (``"a\"b c"`` ends at the last quote) and an escaped space in a bare token (``a\ b`` is one token).
_NETRC_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\\r\n])*"?|(?:\\.|\S)+')
_CREDENTIAL_STORE_RES = (
    # Host and port never hold ``=``/``#``; a database or user name may (``app:build#bot``).
    re.compile(rf"(^[ \t]*{_LINE_NUMBER_GUTTER}(?:[^:\s=#]*:){{2}}(?:[^:\s]*:){{2}})(\S[^\r\n]*)", re.MULTILINE),
    # npm expands ``${NAME}`` / ``${NAME?}`` here: a value that is only that reference names a variable,
    # not the secret. Any other value runs to end of line (npm keeps internal spaces): ``${X} lit``.
    re.compile(r'(:_(?:authToken|auth|password)[ \t]*=[ \t]*)(?!"?\$\{\w+\??\}"?[ \t\r]*$)(\S(?:[^\r\n]*\S)?)', re.MULTILINE),
)
# INI ``password = X`` (``.pypirc``, ``~/.aws/credentials``): the anchored config pass only accepts
# ``key=value`` with no spaces around ``=``, and stops ``password=a b`` at the first space. The value
# runs to end of line: configparser keeps internal spaces, and takes ``:`` as a delimiter beside ``=``.
# NOTE(perf): the key run is possessive and the secret word is checked in the callback
# (_CFG_SECRET_WORD_RE): ``run{NAMES}run`` backtracked O(n^2) on a long keyword line with no ``=``.
# ``(?<=api) (?=key)`` keeps the one key spelling with a space, ``api key = X``, in the key run.
_INI_ASSIGN = (
    rf"(^[ \t]*{_LINE_NUMBER_GUTTER}([A-Za-z0-9_.\-]*+(?:(?<=api) (?=key)[A-Za-z0-9_.\-]*+)?+)"
    r"(?:[ \t]++D[ \t]*+|D[ \t]++|D(?=\S+[ \t]+[^\s#])))(\S(?:[^\r\n]*\S)?)"
)
_INI_SPACED_ASSIGN_RE = re.compile(_INI_ASSIGN.replace("D", "="), re.IGNORECASE | re.MULTILINE)
# ``:`` only below an INI ``[section]`` header: in YAML (config.yaml) ``key: "<placeholder>"`` is the
# assignment pass's business, and it keeps placeholders readable.
_INI_COLON_ASSIGN_RE = re.compile(_INI_ASSIGN.replace("D", "[=:]"), re.IGNORECASE | re.MULTILINE)
_CFG_SECRET_WORD_RE = re.compile(_SECRET_CFG_NAMES, re.IGNORECASE)


def redact_credential_store_lines(text: str, mask, should_redact) -> str:
    """Mask the value of every credential-store line: in a credential store the value is a secret
    whatever it looks like, so a weak human password is masked too. ``should_redact(key, value)``
    is agent.redact's assignment gate, applied to the INI pass. AWS ``credential_process`` command
    lines are left to the caller (``aws_credential_process_keys``)."""
    def _sub(m):
        value = m.group(2)
        if value == "***" or value.startswith("«redacted"):
            return m.group(0)
        return m.group(1) + mask(value)

    def _netrc_sub(m):
        line, out, pos, keyword, prev = m.group(2), [], 0, None, None
        for tok in _NETRC_TOKEN_RE.finditer(line):
            value = tok.group(0)
            # The token after a keyword is its value, so ``login password password X`` masks X. A non-keyword
            # after any ``password`` token is masked too: ``login password X`` is ambiguous, so fail closed.
            secret = keyword == "password" or (prev == "password" and value not in _NETRC_KEYWORDS)
            # A bare ``=``/``:`` is an INI ``password = x`` line, left to the INI pass; ``:x`` is a password.
            bare = value.lstrip("=:")  # ``=«redacted-secret»``: the INI pass already masked ``password =x``
            if secret and bare and bare != "***" and not bare.startswith("«redacted"):
                out.append(line[pos:tok.start()] + mask(value))
                pos = tok.end()
            keyword = None if keyword else value if value in _NETRC_KEYWORDS else None
            prev = value
        return m.group(1) + "".join(out) + line[pos:]

    def _ini_sub(m):
        key, value = m.group(1), m.group(3)
        if not _CFG_SECRET_WORD_RE.search(m.group(2)) or not should_redact(key, value):
            return m.group(0)
        return f"{key}{mask(value)}"

    # INI first: the netrc scan would mask only the first word of ``password =a b``.
    ini_re = _INI_COLON_ASSIGN_RE if _INI_SECTION_RE.search(text) else _INI_SPACED_ASSIGN_RE
    text = outside_spans(text, aws_credential_process_keys(text), lambda t: ini_re.sub(_ini_sub, t))
    text = _NETRC_LINE_RE.sub(_netrc_sub, text)
    for pattern in _CREDENTIAL_STORE_RES:
        text = pattern.sub(_sub, text)
    return text


# Whole-line ``KEY=value`` / ``export KEY=value`` in KNOWN env-dump / env-file output (opt-in: too greedy
# for prose or code). _ENV_ASSIGN_RE's ``(\S+)`` stops at the first space, so a multi-word value
# (``AUTHORIZATION="Bearer <token>"``) kept its token visible. A credential value is masked to end of line.
_ENV_LINE_RE = re.compile(
    rf"^([ \t]*{_LINE_NUMBER_GUTTER}(?:export[ \t]+)?)([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*([^\r\n]*)",
    re.MULTILINE,
)
_DOTENV_COMMENT_RE = re.compile(r"[ \t]+#")


def _is_whole_command_substitution(value: str) -> bool:
    """True only when ``value`` is exactly one balanced ``$(...)`` (nothing after its closing paren)."""
    if not value.startswith("$("):
        return False
    depth = 0
    for i, ch in enumerate(value):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i == len(value) - 1
    return False


def _closing_quote(value: str) -> int:
    """Index of the quote closing ``value[0]`` (backslash escapes count inside double quotes), else -1."""
    q, i = value[0], 1
    while i < len(value):
        if q == '"' and value[i] == "\\":
            i += 2
            continue
        if value[i] == q:
            return i
        i += 1
    return -1


def _split_env_value(value: str, dotenv: bool) -> tuple[str, str]:
    """``(value, kept_tail)``. ``env`` / ``printenv`` print values literally, so a quote or ``#`` never
    ends one there (tail is empty). In a dotenv file a closing quote or `` #`` comment does; the tail is
    kept only when it is plainly a comment, and an ambiguous quote masks the whole line."""
    if value[:1] in ("'", '"'):
        end = _closing_quote(value) if len(value) > 1 else -1
        if not dotenv:
            return (value[1:-1] if end == len(value) - 1 else value), ""
        tail = value[end + 1:] if end > 0 else ""
        if end > 0 and (not tail.strip() or tail.lstrip().startswith("#")):
            return value[1:end], tail
        return value, ""
    comment = _DOTENV_COMMENT_RE.search(value) if dotenv else None
    return (value[:comment.start()], value[comment.start():]) if comment else (value, "")


def redact_env_lines(text: str, should_redact, *, dotenv: bool = False) -> str:
    """Mask credential ``KEY=value`` lines to end of line (``KEY=***``); see _ENV_LINE_RE.

    ``should_redact(key, value)`` is agent.redact's assignment gate, so ``SSH_AUTH_SOCK=$HOME/...``
    stays readable. A multi-word value keeps that readability exemption only when the WHOLE value is one
    command substitution (``export SSH_AUTH_SOCK=$(gpgconf --list-dirs agent-ssh-socket)``); a reference
    followed by anything else (``KEY=$HOME/x <secret>``) is judged as the full value.
    ``dotenv=True`` (a ``.env`` file read) keeps a trailing `` # comment`` readable.
    """
    def _sub(m):
        key = m.group(2)
        value, tail = _split_env_value(m.group(3).rstrip(), dotenv)
        if not value.strip():
            return m.group(0)
        if _is_whole_command_substitution(value) and not should_redact(key, value.split(None, 1)[0]):
            return m.group(0)
        if not should_redact(key, value):
            return m.group(0)
        return f"{m.group(1)}{key}=***{tail}"
    return _ENV_LINE_RE.sub(_sub, text)
