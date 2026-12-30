"""Credential-store line masking for agent.redact (#124999).

``.netrc``, ``.pgpass``, ``.npmrc`` and INI stores (``.pypirc``, ``~/.aws/credentials``) have no
``KEY=value`` shape the assignment passes understand. These passes run only for a source already
classified as secret-bearing (``_is_secret_file_arg``). Also home to the rendered-line grammar
(``_SECRET_CFG_NAMES``, ``_LINE_NUMBER_GUTTER``) that agent/redact.py's anchored passes share.
"""

import os
import re
from itertools import groupby

from agent.file_safety import _guard_homes
from agent.redaction.gates import fold

_GCLOUD = ("application_default_credentials.json", "credentials.db", "access_tokens.db", "legacy_credentials/**")
_STORES = (
    (".docker", ("config.json",)),
    (".kube", ("*", "cache/oidc-login/*", "configs/*", "config.d/*")),
    (".aws", ("sso/cache/*", "cli/cache/*", "login/cache/*", "boto/cache/*")),
    (".azure", ("msal_token_cache.json", "accesstokens.json", "service_principal_entries.json")),
    (".codex", ("auth.json", ".credentials.json")),
    (".config/gh", ("hosts.yml",)),
    ("appdata/roaming/github cli", ("hosts.yml",)),
    (".config/gcloud", _GCLOUD),
    ("appdata/roaming/gcloud", _GCLOUD),
    (".gnupg", ("private-keys-v1.d/*",)),
    ("appdata/roaming/gnupg", ("private-keys-v1.d/*",)),
)


def in_credential_folder(path: str) -> bool:
    """Only a home-level store, not e.g. a project's .docker directory."""
    if not (path.startswith(("/", "~/", "$HOME/", "${HOME}/")) or path[1:3] == ":/"):
        return False
    lower = path.lower()
    for folder, patterns in _STORES:
        marker = f"/{folder}/"
        home, _, child = lower.partition(marker)
        if not home or not child or child.endswith("/") or not any(
            child == p or (p.endswith("*") and child.startswith(p.rstrip("*"))
                           and (p.endswith("**") or child.count("/") == p.count("/"))) for p in patterns
        ):
            continue
        # health: allow PLC0415 -- keep terminal backends off the CLI import path
        from terminal_backends.hosted_scope import sandbox_lexical_path

        hosted = sandbox_lexical_path(path) if path.startswith("/") else None
        if hosted is not None and hosted.lower() != lower:
            return in_credential_folder(hosted)
        if home in ("~", "$home", "${home}", "/root") or re.fullmatch(
            # C:/Users, and the same folder in Git Bash (/c), WSL (/mnt/c) and Cygwin (/cygdrive/c)
            r"(?:/home|(?:[a-z]:|/(?:(?:mnt|cygdrive)/)?[a-z])?/users)/[^/]+", home
        ):
            return True
        # A hosted path is lexical: never follow it through host symlinks.
        if os.path.isabs(path) and hosted is None:
            if any(home == h.replace("\\", "/").lower() for h in _guard_homes()):
                return True
    return False


# agent.redact._mask_token's head/tail mask.
_HEAD_TAIL_MASK_RE = re.compile(r"\S{6}\.\.\.\S{4}")


def assignment_runs(text, secret_file, redact):
    """Keep URL query parameters intact without exempting unrelated lines."""
    masked = redact(text)
    if not secret_file or "://" not in text or "\n" not in text:
        return masked
    # Whole-text JSON matches can collapse lines. A line masked by the assignment pass keeps its
    # terminal head/tail masks unless the retry finds another secret on it. Earlier store masks are
    # already in text, so retrying those lines yields *** in terminal mode, as on main without a URL.
    untouched = set(text.splitlines(keepends=True))

    def retry_masked(line):
        # The gate skips ``***``, so any change to ``bare`` is a value the first pass left in clear.
        bare = _HEAD_TAIL_MASK_RE.sub(lambda m: m[0] if m[0] in text else "***", line)
        again = redact(bare)
        return line if again == bare else again

    out = []
    for (has_url, whole), run in groupby(
            masked.splitlines(keepends=True), lambda line: ("://" in line, line in untouched)):
        lines = list(run)
        if not has_url:
            lines = [redact("".join(lines))] if whole else map(retry_masked, lines)
        out += lines
    return "".join(out)


# Hermes settings named after a credential that hold a variable name, a number or a backend choice.
# Each key is exempt only with a value of its own type, so a secret put there by mistake stays masked.
_PLAIN_SETTING_RE = re.compile(
    r"(?:[^=]*_env=[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+"
    r"|(?:[^=]*[^\w\-=])?(?:min_secret_chars=[0-9]{1,4}|credential_source=(?:env|bitwarden)"
    r"|password_store=(?:auto|basic|gnome-libsecret|kwallet[56]?)"
    # The YAML pass reads an inline mapping up to its first space.
    r"|credential_pool_strategies=\{(?:\}|[\w.\-]+:)))", re.ASCII)


def is_plain_setting(key: str, value: str) -> bool:
    return _PLAIN_SETTING_RE.fullmatch(f"{key}={value}") is not None


_SECRET_CFG_NAMES = r"(?:api[ _.\-]?key|token|secret|passwd|password|credential|auth)"
# Rendered line-number prefix: ``5|line`` (read_file), ``6:line`` (grep -n), ``7-line`` (grep -A/-B/-C
# context lines) and ``     8\tline`` (cat -n / nl: right-aligned number + TAB). Callers put the ONLY
# leading ``[ \t]*`` in front of it — stacking a second whitespace run around an optional gutter made
# the anchored passes quadratic on long indented lines (2s per 5k spaces).
_LINE_NUMBER_GUTTER = r"(?:[0-9]+(?:[|:\-]|\t)[ \t]*)?"


# Match a field at a rendered line start or within a compact store, not a quoted example.
_STORE_START = rf"^[ \t]*+{_LINE_NUMBER_GUTTER}"
_DOCKER_FIELD = re.compile(
    rf'((?:{_STORE_START}|[{{,][ \t]*+)"'
    r'(?:auth(?="[ \t]*+:[ \t]*+"[A-Za-z0-9+/]{16,}+={0,2}")|identitytoken|registrytoken)"[ \t]*+:[ \t]*+")'
    r'([A-Za-z0-9+/=._-]{16,}+)(?=")', re.IGNORECASE | re.MULTILINE | re.ASCII)
_GPG_PARAM = re.compile(
    rf"((?:{_STORE_START}|\)[ \t]*+|\((?:rsa|ecc|dsa|elg)[ \t]++)\([a-z][ \t]*+"
    rf"(?:\r?\n[ \t]*+{_LINE_NUMBER_GUTTER})?#)([a-fA-F0-9]++)(?=#\)|\r?$)", re.MULTILINE)
# Search hits may contain just one wrapped line, without the parameter name.
_GPG_CONT = re.compile(
    r"(^[ \t]*+[0-9]++[|:\-\t][ \t]++#?|^[ \t]++#?)([a-fA-F0-9]{32,}+(?=\r?$)|[a-fA-F0-9]++(?=#\)))", re.MULTILINE)
# The general keyword scan consumes auth_token inside oauth_token, then rejects
# that match at the left word boundary and never sees the overlapping token.
_GH_TOKEN = re.compile(rf"^([ \t]*+{_LINE_NUMBER_GUTTER}oauth_token:[ \t]*+['\"]?)([\w./+=-]++)", re.MULTILINE)


def may_have_assignment_key(text: str) -> bool:
    """Necessary substrings for the equals-only passes in agent.redact._redact_assignments: every
    cookie, ENV (``_SECRET_ENV_NAMES``, lowercase and glued names) and config (``_SECRET_CFG_NAMES``)
    key holds one. A new keyword in those grammars belongs here too; test_redact_assignment_gate
    derives their literal words and fails if one is missing. ``fold`` covers the non-ASCII letters
    re.IGNORECASE accepts, which plain lowercasing does not.
    """
    low = fold(text)
    return any(word in low for word in ("cookie", "key", "token", "secret", "pass", "pw", "credential", "auth"))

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
_NETRC_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\\r\n])*+"?|(?:\\.|\S)++')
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

    if '"' in text and ":" in text:
        text = _DOCKER_FIELD.sub(_sub, text)
    if "#" in text and "(" in text:
        text = _GPG_PARAM.sub(_sub, text)
    if "#)" in text or re.search(r"[a-fA-F0-9]{32}", text):
        text = _GPG_CONT.sub(_sub, text)
    if "oauth_token:" in text:
        text = _GH_TOKEN.sub(lambda m: _sub(m) if should_redact("token", m[2]) else m[0], text)

    # INI first: the netrc scan would mask only the first word of ``password =a b``.
    ini_re = _INI_COLON_ASSIGN_RE if _INI_SECTION_RE.search(text) else _INI_SPACED_ASSIGN_RE
    text = outside_spans(text, aws_credential_process_keys(text), lambda t: ini_re.sub(_ini_sub, t))
    text = _NETRC_LINE_RE.sub(_netrc_sub, text)
    for pattern in _CREDENTIAL_STORE_RES:
        text = pattern.sub(_sub, text)
    return text
