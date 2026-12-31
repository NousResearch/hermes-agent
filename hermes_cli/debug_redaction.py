"""Fail-closed redaction for text and structures leaving debug/support flows."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from agent.redact import (
    _SENSITIVE_QUERY_PARAMS,
    REDACTION_UNAVAILABLE,
    _canonical_url_param_name,
    redact_sensitive_text,
)
from agent.redact_headers import SECRET_HEADER_NAME_LIST
from agent.redact_secret_sources import _MIN_VALUE_CHARS, _Applied, _exact_forms
from agent.redaction.as_read import as_read
from agent.secret_scope import build_profile_secret_scope
from hermes_constants import get_hermes_home

_REDACTED = "[REDACTED]"
# Reads as part of a key, so the pattern passes still mask what is written directly beside it.
_REDACTED_CONFIGURED = "REDACTED-ENV-VALUE"
_TOKEN_RE = re.compile(r"[\w.-]+|[^\w.-]")
_EMAIL_ADDRESS_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@"
    # systemd template instances (user@1000.service) are not addresses; .target is a real TLD.
    r"(?![A-Za-z0-9.-]+\.(?:service|slice|scope|socket|mount|timer)(?![A-Za-z0-9._%+-]))"
    r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9._%+-])"
)

# Support uploads are a strict opt-in surface: agent.redact's query-param names
# plus a few support-only extras, compared by compact name so snake_case,
# kebab-case and camelCase match without widening ordinary tool-output redaction.
_SENSITIVE_URL_PARAM_NAMES = frozenset(
    "".join(ch for ch in name if ch.isalnum()) for name in _SENSITIVE_QUERY_PARAMS
) | {
    "authtoken",
    "privatekey",
    "secretkey",
    "sessiontoken",
    "ticket",
    "wsticket",
    "xamzsecuritytoken",
    "securitytoken",
}
_RAW_URL_PARAM_RE = re.compile(
    r"(?P<sep>[?#&;])(?P<key>[A-Za-z0-9_.~+%\-]+)="
    r"(?P<value>[^?#&;\s\"'<>]*)"
)
# ``%25`` prefixes the double-encoded forms (``%253F``/``%2526``/``%253D``) that a
# URL nested inside an already-encoded redirect value carries.
_ENCODED_URL_SEP = r"%(?:25)?(?:3f|23|26|3b)"
_ENCODED_URL_PARAM_RE = re.compile(
    rf"(?P<sep>{_ENCODED_URL_SEP})"
    rf"(?P<key>(?:(?!%(?:25)?3d|{_ENCODED_URL_SEP})[^\s\"'<>]){{1,160}}?)"
    r"(?P<eq>%(?:25)?3d|=)"
    r"(?P<value>.*?)"
    rf"(?={_ENCODED_URL_SEP}|[\s\"'<>]|$)",
    re.IGNORECASE,
)

_SENSITIVE_HEADER_NAMES = (
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-hermes-session-token",
    *SECRET_HEADER_NAME_LIST,
)
_HEADER_NAME_PATTERN = "|".join(re.escape(name) for name in _SENSITIVE_HEADER_NAMES)
_QUOTED_HEADER_RE = re.compile(
    rf"(?P<prefix>['\"]?(?:{_HEADER_NAME_PATTERN})['\"]?\s*[:=]\s*)"
    r"(?P<quote>['\"])(?P<value>.*?)(?P=quote)",
    re.IGNORECASE,
)
# A key may carry inner colons (``sk-abc:xyz``, ``user:pass``); a trailing colon
# is prose punctuation (``see: docs``). A letters-only word (``docs``, ``Note``,
# ``HTTP``) is prose rather than a key: keys mix case, digits or symbols. The
# word test is case-sensitive even inside the IGNORECASE regexes below. A
# single-case run of 20+ letters is no English word, so it is a key.
_KEY_CHARS = r"A-Za-z0-9._~+/\-"
# One key-end boundary shared by "is it a key" and "is it a word" so they cannot drift.
_KEY_END = rf"(?![{_KEY_CHARS}=]|:[{_KEY_CHARS}])"
_KEY = rf"[{_KEY_CHARS}]+(?::[{_KEY_CHARS}]+)*=*{_KEY_END}"
_NOT_WORD = rf"(?!(?-i:[A-Z]?[a-z]{{1,19}}|[A-Z]{{1,19}}){_KEY_END})"
# agent.redact masks the scheme of ``x-api-key: Basic <key>`` to ``***`` and
# keeps the key, so ``***`` is a scheme too and the key is the value when it
# is 8+ key chars (any case, letters-only included: fail closed), key-shaped
# (not a word; 4+ chars before any colon, or 6+ mixing letters and digits) or
# a short word ending the header (``Basic short``). Shorter prose after a
# masked value stays.
_SCHEME = (
    r"(?:Bearer|Basic|Digest)\s+|\*\*\*[ \t]+"
    rf"(?=[{_KEY_CHARS}]{{8,}}=*(?![{_KEY_CHARS}=])|{_NOT_WORD}(?=[^\s:]{{4}}|(?=\S*[A-Za-z])(?=\S*[0-9])\S{{6}}){_KEY}|[A-Za-z]{{4,7}}[ \t]*(?:[\r\n'\",;}}\]]|$))"
    rf"(?!(?:{_HEADER_NAME_PATTERN})\b\s*[:=])"
)
_BARE_HEADER_RE = re.compile(
    rf"(?P<prefix>\b(?:{_HEADER_NAME_PATTERN})\b\s*[:=]\s*)"
    rf"(?P<value>(?>(?:{_SCHEME})?)(?!\[REDACTED\])[^\s,}}\]]+)",
    re.IGNORECASE,
)

_SECRET_ARG_FLAG = (
    r"--(?:api[-_]?key|access[-_]?token|refresh[-_]?token|id[-_]?token|"
    r"auth[-_]?token|client[-_]?secret|private[-_]?key|secret[-_]?key|"
    r"password|passwd|credential|token|secret)"
)
_QUOTED_ARGV_RE = re.compile(
    rf"(?P<flag_quote>['\"])(?P<flag>{_SECRET_ARG_FLAG})(?P=flag_quote)"
    r"(?P<sep>\s*,\s*)"
    r"(?P<value_quote>['\"])(?P<value>.*?)(?P=value_quote)",
    re.IGNORECASE,
)
_ARG_EQUALS_RE = re.compile(
    rf"(?P<flag>{_SECRET_ARG_FLAG})(?P<sep>\s*=\s*)"
    r"(?P<quote>['\"]?)(?!\[REDACTED\])(?P<value>[^\s,}\]'\"]+)(?P=quote)",
    re.IGNORECASE,
)
_ARG_OPERAND_RE = re.compile(
    rf"(?P<flag>{_SECRET_ARG_FLAG})(?P<sep>\s+)"
    r"(?P<quote>['\"]?)(?!\[REDACTED\])(?P<value>[^\s,}\]'\"]+)(?P=quote)",
    re.IGNORECASE,
)
_HEADER_ARGV_RE = re.compile(
    r"(?P<head_quote>['\"])--header(?P=head_quote)\s*,\s*"
    rf"(?P<name_quote>['\"])(?P<name>{_HEADER_NAME_PATTERN})(?P=name_quote)\s*,\s*"
    r"(?:(?P<scheme_quote>['\"])(?P<scheme>Bearer|Basic|Digest)(?P=scheme_quote)\s*,\s*)?"
    r"(?P<value_quote>['\"])(?P<value>.*?)(?P=value_quote)",
    re.IGNORECASE,
)
_PLAIN_HEADER_ARG_RE = re.compile(
    rf"(?P<prefix>--header\s+(?:{_HEADER_NAME_PATTERN})\s+)"
    rf"(?>(?:{_SCHEME})?)(?!\[REDACTED\])(?P<value>[^\s,}}\]]+)",
    re.IGNORECASE,
)
_SUPPORT_BEARER_RE = re.compile(
    # Free text has no header boundary to stop at: consume the whole value,
    # inner ``=`` padding included (``abcd1234==x``), not just a key-shaped prefix.
    # An RFC 6750/7235 challenge (``Bearer realm="api"``, ``Bearer error=...``)
    # is auth-params, not a token: only a known param name stays, so a key-shaped
    # ``<letters>="..."`` is still scrubbed (fail closed).
    rf"(?P<prefix>\bBearer\s+|\bBasic\s+{_NOT_WORD})"
    r"(?!(?:realm|scope|error|error_description|error_uri)=)"
    rf"(?=[^\s]{{8}})"
    rf"[{_KEY_CHARS}=]+(?::[{_KEY_CHARS}=]+)*",
    re.IGNORECASE,
)

# Bare ``key=value`` / ``key: value`` anywhere in a line (``db password=<v>``, ``"secret": "<v>"``).
# agent.redact masks these only at line start or for env-shaped names, and keeps a head/tail preview
# of long values; a support upload must drop the whole value. The key is a whole word whose LAST
# segment is a secret name, so ``token_count``, ``tokens``, ``max_tokens``, ``secret_scope``,
# ``password_reset`` and ``passwordless`` are not keys. ``--password=`` argv flags are the argv
# rule's (a leading ``-`` is not a key start).
_SECRET_KEY_CORE = (
    r"(?:password|passwd|passphrase|pwd|secret|client[_-]?secret|secret[_-]?key|token|"
    r"access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|session[_-]?token|"
    r"api[_-]?key|private[_-]?key)"
)
# A quoted value runs to its OWN closing quote (the other quote and backslash escapes inside it are
# part of the value: ``password="can't guess"``); an unterminated one is masked to the line end.
_SECRET_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-])(?P<kq>[\"']?)"
    rf"(?P<key>(?:[A-Za-z0-9]+[_.\-])*{_SECRET_KEY_CORE})(?![A-Za-z0-9_])(?P=kq)"
    r"(?P<sep>[ \t]*[:=][ \t]*)"
    r"(?:(?P<vq>[\"'])(?P<qvalue>(?:\\.|(?!(?P=vq))[^\\\r\n])*)(?P=vq)|(?P<value>[\"'][^\r\n]*|[^\s,;&}\]\"']+))",
    re.IGNORECASE,
)
# A value that names no secret: empties, null-likes, an already-masked value, a parenthesised
# note (``(not set)``), a ``${VAR}`` / ``<placeholder>`` reference.
_NOT_A_SECRET_VALUE_RE = re.compile(
    r"(?:none|null|nil|true|false|undefined|unset|set)\Z|\*\*\*|\[REDACTED|[(<]|\$\{?[A-Za-z_]",
    re.IGNORECASE,
)


def _redact_secret_assignments(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        quoted = match.group("vq") is not None
        value = match.group("qvalue") if quoted else match.group("value")
        if not value or _NOT_A_SECRET_VALUE_RE.match(value):
            return match.group(0)
        # ``PWD=/home/me`` in an environment dump is the working directory, not a password.
        if match.group("key").lower() == "pwd" and value[:1] in "/~":
            return match.group(0)
        q = match.group("vq") or ""
        return f"{match.group('kq')}{match.group('key')}{match.group('kq')}{match.group('sep')}{q}{_REDACTED}{q}"

    return _SECRET_ASSIGN_RE.sub(_sub, text)


def _decoded_compact_name(value: object) -> str:
    return "".join(ch for ch in _canonical_url_param_name(str(value or "")) if ch.isalnum())


def _redact_url_params(text: str) -> str:
    def _raw_sub(match: re.Match[str]) -> str:
        if _decoded_compact_name(match.group("key")) not in _SENSITIVE_URL_PARAM_NAMES:
            return match.group(0)
        return f"{match.group('sep')}{match.group('key')}=***"

    def _encoded_sub(match: re.Match[str]) -> str:
        if _decoded_compact_name(match.group("key")) not in _SENSITIVE_URL_PARAM_NAMES:
            return match.group(0)
        eq = match.group("eq")
        star = f"{eq[:-2]}2A" if eq != "=" else "*"  # %2A, or %252A when double-encoded
        return f"{match.group('sep')}{match.group('key')}{eq}{star * 3}"

    # Running until stable handles a raw URL nested inside another query value
    # without recursive parsing. The pass cap keeps malformed input bounded.
    for _ in range(4):
        redacted = _ENCODED_URL_PARAM_RE.sub(_encoded_sub, _RAW_URL_PARAM_RE.sub(_raw_sub, text))
        if redacted == text:
            break
        text = redacted
    return text


def _redact_headers_and_argv(text: str) -> str:
    text = _QUOTED_HEADER_RE.sub(
        lambda match: f"{match.group('prefix')}{match.group('quote')}{_REDACTED}{match.group('quote')}",
        text,
    )
    text = _BARE_HEADER_RE.sub(lambda match: f"{match.group('prefix')}{_REDACTED}", text)
    text = _HEADER_ARGV_RE.sub(
        lambda match: (
            f"{match.group('head_quote')}--header{match.group('head_quote')}, "
            f"{match.group('name_quote')}{match.group('name')}{match.group('name_quote')}, "
            + (
                f"{match.group('scheme_quote')}{match.group('scheme')}{match.group('scheme_quote')}, "
                if match.group("scheme")
                else ""
            )
            + f"{match.group('value_quote')}{_REDACTED}{match.group('value_quote')}"
        ),
        text,
    )
    text = _QUOTED_ARGV_RE.sub(
        lambda match: (
            f"{match.group('flag_quote')}{match.group('flag')}{match.group('flag_quote')}"
            f"{match.group('sep')}{match.group('value_quote')}{_REDACTED}{match.group('value_quote')}"
        ),
        text,
    )
    text = _ARG_EQUALS_RE.sub(
        lambda match: f"{match.group('flag')}{match.group('sep')}{match.group('quote')}{_REDACTED}{match.group('quote')}",
        text,
    )
    text = _ARG_OPERAND_RE.sub(
        lambda match: f"{match.group('flag')}{match.group('sep')}{match.group('quote')}{_REDACTED}{match.group('quote')}",
        text,
    )
    text = _PLAIN_HEADER_ARG_RE.sub(
        lambda match: f"{match.group('prefix')}{_REDACTED}", text
    )
    return _SUPPORT_BEARER_RE.sub(
        lambda match: f"{match.group('prefix')}{_REDACTED}", text
    )


@as_read
def _redact_exact(text: str, secrets: tuple[str, ...]) -> str:
    spans = []
    for secret in secrets:
        at = text.find(secret)
        while at >= 0:
            spans.append((at, at + len(secret)))
            at = text.find(secret, at + 1)
    out, done = [], 0
    for start, end in sorted(spans):  # overlapping values become one mask
        if start >= done:
            out += [text[done:start], _REDACTED_CONFIGURED]
        done = max(done, end)
    return "".join([*out, text[done:]])


def _configured_secrets() -> tuple[str, ...]:
    """The current profile's configured values that look like secrets, longest first. Ordinary settings
    (paths, model names) stay readable: support needs them. Read per call and never registered, so
    nothing outside support text is masked by them."""
    return _exact_forms(_Applied(build_profile_secret_scope(get_hermes_home()), _MIN_VALUE_CHARS))


def _redact_patterns(text: str) -> str:
    text = redact_sensitive_text(text, force=True, redact_url_credentials=True)
    text = _redact_url_params(text)
    text = _redact_headers_and_argv(text)
    text = _redact_secret_assignments(text)
    return _EMAIL_ADDRESS_RE.sub("[REDACTED_EMAIL]", text)


def _shown_in_both(first: str, last: str) -> str:
    """What two redactions of one text both show, so nothing that either of them hides."""
    a, b = first.split("\n"), last.split("\n")
    if len(a) != len(b):  # a value over several lines became one: only whole lines can be compared
        return _join_common(first.splitlines(keepends=True), last.splitlines(keepends=True))
    return "\n".join(
        x if x == y else _join_common(_TOKEN_RE.findall(x), _TOKEN_RE.findall(y)) for x, y in zip(a, b)
    )


def _join_common(first: list[str], last: list[str]) -> str:
    out = []
    for op, i, j, _, _ in SequenceMatcher(None, first, last).get_opcodes():
        gap = "".join(first[i:j])
        if op != "equal":
            gap = (_REDACTED_CONFIGURED if _REDACTED_CONFIGURED in gap else "***") + "\n" * gap.endswith("\n")
        out.append(gap)
    return "".join(out)


def redact_debug_support_text(value: object, *, max_chars: int | None = None) -> str:
    """Strictly scrub one debug/support value, then apply an optional character cap.

    This is deliberately stricter than ordinary model/tool output: support text is
    leaving the process for a human or remote diagnostics store. Any redactor
    failure returns the shared fail-closed sentinel rather than the original.
    """
    text = "" if value is None else str(value)
    if not text:
        return text
    try:
        secrets = _configured_secrets()
        exact, masked = _redact_exact(text, secrets), _redact_patterns(text)
        if exact != text:
            # Neither order is enough alone. A pattern can mask a part of a value, and the rest no longer
            # matches it; a value can be the field name or key prefix that a pattern looks for.
            masked = _shown_in_both(_redact_patterns(exact), _redact_exact(masked, secrets))
    except Exception:
        return REDACTION_UNAVAILABLE
    return masked[:max_chars] if max_chars is not None else masked
