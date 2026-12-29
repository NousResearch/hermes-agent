"""The copy of a flagged command that the smart-approval reviewer reads, with credential values masked.

``redact_sensitive_text`` is made for display: it reads ``DB_PASSWORD=x;next`` or ``--password "$(next)"`` as
one long value, so its output can lack something that will run. The reviewer decides on this copy, so here only
single words that look like credentials are masked, and every operator, quote, expansion, path and name stays.
A short or dictionary-word password is therefore left as it is.
"""

import re
from collections import Counter
from string import ascii_letters, digits
from urllib.parse import unquote_plus

from agent.redact import (
    _OPAQUE_PATH_SEGMENT_RE, _is_sensitive_url_param, _looks_like_opaque_credential, _redact_exact_values,
    contains_secret_prefix, redact_sensitive_text,
)

# A word: a run without blanks, quotes, or a character that can start a command, an expansion or a call.
_WORD_RE = re.compile(r"""[^\s;&|<>(){}`$"'\\]{8,}+""")
_NAME_RE = re.compile(r"-{0,2}[\w.\-]{1,100}+[=:](?=[^=:])")
# A query or fragment parameter, wherever its URL is quoted; not a call.
_PARAM_RE = re.compile(r"""([?#&])([\w.~%\-\[\]]{1,100}+)=([^\s;&|<>(){}`$"'\\#]++)(?!\()""")
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{24,}+={0,2}")
_SEGMENT_END_RE = re.compile(r"[/+]|\b[0-9a-f]{7,}+\b")  # a hash in a path (``builds/<commit>/out``) says nothing
_NAME_PART_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def _is_random_base64(value: str) -> bool:
    """A key whose base64 happens to hold ``/``: inside its segments, case and digits change about every second
    character. A path such as ``Users/Ann/Projects2024`` or ``en/US/v2/2026/12`` hardly changes inside a segment."""
    changes = sum(len(_NAME_PART_RE.findall(segment)) - 1 for segment in _SEGMENT_END_RE.split(value) if segment)
    return _BASE64_RE.fullmatch(value) is not None and 4 * changes >= len(value)


def _is_credential(value: str) -> bool:
    if contains_secret_prefix(value):
        return True
    if "/" in value and not (any(map(_OPAQUE_PATH_SEGMENT_RE.fullmatch, value.split("/"))) or _is_random_base64(value)):
        return False  # a path: the reviewer needs to see what the command touches
    return bool(re.search(r"[A-Z0-9]", value)) and _looks_like_opaque_credential(value)


def _mask_param(m: "re.Match[str]") -> str:
    """``?api_key=<key>`` without the key. ``?code=rm+-rf`` or ``?key=https://host`` tells what the request does: kept."""
    value = unquote_plus(m[3])
    if _is_sensitive_url_param(m[2]) and re.fullmatch(r"[\w.~/+=\-]+", value) and _is_credential(value):
        return f"{m[1]}{m[2]}=***"
    return m[0]


def _mask_url(word: str) -> str:
    """*word* without the userinfo, token or webhook secret of its URL. The URL is read apart from the name in front
    of it, and without the assignment rules: ``AUTH_URL=https://host/x`` is a destination, not a secret."""
    before = word[:word.index("://")]
    start = len(before.rstrip("+-." + ascii_letters + digits))
    return "".join(redact_sensitive_text(part, force=True, code_file=True, keep_phone_numbers=True)
                   for part in (word[:start], word[start:]))


def mask_for_review(command: str) -> str:
    """*command* with each credential word replaced by ``***``. Works whatever ``security.redact_secrets`` says."""
    command = _redact_exact_values(command)  # vault values never reach a model, whatever they look like
    command = _PARAM_RE.sub(_mask_param, command)
    shown = redact_sensitive_text(command, force=True, keep_phone_numbers=True)
    if shown == command:
        return command

    written, still_shown = (Counter(_WORD_RE.findall(text)) for text in (command, shown))

    def _mask(m: "re.Match[str]") -> str:
        word = m.group()
        if "://" in word:
            return _mask_url(word)
        name = _NAME_RE.match(word)
        start = name.end() if name else 0
        if command.startswith("(", m.end()) or not _is_credential(word[start:]):
            return word  # a call is code, not a value
        return word if still_shown[word] >= written[word] else f"{word[:start]}***"

    return _WORD_RE.sub(_mask, command)
