"""The copy of a flagged command that the smart-approval reviewer reads, with credential values masked.

``redact_sensitive_text`` is made for display: it reads ``DB_PASSWORD=x;next`` or ``--password "$(next)"`` as
one long value, so its output can lack something that will run. The reviewer decides on this copy, so here only
single words that look like credentials are masked, and every operator, quote, expansion, path and name stays.
A short or dictionary-word password is therefore left as it is.
"""

import re
from collections import Counter

from agent.redact import (
    _OPAQUE_PATH_SEGMENT_RE, _looks_like_opaque_credential, _redact_exact_values, contains_secret_prefix,
    redact_sensitive_text,
)

# A word: a run without blanks, quotes, or a character that can start a command, an expansion or a call.
_WORD_RE = re.compile(r"""[^\s;&|<>(){}`$"'\\]{8,}+""")
_NAME_RE = re.compile(r"-{0,2}[\w.\-]{1,100}+[=:](?=[^=:])")


def _is_credential(value: str) -> bool:
    if contains_secret_prefix(value):
        return True
    if "/" in value and not any(map(_OPAQUE_PATH_SEGMENT_RE.fullmatch, value.split("/"))):
        return False  # a path: the reviewer needs to see what the command touches
    return bool(re.search(r"[A-Z0-9]", value)) and _looks_like_opaque_credential(value)


def mask_for_review(command: str) -> str:
    """*command* with each credential word replaced by ``***``. Works whatever ``security.redact_secrets`` says."""
    command = _redact_exact_values(command)  # vault values never reach a model, whatever they look like
    shown = redact_sensitive_text(command, force=True, keep_phone_numbers=True)
    if shown == command:
        return command

    written, still_shown = (Counter(_WORD_RE.findall(text)) for text in (command, shown))

    def _mask(m: "re.Match[str]") -> str:
        word = m.group()
        if "://" in word:  # only the userinfo or token part goes; the host stays
            return redact_sensitive_text(word, force=True, keep_phone_numbers=True)
        name = _NAME_RE.match(word)
        start = name.end() if name else 0
        if command.startswith("(", m.end()) or not _is_credential(word[start:]):
            return word  # a call is code, not a value
        return word if still_shown[word] >= written[word] else f"{word[:start]}***"

    return _WORD_RE.sub(_mask, command)
