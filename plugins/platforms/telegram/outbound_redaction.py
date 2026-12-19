"""Operator-configured masking for Telegram presentation text."""

import re
from functools import lru_cache

_KEY = "outbound_redact_patterns"
_REPLACEMENT = "REDACTED"


def outbound_patterns(extra: dict) -> tuple[re.Pattern[str], ...]:
    values = extra.get(_KEY, [])
    if not isinstance(values, list) or not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"Telegram {_KEY} must be a list of non-empty patterns")
    return _compile(tuple(values))


@lru_cache(maxsize=32)
def _compile(values: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    try:
        return tuple(re.compile(value) for value in values)
    except re.error:
        raise ValueError(f"Telegram {_KEY} contains an invalid regex") from None


def mask_outbound_text(text: str, patterns: tuple[re.Pattern[str], ...]) -> str:
    for pattern in patterns:
        text = pattern.sub(_REPLACEMENT, text)
    return text
