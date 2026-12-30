"""Credentials that had a registered value inside them.

The registered exact values (a filled password or card field, a secret-source value) are replaced first, wherever
they occur. A short one, such as a card's expiry month, also occurs by chance inside an unrelated API key. The
placeholder then splits the key, no pattern recognises the halves, and they were shown.
"""

import re
from collections.abc import Callable, Iterable

from agent.redact_control_split import _iter_with_swallowed, _union
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE
from agent.redact_vault_values import REDACTED_VAULT_VALUE

_PLACEHOLDER = f"(?:{re.escape(REDACTED_VAULT_VALUE)}|{re.escape(REDACTED_SECRET_SOURCE_VALUE)})"
_PLACEHOLDER_RE = re.compile(_PLACEHOLDER)
# Zhipu's ``id.secret`` with the id registered: its pattern wants exactly 32 hex digits, which nothing can stand in for.
_AFTER_KEY_ID_RE = re.compile(rf"({_PLACEHOLDER}\.[A-Za-z0-9]{{16,}})(?![A-Za-z0-9_-]|\.[A-Za-z0-9_-])")
_MIN_SHOWN_CHARS = 16  # characters of a key besides the placeholder
_VALUE_GOES_ON_RE = re.compile(rf"{_PLACEHOLDER}[A-Za-z0-9_+-]{{8,}}")


def goes_on_after_placeholder(value: str) -> bool:
    """Whether *value* is a placeholder with the rest of a credential attached, not a masked value."""
    return _VALUE_GOES_ON_RE.match(value) is not None


def mask_keys_around_values(text: str, mask: Callable[[str], str],
                            patterns: Iterable[tuple[re.Pattern[str], Callable[[re.Match[str]], bool] | None]]) -> str:
    """Mask each credential one of *patterns* (key in group 1, with a rule for matches to leave out) finds when
    the placeholders in *text* count as key characters. Credentials without one are left to the ordinary passes."""
    if "»" not in text:
        return text
    placeholders = [m.span() for m in _PLACEHOLDER_RE.finditer(text)]
    if not placeholders:
        return text
    # Digits of the same length, so that positions in both texts agree.
    probe = _PLACEHOLDER_RE.sub(lambda m: "0" * len(m[0]), text)
    keys = [(*m.span(1), True) for pattern, skip in patterns for m in _iter_with_swallowed(pattern, probe)
            if skip is None or not skip(m)]
    keys += [(*m.span(1), True) for m in _AFTER_KEY_ID_RE.finditer(text)]
    out, pos = [], 0
    # The union takes in the whole placeholder where a pattern of fixed length ends inside one.
    for start, end, no_placeholder in _union(keys + [(*span, False) for span in placeholders]):
        # The placeholder is longer than most values: ``sk-<value>.md`` is no key.
        if not no_placeholder and len(_PLACEHOLDER_RE.sub("", text[start:end])) >= _MIN_SHOWN_CHARS:
            out += [text[pos:start], mask(text[start:end])]
            pos = end
    return "".join(out) + text[pos:]
