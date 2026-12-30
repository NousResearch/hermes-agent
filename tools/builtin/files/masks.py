"""Masks in the text a patch looks for.

File reads and command output show a mask where the redactor hid a value. An agent that copies such a
line sends the mask as part of the text to find. The precise matching strategies cannot place it, but a
similarity match accepts the real line and the replacement then writes the mask over the hidden value.
"""

import re
from collections import Counter
from typing import Optional

HIDDEN_VALUE_PREFIX = "The text to find contains "

# What agent/redact*.py emit: ``***``, ``«redacted:…»`` / ``«redacted-secret»``, ``[REDACTED PRIVATE KEY]``
# and ``9f8e7d...b1a0`` (four or six characters, then four), but not a spread: ``fn(...args)``.
_MASK_RE = re.compile(r"""\*{3,}|«redacted[^»\n]*»|\[REDACTED[^\]\n]*\]|[^\s"'`]{4,6}(?<![(\[{,])\.{3}[^\s"'`]{4}""")


def _masks(text: str) -> "Counter[str]":
    # A longer run of stars is a banner, or a mask that touches another star: one mark either way.
    return Counter("***" if mask.startswith("***") else mask for mask in _MASK_RE.findall(text))


def hidden_value_error(search: str, content: str, *, by_line: bool = False) -> Optional[str]:
    """Error text when ``search`` shows a mask that ``content`` does not hold, else None. ``by_line``:
    ``content`` is a region matched line for line, and a mask on another line of it proves nothing."""
    if not _MASK_RE.search(search):
        return None
    pairs = zip(search.split("\n"), content.split("\n")) if by_line else [(search, content)]
    for shown, actual in pairs:
        for mask in _masks(shown) - _masks(actual):
            return (f"{HIDDEN_VALUE_PREFIX}{mask}, a mask shown in place of a hidden value; the file does not "
                    "hold that text there. Nothing was changed. Patch a smaller part that leaves the hidden value out.")
    return None
