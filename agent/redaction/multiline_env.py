"""``NAME="..."`` assignments whose quoted secret spans several lines."""

from __future__ import annotations

import re
from typing import Callable

_SECRET_ENV_NAMES = r"(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PW|CREDENTIAL|AUTH)"
# The single-line rule's ``\S+`` stops at the first line and leaves the rest of the secret visible.
# A blank line, a line that is itself ``NAME=``, or a "closing" quote in
# the middle of a line (``doesn't``) means the quote never closed and what follows is ordinary text.
_VALUE_NEWLINE = r"\n(?![ \t]*(?:\r?\n|(?:export[ \t]+)?\w+=))"
_ENV_ASSIGN_MULTILINE_RE = re.compile(
    rf"([A-Z0-9_]{{0,50}}{_SECRET_ENV_NAMES}[A-Z0-9_]{{0,50}})\s*=\s*"
    rf"(?:\"(?=[^\"\n]*\n)((?:\\.|{_VALUE_NEWLINE}|[^\"\n\\]){{1,8192}}+)\""
    rf"|'(?=[^'\n]*\n)((?:{_VALUE_NEWLINE}|[^'\n]){{1,8192}}+)')(?=[ \t]*(?:[\r\n;&|)#]|\Z))")


def redact_multiline_env(text: str, mask: Callable[[str], str], should_redact: Callable[..., bool]) -> str:
    """Mask each such value through its closing quote; *should_redact* is the shared key/value gate."""
    def _sub(m: re.Match[str]) -> str:
        quote, value = ('"', m[2]) if m[2] else ("'", m[3])
        return f"{m[1]}={quote}{mask(value)}{quote}" if should_redact(m[1], value, check_keyword=True) else m[0]

    return _ENV_ASSIGN_MULTILINE_RE.sub(_sub, text)
