"""Bitwarden Secrets Manager access-token pattern for agent.redact."""

import re

from agent.redaction.gates import BITWARDEN_GATE_RE

_BREAK = r"(?:\r?\n)?"
_HEX = r"[0-9a-fA-F]"
_KEY_CHAR = rf"(?:[A-Za-z0-9+/_-]|%{_BREAK}2{_BREAK}[BbFf])"
_KEY_PAD = rf"(?:=|%{_BREAK}3{_BREAK}[Dd])"
_COLON = rf"{_BREAK}(?::|%{_BREAK}3{_BREAK}[Aa])"


def _wrapped(char: str, count: int) -> str:
    """Exactly *count* of *char*, each of which may start a new line."""
    return f"(?:{_BREAK}{char}){{{count}}}"


# ``0.<uuid>.<client secret>:<base64 key>``. The whole shape is the rule: ``0.`` alone starts most version
# numbers and decimals. That is also why it is its own gated pass and not a key-prefix pattern, whose
# pre-gate would look for ``0`` in every text. A token glued to a word (``echo "${VAR:+set}${VAR:-unset}"``
# prints ``set0.<uuid>...``) or to a digit (``Bearer%200.<uuid>...``) is found too. The secret has to have its
# real length, 30: a backup's name or an image tag can hold a time stamp or a hash behind the UUID.
# The program that prints a token may wrap it at any column. Only a whole token, its key of 16 bytes in base64
# included, is followed across a line break: in a listing, a shorter name behind the UUID and the first words of
# the next lines can add up to 30 characters.
_BITWARDEN_ACCESS_TOKEN_RE = re.compile(
    "0" + _wrapped(r"\.", 1) + _wrapped(_HEX, 8) + _wrapped("-", 1)
    + f"(?:{_wrapped(_HEX, 4)}{_wrapped('-', 1)}){{3}}" + _wrapped(_HEX, 12) + _wrapped(r"\.", 1)
    + f"(?:{_wrapped('[A-Za-z0-9]', 30)}{_COLON}{_wrapped(_KEY_CHAR, 22)}{_wrapped(_KEY_PAD, 2)}"
    + f"|{_BREAK}[A-Za-z0-9]{{30}}(?:(?::|%3[Aa])(?:{_KEY_CHAR}|{_KEY_PAD}){{16,}}|(?![A-Za-z0-9])))")


def contains_bitwarden_token(text: str) -> bool:
    """True when *text* holds a Bitwarden Secrets Manager access token."""
    return "-" in text and BITWARDEN_GATE_RE.search(text) is not None and _BITWARDEN_ACCESS_TOKEN_RE.search(text) is not None


def mask_bitwarden_tokens(text: str, mask) -> str:
    """*text* with every Bitwarden Secrets Manager access token replaced by ``mask(token)``."""
    if "-" not in text or BITWARDEN_GATE_RE.search(text) is None:
        return text
    return _BITWARDEN_ACCESS_TOKEN_RE.sub(lambda m: mask(m.group()), text)
