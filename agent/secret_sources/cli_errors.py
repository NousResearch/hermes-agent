"""Keeps a vault CLI's own credentials out of the error text Hermes shows for it."""

from __future__ import annotations

import re
from typing import Mapping

# Child-env names holding what a vault CLI signs in with (plus every ``OP_SESSION_*``).
_CLI_AUTH_ENV = frozenset({"BWS_ACCESS_TOKEN", "OP_SERVICE_ACCOUNT_TOKEN", "OP_CONNECT_TOKEN"})
# Not after another character from U+0080 to U+00FF: there it is the tail of a character encoded
# twice (a curly quote ends in U+009D). U+009C is exempt: a sequence may follow one it ended.
_C1_RE = re.compile(r"\x9c|(?<![\x80-\x9b\x9d-\xff])[\x80-\x9f]")
# One pass, longest form first: the shared strippers each know part of this, and run in turn the
# first breaks up a nested sequence for the second. Strings end at the line, so a stray start
# cannot take the error's later lines with it.
_SEQUENCE_RE = re.compile(
    r"\x1b(?:"
    r"\[[0-?]*[ -/]*[@-~]"                # CSI
    r"|\][^\r\n]*?(?:\x07|\x1b\\)"        # OSC
    r"|[PX^_][^\r\n]*?\x1b\\"             # DCS, SOS, PM, APC
    r"|\][^\x07\x1b\r\n]*"                # OSC cut short
    r"|[ -/]+[0-~]|[0-~]"                 # charset and other short escapes
    r")"
)
# Also takes a lone ESC, such as one right before another sequence.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def mask_cli_auth(text: str, child_env: Mapping[str, str]) -> str:
    """Helper-CLI error text without the credentials the child was given in ``child_env``.

    Control sequences go first: one inside an echoed token would hide it from the exact match, and
    the display's own control stripping would then join the token up again. Mask before shortening,
    or a cut token no longer matches. Under 8 characters is no real token, only a common substring."""
    # An 8-bit control is ESC plus a letter in one character; spelled out, one pattern covers both.
    text = _C1_RE.sub(lambda c1: "\x1b" + chr(ord(c1[0]) - 0x40), text)
    text = _CONTROL_RE.sub("", _SEQUENCE_RE.sub("", text))
    values = {value.strip() for name, value in child_env.items()
              if name in _CLI_AUTH_ENV or name.startswith("OP_SESSION_")}
    for value in sorted(values, key=len, reverse=True):
        if len(value) >= 8:
            text = text.replace(value, "***")
    return text
