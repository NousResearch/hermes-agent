"""Keeps a vault CLI's own credentials out of the error text Hermes shows for it."""

from __future__ import annotations

import re
from typing import Mapping

from agent.secret_sources.base import scrub_ansi
from utils.text import strip_ansi

# Child-env names holding what a vault CLI signs in with (plus every ``OP_SESSION_*``).
_CLI_AUTH_ENV = frozenset({"BWS_ACCESS_TOKEN", "OP_SERVICE_ACCOUNT_TOKEN", "OP_CONNECT_TOKEN"})
_C1_RE = re.compile(r"[\x80-\x9f]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def mask_cli_auth(text: str, child_env: Mapping[str, str]) -> str:
    """Helper-CLI error text without the credentials the child was given in ``child_env``.

    Control sequences go first: one inside an echoed token would hide it from the exact match, and
    the display's own control stripping would then join the token up again. Mask before shortening,
    or a cut token no longer matches. Under 8 characters is no real token, only a common substring."""
    # An 8-bit control is ESC plus a letter in one character; spelled out, both strippers know it.
    text = _C1_RE.sub(lambda c1: "\x1b" + chr(ord(c1[0]) - 0x40), text)
    # scrub_ansi first: it drops an unterminated OSC whole, where strip_ansi leaves the body behind.
    text = _CONTROL_RE.sub("", strip_ansi(scrub_ansi(text)))
    values = {value.strip() for name, value in child_env.items()
              if name in _CLI_AUTH_ENV or name.startswith("OP_SESSION_")}
    for value in sorted(values, key=len, reverse=True):
        if len(value) >= 8:
            text = text.replace(value, "***")
    return text
