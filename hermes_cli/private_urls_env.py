"""``HERMES_ALLOW_PRIVATE_URLS`` across profiles and processes: what this process was started with, what a
Hermes process it starts may be given, and the notice to a served profile the launch ``.env`` line does not cover.

A value from systemd, Docker or the shell counts for every profile a gateway serves; a ``.env`` line counts
for its own profile. ``os.environ`` holds both after a dotenv load, so the start value is kept apart here.
"""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from typing import TypeVar

logger = logging.getLogger(__name__)

NAME = "HERMES_ALLOW_PRIVATE_URLS"
_Env = TypeVar("_Env", bound=MutableMapping[str, str])

# ``NAME`` -> its value (None: not set) before this process's first dotenv load; empty until that load.
_START_VALUE: dict[str, str | None] = {}
# Served profile homes already told that the launch profile's ``.env`` opt-in does not cover them.
_WARNED_HOMES: set[str] = set()


def record_start_value() -> None:
    """Keep the value this process was started with; the first dotenv load calls it before it publishes."""
    _START_VALUE.setdefault(NAME, os.environ.get(NAME))


def start_value() -> str | None:
    """The value this process was started with, whatever a dotenv load, a save, a reload or the config bridge
    published since. While no dotenv load has run ``os.environ`` answers: every entry point that serves
    profiles loads first."""
    return _START_VALUE[NAME] if NAME in _START_VALUE else os.environ.get(NAME)


def pass_on_start_value(env: _Env) -> _Env:
    """Give *env*, for a Hermes process this one starts, the value this process was started with, or none.
    The child takes what it inherits for its own start value, which every profile it serves shares; a
    ``.env`` value must not reach it that way. It loads its own profile's ``.env`` itself."""
    value = start_value()
    if value is None:
        env.pop(NAME, None)
    else:
        env[NAME] = value
    return env


def warn_launch_opt_in_not_shared(home: str) -> None:
    """Say once per served profile that the launch profile's ``.env`` opt-in does not cover it, and what
    to add: without this, a job of that profile only starts reporting a blocked address."""
    if home in _WARNED_HOMES or os.environ.get(NAME, "").strip().lower() not in {"true", "1", "yes"}:
        return
    _WARNED_HOMES.add(home)
    logger.warning(
        "HERMES_ALLOW_PRIVATE_URLS in the launch profile's .env applies to that profile only: private and "
        "LAN addresses stay blocked for the profile at %s. To allow them there, add "
        "HERMES_ALLOW_PRIVATE_URLS=true to its .env or security.allow_private_urls: true to its config.yaml.",
        home)
