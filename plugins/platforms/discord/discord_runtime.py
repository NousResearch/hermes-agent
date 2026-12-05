"""Resolve discord.py at call time: a failed import at startup must not stay failed.

``platform_registry`` installs discord.py on first use and connects to Discord afterwards, in the
same process ("Platform 'Discord' dependencies missing — attempting install" in the log). A module
whose body ran during that window cached ``discord = None`` in its globals, and ``sys.modules``
never re-runs a module body, so the name stayed dead for the rest of the process: the slash gate
raised ``AttributeError: 'NoneType' object has no attribute 'DMChannel'`` on every interaction
(Discord showed "The application did not respond") until the gateway was restarted.

Resolving through ``importlib`` here sees the installed module as soon as it lands, and nothing
caches a failure, so an early-imported module recovers on its next call.
"""
from __future__ import annotations

import importlib
from typing import Any


def discord_module() -> Any:
    """Return the imported ``discord`` module, or ``None`` while it cannot be imported."""
    try:
        return importlib.import_module("discord")
    except Exception:  # a partially initialized package raises more than ImportError
        return None


def is_channel(chan: Any, name: str) -> bool:
    """``isinstance(chan, discord.<name>)`` that still answers without discord.py.

    The class-name fallback matters for authorization: a DM misread as a guild channel takes the
    channel-allowlist path, where a missing channel id fails closed and rejects a user who is in
    fact authorized.
    """
    if chan is None:
        return False
    module = discord_module()
    cls = getattr(module, name, None) if module is not None else None
    if cls is not None:
        return isinstance(chan, cls)
    return type(chan).__name__ == name
