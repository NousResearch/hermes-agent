"""Which profile a background process belongs to.

One gateway serves every profile from one process registry, and an API client picks its own session
id, so the same task id or session key can name a conversation in two profiles. They only count
within the profile whose conversation started the process.
"""

from __future__ import annotations

import os
from contextvars import ContextVar, Token
from typing import Any

from hermes_constants import hermes_home_key

_CONVERSATION_HOME: ContextVar[str] = ContextVar("hermes_process_conversation_home", default="")


def conversation_home_key() -> str:
    """The active profile's key, except in a subagent routed to another profile: its processes are the
    delegating conversation's, which shares its session key, takes handoffs and outlives it."""
    return _CONVERSATION_HOME.get() or hermes_home_key()


def pin_conversation_home() -> Token:
    """Keep the current :func:`conversation_home_key` while a profile route rebinds the home."""
    return _CONVERSATION_HOME.set(conversation_home_key())


def unpin_conversation_home(token: Token) -> None:
    _CONVERSATION_HOME.reset(token)


def started_in_this_profile(session: Any) -> bool:
    """False for a process another profile's conversation started. A process that recorded no profile
    (checkpointed by an older release, or an older in-memory object after an in-place update) is judged
    by its ids alone, and so is one whose recorded home is gone: a renamed profile keeps its jobs."""
    home = getattr(session, "owner_home", "")
    return home == conversation_home_key() or not os.path.isdir(home)  # "" is no directory either
