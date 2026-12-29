"""Which profile a background process belongs to.

One gateway serves every profile from one process registry, and an API client picks its own session
id, so the same task id or session key can name a conversation in two profiles. They only count
within the profile whose conversation started the process.

A profile is recorded as ``<device>:<inode>|<home key>``. The directory's id travels with a rename
and is checkpointed with the process, so a renamed profile still owns its processes once its old
name belongs to a new profile, also after a crash and in a managed worker.
"""

from __future__ import annotations

import os
from contextvars import ContextVar, Token
from typing import Any

from hermes_constants import hermes_home_key

_CONVERSATION_HOME: ContextVar[str] = ContextVar("hermes_process_conversation_home", default="")


def conversation_home() -> str:
    """The active profile's record, except where it is pinned: in a subagent routed to another profile
    (its processes are the delegating conversation's, which shares its session key, takes handoffs and
    outlives it) and in a background subagent (it outlives a rename of the profile that started it)."""
    if pinned := _CONVERSATION_HOME.get():
        return pinned
    key, directory = hermes_home_key(), ""
    try:
        found = os.stat(key)
        if found.st_ino:  # 0: this filesystem numbers no directories, so only the path can tell
            directory = f"{found.st_dev}:{found.st_ino}"
    except OSError:
        pass  # the home is gone (renamed under work that outlives it): judged by its path
    return f"{directory}|{key}"


def pin_conversation_home() -> Token:
    """Keep the current :func:`conversation_home` while a profile route rebinds the home, or while
    the profile's name may go to another directory."""
    return _CONVERSATION_HOME.set(conversation_home())


def unpin_conversation_home(token: Token) -> None:
    _CONVERSATION_HOME.reset(token)


def started_in_this_profile(session: Any) -> bool:
    """False for a process another profile's conversation started. A process that recorded no profile
    (checkpointed by an older release, or an older in-memory object after an in-place update) is judged
    by its ids alone, and so is one whose recorded home is gone: a renamed profile keeps its jobs."""
    theirs, _, home = getattr(session, "owner_home", "").partition("|")
    mine, _, here = conversation_home().partition("|")
    if home == here:  # unless another directory has the name now; a remount renumbers the device only
        same = not (theirs and mine) or theirs.rpartition(":")[2] == mine.rpartition(":")[2]
    else:
        same = bool(theirs) and theirs == mine  # one directory under a new name
    return same or not os.path.isdir(home)  # "" is no directory either
