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
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home, hermes_home_key

_CONVERSATION_HOME: ContextVar[str] = ContextVar("hermes_process_conversation_home", default="")


def _directory_id(home: str) -> str:
    """``<device>:<inode>``, or "" where there is none to compare: the home is gone (renamed under work
    that outlives it), or this filesystem numbers no directories (inode 0). Only the path can tell then."""
    try:
        found = os.stat(home)
    except OSError:
        return ""
    return f"{found.st_dev}:{found.st_ino}" if found.st_ino else ""


def _same_inode(left: str, right: str) -> bool:
    """Whether two ids of one path are one directory; a remount renumbers the device only."""
    return left.rpartition(":")[2] == right.rpartition(":")[2]


def profile_record(home: str | Path | None = None) -> str:
    """The record of the profile at ``home`` (default: the active one)."""
    key = hermes_home_key(home)
    return f"{_directory_id(key)}|{key}"


def conversation_home() -> str:
    """The active profile's record, except where it is pinned: in a subagent routed to another profile
    (its processes are the delegating conversation's, which shares its session key, takes handoffs and
    outlives it) and in a background subagent (it outlives a rename of the profile that started it)."""
    return _CONVERSATION_HOME.get() or profile_record()


def pin_conversation_home(record: str = "") -> Token:
    """Keep ``record`` (default: the current :func:`conversation_home`) while a profile route rebinds
    the home, or while the profile's name may go to another directory."""
    return _CONVERSATION_HOME.set(record or conversation_home())


def unpin_conversation_home(token: Token) -> None:
    _CONVERSATION_HOME.reset(token)


def record_directory(record: str) -> Path | None:
    """The home of the profile ``record`` names, where its files go, also under a new name; None once it is
    gone. The active home when nothing was recorded."""
    directory, _, home = record.partition("|")
    if not home:
        return get_hermes_home()
    if not directory or _same_inode(directory, _directory_id(home)):
        return Path(home)
    profiles = Path(home).parent  # a rename stays in it; the default home has no such folder around it
    try:
        return next((found for found in profiles.iterdir() if _directory_id(str(found)) == directory), None) \
            if profiles.name == "profiles" else None
    except OSError:
        return None


def started_in_this_profile(session: Any) -> bool:
    """:func:`started_in_profile` for the calling conversation's profile."""
    return started_in_profile(session, conversation_home())


def started_in_profile(session: Any, record: str) -> bool:
    """False for a process a conversation of a profile other than ``record`` started."""
    return same_profile(getattr(session, "owner_home", ""), record)


def same_profile(owner: str, record: str) -> bool:
    """Whether what ``owner`` started counts as ``record``'s. A process that recorded no profile
    (checkpointed by an older release, or an older in-memory object after an in-place update) is judged by
    its ids alone, and so is one whose profile is gone and every process when the caller has no ``record``."""
    if not record:
        return True
    theirs, _, home = owner.partition("|")
    mine, _, here = record.partition("|")
    if home == here:  # unless another directory has the name now
        same = not (theirs and mine) or _same_inode(theirs, mine)
    else:
        same = bool(theirs) and theirs == mine  # one directory under a new name
    if same or os.path.isdir(home):
        return same
    # Nothing at the recorded path ("" is no directory either). A rename that can still be followed names the
    # one profile it belongs to.
    return not theirs or record_directory(owner) is None
