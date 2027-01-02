"""Credential files a conversation's skills registered, kept for the backends that copy files into a sandbox.

A tool call runs in a copy of its turn's context, so what ``register_credential_file`` notes there ends with the call,
and the next command's sync removed the file again. Here it stays listed for the conversation the skill is loaded for:
the one named at the load (``loading_for``), else the one whose turn is running. It is kept under the session id, so
``/new`` and ``/branch``, which start another one, begin empty whatever agent object serves them, and under the profile,
because a subagent routed to another profile works in that profile's own sandbox. In memory only. Files that
``terminal.credential_files`` lists are not repeated here.

Docker does not use this: its mounts are fixed when a container starts, count when an existing one is looked up for
reuse, and are seen by every chat of the profile.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from hermes_constants import hermes_home_key

current: ContextVar[Optional[str]] = ContextVar("credential_file_conversation", default=None)  # its session id
_files: dict[tuple[str, str], dict[str, str]] = {}  # (session id, profile) -> {container path: host path}
SkillFiles = dict[tuple[str, str], str]  # what one load registered: (profile, container path) -> host path
_loading: ContextVar[Optional[SkillFiles]] = ContextVar("credential_file_load", default=None)
_auto_loaded: dict[str, SkillFiles] = {}  # profile -> what its ``skills.auto_load`` registered


def keep(container_path: str, host_path: str) -> None:
    """List a file for the load in progress, else for the current conversation; nothing outside both."""
    if (load := _loading.get()) is not None:
        load[hermes_home_key(), container_path] = host_path
    elif conversation := current.get():
        assign(conversation, {(hermes_home_key(), container_path): host_path})


def assign(session_id: Optional[str], files: Optional[SkillFiles]) -> None:
    """List what a load registered for the conversation *session_id*; without one there is nobody to list it for."""
    if not session_id:
        return
    for (profile, container_path), host_path in (files or {}).items():
        _files.setdefault((session_id, profile), {})[container_path] = host_path


@contextmanager
def collecting() -> Iterator[SkillFiles]:
    """A skill load whose conversation is not known yet: the caller assigns what it registered, or drops it."""
    token = _loading.set(files := {})
    try:
        yield files
    finally:
        _loading.reset(token)


@contextmanager
def loading_for(session_id: Optional[str]) -> Iterator[None]:
    """A skill load for the conversation *session_id*, whatever this thread ran before. The outermost caller decides:
    it knows the conversation, a loader inside it may only have a routing key."""
    if not session_id or _loading.get() is not None:
        yield
        return
    with collecting() as files:
        yield
    assign(session_id, files)


@contextmanager
def auto_loading(session_id: Optional[str]) -> Iterator[None]:
    """``loading_for`` for ``skills.auto_load``. An agent reads those once and keeps their text for every conversation
    it is used for, so the files are remembered for ``assign_auto_loaded``."""
    with collecting() as files:
        yield
    _auto_loaded[hermes_home_key()] = files
    if (outer := _loading.get()) is not None:
        outer.update(files)
    else:
        assign(session_id or current.get(), files)


def assign_auto_loaded(session_id: Optional[str]) -> None:
    """*session_id* goes on with an agent that has the current profile's auto-loaded skills already."""
    assign(session_id, _auto_loaded.get(hermes_home_key()))


def collect_on_event(rewrite: Callable[..., Any]) -> Callable[..., Any]:
    """``rewrite(self, event, ...)`` turns a slash command into a skill's prompt before its chat has a session id: the
    event carries the files until the turn is admitted, so a refused one leaves nothing."""
    @functools.wraps(rewrite)
    def run(self: Any, event: Any, *args: Any, **kwargs: Any) -> Any:
        with collecting() as files:
            reply = rewrite(self, event, *args, **kwargs)
        if files:
            event._skill_files = files
        return reply
    return run


def kept() -> dict[str, str]:
    """What the current conversation's skills registered under the current profile."""
    return dict(_files.get((current.get() or "", hermes_home_key()), {}))


def forget() -> None:
    """Drop the current conversation's list."""
    _files.pop((current.get() or "", hermes_home_key()), None)


def with_kept(mounts: list[dict[str, str]]) -> list[dict[str, str]]:
    """*mounts* plus the kept files that still exist and are not in it."""
    listed = {mount["container_path"] for mount in mounts}
    return mounts + [{"host_path": host_path, "container_path": container_path}
                     for container_path, host_path in kept().items()
                     if container_path not in listed and Path(host_path).is_file()]
