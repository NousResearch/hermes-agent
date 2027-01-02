"""Credential files a conversation's skills registered, kept for the backends that copy files into a sandbox.

A tool call runs in a copy of its turn's context, so what ``register_credential_file`` notes there ends with the call,
and the next command's sync removed the file again. Here it stays listed for the conversation: under its session id, so
``/new`` and ``/branch``, which start another one, begin empty whatever agent object serves them, and under the profile,
because a subagent routed to another profile works in that profile's own sandbox. In memory only. Files that
``terminal.credential_files`` lists are not repeated here.

Docker does not use this: its mounts are fixed when a container starts, count when an existing one is looked up for
reuse, and are seen by every chat of the profile.
"""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path
from typing import Optional

from hermes_constants import hermes_home_key

current: ContextVar[Optional[str]] = ContextVar("credential_file_conversation", default=None)  # its session id
_files: dict[tuple[str, str], dict[str, str]] = {}  # (session id, profile) -> {container path: host path}


def keep(container_path: str, host_path: str) -> None:
    """List a file for the current conversation; nothing outside one."""
    if conversation := current.get():
        _files.setdefault((conversation, hermes_home_key()), {})[container_path] = host_path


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
