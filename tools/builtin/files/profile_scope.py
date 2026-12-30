"""``file_tools.allow_cross_profile``: whether read_file, search_files, write_file and patch may touch
another profile's home.

On by default: profiles under one OS user are one trust envelope (``SECURITY.md`` §2.6) and unattended
jobs keep shared files in each other's homes. A profile that sets it to false is cut off in both
directions: its file tools refuse every other profile's home, and every other profile's file tools refuse
its home. It limits these four tools only; a terminal or code-execution tool still reaches the files.
It judges this host's files: a path on a container, SSH, hosted or user-device backend names that machine's file,
however much it reads like a home here.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from pathlib import Path

from agent.file_safety import deny_key, deny_path_under, hermes_credential_homes
from hermes_cli.cross_profile import allows_cross_profile
from hermes_constants import get_hermes_home
from terminal_backends.workspace_paths import (
    _resolve_entry_for_task, _resolve_path_for_task, _terminal_env_type_for_task, _uses_container_paths)

_REFUSAL = ("Access denied: {path} is in another Hermes profile's home, and cross-profile file access is turned "
            "off for this profile or for that one (file_tools.allow_cross_profile), or one of their configs "
            "could not be read.")


class ProfileScope:
    """The profile homes and their settings, read once: make a new one for each tool call. *task_id*: the call's,
    whose backend the paths belong to. *homes*: every resolved Hermes home, from a caller that just listed them
    (``ReadDenyIndex.homes``)."""

    def __init__(self, task_id: str, homes: Iterable[str] | None = None) -> None:
        self._task_id = task_id
        self._listed = homes
        self._allowed: dict[str, bool] = {}

    @cached_property
    def on_host(self) -> bool:
        """Whether the task's paths are this host's. Elsewhere nothing is judged, and nothing looked up here."""
        return not _uses_container_paths(self._task_id) and _terminal_env_type_for_task(self._task_id) != "ssh"

    @cached_property
    def _homes(self) -> tuple[str, list[str]]:
        """``(own home, every home longest first)``: a named profile's home lies inside the default one's."""
        own = str(Path(get_hermes_home()).resolve())
        listed = map(str, hermes_credential_homes()) if self._listed is None else self._listed
        return own, sorted({own, *listed}, key=len, reverse=True)

    def _allows(self, home: str) -> bool:
        if home not in self._allowed:
            self._allowed[home] = allows_cross_profile(Path(home), "file_tools")
        return self._allowed[home]

    def refusal(self, path: str) -> str | None:
        """The error for *path* (resolved for the task, links followed) when it lies in another profile's home
        and either profile turned cross-profile file access off; None when the tool may go on."""
        if not self.on_host:
            return None
        owner = next((home for home in self._homes[1] if deny_path_under(path, home)), None)
        return _REFUSAL.format(path=path) if owner is not None and self._closed(owner) else None

    def _closed(self, home: str) -> bool:
        own = self._homes[0]
        return deny_key(home) != deny_key(own) and not (self._allows(own) and self._allows(home))

    def closed_below(self, path: str) -> bool:
        """Whether a home this profile's file tools may not open lies below *path*, a folder a search walks."""
        return self.on_host and any(deny_path_under(home, path) and self._closed(home) for home in self._homes[1])

    def closes_any(self) -> bool:
        """Whether there is any home this profile's file tools may not open."""
        return self.on_host and any(map(self._closed, self._homes[1]))


def other_profile_refusal(filepath: str, task_id: str) -> str | None:
    """The refusal for a write to *filepath* in another profile's home that the setting turned off. Both the file
    a link leads to and the link's own place are judged: Delete and Move change the entry."""
    scope = ProfileScope(task_id)
    for resolve in (_resolve_path_for_task, _resolve_entry_for_task):
        try:
            path = str(resolve(filepath, task_id))
        except (OSError, ValueError):
            path = filepath
        if refusal := scope.refusal(path):
            return refusal
    return None
