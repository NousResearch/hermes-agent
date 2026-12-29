"""``file_tools.allow_cross_profile``: whether read_file, search_files, write_file and patch may touch
another profile's home.

On by default: profiles under one OS user are one trust envelope (``SECURITY.md`` §2.6) and unattended
jobs keep shared files in each other's homes. A profile that sets it to false is cut off in both
directions: its file tools refuse every other profile's home, and every other profile's file tools refuse
its home. It limits these four tools only; a terminal or code-execution tool still reaches the files.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from pathlib import Path

from agent.file_safety import deny_key, deny_path_under, hermes_credential_homes
from hermes_cli.cross_profile import allows_cross_profile
from hermes_constants import get_hermes_home

_REFUSAL = ("Access denied: {path} is in another Hermes profile's home, and cross-profile file access is turned "
            "off for this profile or for that one (file_tools.allow_cross_profile), or one of their configs "
            "could not be read.")


class ProfileScope:
    """The profile homes and their settings, read once: make a new one for each tool call. *homes*: every
    resolved Hermes home, from a caller that just listed them (``ReadDenyIndex.homes``)."""

    def __init__(self, homes: Iterable[str] | None = None) -> None:
        self._listed = homes
        self._allowed: dict[str, bool] = {}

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
        own, homes = self._homes
        owner = next((home for home in homes if deny_path_under(path, home)), None)
        if owner is None or deny_key(owner) == deny_key(own) or (self._allows(own) and self._allows(owner)):
            return None
        return _REFUSAL.format(path=path)

    def closed_below(self, path: str) -> bool:
        """Whether a home this profile's file tools may not open lies below *path*, a folder a search walks."""
        own, homes = self._homes
        return any(deny_path_under(home, path) and deny_key(home) != deny_key(own)
                   and not (self._allows(own) and self._allows(home)) for home in homes)
