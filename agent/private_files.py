"""Creating the files Hermes writes a plain-text conversation into: trajectories, MoA traces, ``/save``.

They hold prompts and tool output, so a new one is owner-only from its first byte. The exceptions are
``hermes_cli.config._secure_file``'s: a managed install and a container share such files between accounts
on purpose, so the umask decides there. A file that already exists keeps the mode it has.
"""

from __future__ import annotations

import os
from pathlib import Path

from hermes_cli.profile_env import is_process_home
from hermes_constants import _container_or_chmod_skipped, get_managed_system


def files_are_shared(home: Path | None = None) -> bool:
    """Whether this install shares its files between accounts. ``home`` names the home the files go
    to when a launcher writes for another profile: only that home's own marker says who manages it."""
    if home is None or is_process_home(home):
        managed = get_managed_system()
    else:
        managed = get_managed_system(home, use_process_env=False)
    return managed is not None or _container_or_chmod_skipped()


def owner_only_opener(path: str, flags: int) -> int:
    """For ``open(..., opener=owner_only_opener)``."""
    return os.open(path, flags, 0o666 if files_are_shared() else 0o600)


def write_private_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path``, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", opener=owner_only_opener) as f:
        f.write(text)
