"""Creating the files Hermes writes a plain-text conversation into: trajectories, MoA traces, ``/save``.

They hold prompts and tool output, so a new one is owner-only from its first byte. The exceptions are
``hermes_cli.config._secure_file``'s: a managed install and a container share such files between accounts
on purpose, so the umask decides there. A file that already exists keeps the mode it has.
"""

from __future__ import annotations

import os
from pathlib import Path

from hermes_constants import _container_or_chmod_skipped, get_managed_system


def owner_only_opener(path: str, flags: int) -> int:
    """For ``open(..., opener=owner_only_opener)``."""
    shared = get_managed_system() is not None or _container_or_chmod_skipped()
    return os.open(path, flags, 0o666 if shared else 0o600)


def write_private_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path``, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", opener=owner_only_opener) as f:
        f.write(text)
