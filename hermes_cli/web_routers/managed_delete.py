"""What ``DELETE /api/files`` removes, and the folders a recursive delete refuses."""

import os
import shutil
from collections.abc import Iterable
from pathlib import Path

from fastapi import HTTPException

from agent.file_safety import _guard_homes, deny_key, deny_path_under
from hermes_constants import named_profile_has_identity


def _exists_below(folder: str, names: list[str]) -> bool:
    """Whether *names*, ``deny_key`` text, spell an entry below *folder*. Found by comparing: on a
    case-sensitive macOS volume, or for ``straß`` on Windows, the folded text opens no file."""
    if not names:
        return True
    try:
        entries = [entry.path for entry in os.scandir(folder) if deny_key(entry.name) == names[0]]
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True  # an unreadable folder cannot be cleared
    return any(_exists_below(entry, names[1:]) for entry in entries)


def _holds_home_or_store(folder: Path, stores: Iterable[str], hermes_homes: Iterable[Path]) -> bool:
    """Whether *folder* is or contains a home folder, a Hermes home or an existing credential store.

    Compared by location, not by name: a project's own ``.env`` or ``config.yaml`` must not make
    its folder undeletable. A folder under ``profiles/`` that is no profile stays deletable too."""
    if any(deny_path_under(home, folder) for home in _guard_homes()):
        return True
    if any(deny_path_under(home, folder) and (home.parent.name != "profiles" or named_profile_has_identity(home))
           for home in hermes_homes):
        return True
    base = deny_key(folder).rstrip(os.sep)
    return any(deny_path_under(store, folder)
               and _exists_below(str(folder), deny_key(store)[len(base):].strip(os.sep).split(os.sep))
               for store in stores)


def delete_managed_path(target: Path, recursive: bool, stores: Iterable[str], hermes_homes: Iterable[Path]) -> None:
    """Delete the resolved *target*. *stores* and *hermes_homes* are the resolved locations of this
    host's credential stores and Hermes homes."""
    if recursive and target.is_dir() and _holds_home_or_store(target, stores, hermes_homes):
        raise HTTPException(status_code=403, detail=(
            "Refusing to delete a folder that contains your home folder, a Hermes home or saved credentials"))
    try:
        if target.is_dir():
            if recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            target.unlink()
    except OSError as exc:
        status_code = 409 if target.is_dir() and not recursive else 500
        raise HTTPException(status_code=status_code, detail=f"Could not delete path: {exc}")
