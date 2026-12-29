"""What ``DELETE /api/files`` removes, and the folders a recursive delete refuses."""

import os
import shutil
from collections.abc import Iterable, Iterator
from contextlib import suppress
from pathlib import Path

from fastapi import HTTPException

from agent.file_safety import (
    _CREDENTIAL_FILE_NAMES, _READ_DENIED_DIRS, HOME_CREDENTIAL_DIRS, HOME_CREDENTIAL_FILES, _guard_homes,
    _hermes_home_path, _hermes_root_path, deny_key, deny_path_under,
)
from hermes_cli import sqlite_safe_read
from hermes_constants import _profile_home_path, get_real_home, get_subprocess_home, named_profile_has_identity

_MAX_LINKS = 40  # the kernel's symlink loop limit

# A gateway updated in place still holds the sqlite_safe_read it loaded at boot, from before this name existed.
_live_database_under = getattr(sqlite_safe_read, "live_database_under", lambda folder: None)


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


def _links_to(path: Path) -> Iterator[str]:
    """Where each link lies that the system follows to open *path*: the last component, a folder above
    it, or a later hop. ``readlink`` rather than ``is_symlink``, which misses a Windows junction."""
    path = path.absolute()
    here, todo, links = path.anchor, [*reversed(path.parts[1:])], 0
    while todo and links < _MAX_LINKS:
        name = todo.pop()
        step = os.path.dirname(here) if name == ".." else os.path.join(here, name)
        try:
            target = Path(os.readlink(step).removeprefix("\\\\?\\"))  # Windows reads links back in this form
        except OSError:
            here = step
            continue
        yield step
        links += 1
        here = target.anchor or here
        todo += reversed(target.parts[1:] if target.anchor else target.parts)


def _holds_link_to_home_or_store(folder: Path) -> bool:
    """Whether *folder* holds a link that a home, a Hermes home or an existing credential store is reached
    through. What it points at survives the delete, but ``gh`` loses its login and a profile its place.
    The guards' own locations are resolved, so these start from the paths as configured."""
    def linked(path: Path) -> bool:
        return any(deny_path_under(link, folder) for link in _links_to(path))

    homes = [Path(os.path.expanduser("~"))]
    with suppress(Exception):  # the same homes as _guard_homes, which tolerates a failure here too
        homes += [Path(home) for home in (get_real_home(), get_subprocess_home(), _profile_home_path()) if home]
    profiles = _hermes_root_path() / "profiles"
    hermes_homes = [_hermes_home_path(), _hermes_root_path()]
    with suppress(OSError):  # no profiles
        hermes_homes += [profiles / name for name in os.listdir(profiles)]
    if any(map(linked, homes)) or any(
            linked(home) and (home.parent.name != "profiles" or named_profile_has_identity(home))
            for home in hermes_homes):
        return True
    stores = [home / name for home in homes for name in (*HOME_CREDENTIAL_FILES, *HOME_CREDENTIAL_DIRS)]
    stores += [home / name for home in hermes_homes
               for name in (*_CREDENTIAL_FILE_NAMES, *(entry[0] for entry in _READ_DENIED_DIRS))]
    return any(linked(store) and os.path.exists(store) for store in stores)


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
    if recursive and target.is_dir() and (
            _holds_home_or_store(target, stores, hermes_homes) or _holds_link_to_home_or_store(target)):
        raise HTTPException(status_code=403, detail=(
            "Refusing to delete a folder that contains your home folder, a Hermes home or saved credentials"))
    if recursive and target.is_dir() and (database := _live_database_under(target)):
        raise HTTPException(status_code=409, detail=f"Refusing to delete {target}: {database} is still open in this process")
    try:
        if target.is_dir():
            if recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            with sqlite_safe_read.offline_file_access(target, what="delete"):
                target.unlink()
    except sqlite_safe_read.LiveConnectionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        status_code = 409 if target.is_dir() and not recursive else 500
        raise HTTPException(status_code=status_code, detail=f"Could not delete path: {exc}")
