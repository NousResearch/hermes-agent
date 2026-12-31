"""Creating the files Hermes writes a plain-text conversation into: trajectories, MoA traces, ``/save``.

They hold prompts and tool output, so a new one is owner-only from its first byte. The exceptions are
``hermes_cli.config._secure_file``'s: a managed install and a container share such files between accounts
on purpose, so the umask decides there. A file that already exists keeps the mode it has.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from hermes_cli._startup_fast import project_root_str
from hermes_constants import _IGNORED_MANAGED_VALUES, _MANAGED_FALSE_VALUES, _detect_container, get_hermes_home


def _environ_of(home: Path) -> Mapping[str, str]:
    """The environment a Hermes started for ``home`` has. ``os.environ`` also holds the launch profile's
    ``.env``, which says nothing about another profile; that profile's own ``.env`` is not in it.

    A process an update left running loads this module at its first write and still holds the other modules it
    started with, so what those lacked in a release (v1.0.0 to v1.0.5) is not relied on."""
    try:
        from hermes_cli.profile_env import is_process_home
        if is_process_home(home):
            return os.environ
        from hermes_cli.env_loader import (
            environ_before_dotenv_all, resolve_home_dotenv_layers, resolve_project_dotenv)
    except ImportError:
        return os.environ
    # What the service set counts for every profile it serves, also when a ``.env`` this process loaded names it too.
    env = {**environ_before_dotenv_all(), "HERMES_HOME": str(home)}
    env.update(resolve_home_dotenv_layers(home, include_managed=False, lookup_env=env)[0])
    # The checkout's ``.env`` belongs to no profile: every process loads it, before the administrator's, whose
    # references see it. So that one is read on its own, for a home that does not exist and so has no ``.env``.
    env.update(resolve_project_dotenv(Path(project_root_str()) / ".env", home))
    return {**env, **resolve_home_dotenv_layers(home / ".no-such-home", lookup_env=env)[1]}


def _names_a_manager(value: str) -> bool:
    return value.strip().lower() not in _IGNORED_MANAGED_VALUES | _MANAGED_FALSE_VALUES


def _has_managed_marker(home: Path) -> bool:
    """``hermes_constants.get_managed_system`` for the marker file alone. Read here because a process an update
    left running still holds that function without the parameter that leaves ``HERMES_MANAGED`` out."""
    try:
        return _names_a_manager((home / ".managed").read_text(encoding="utf-8-sig", errors="replace"))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


def _in_shared_root(home: Path) -> bool:
    """Whether ``home`` is a named profile of an install whose managed root is group-shared. NixOS activation marks
    only the main home, and a user's shell has no ``HERMES_MANAGED``; the setgid, group-writable mode it gives that
    home is what tells it from a managed home of one user. ``home`` may be a link to the profile's folder, or that
    folder a link to another place, so both spellings count."""
    shared = stat.S_ISGID | stat.S_IWGRP
    roots = {path.parent.parent for path in (home, home.resolve()) if path.parent.name == "profiles"}
    return any(_has_managed_marker(root) and root.stat().st_mode & shared == shared for root in roots)


def files_are_shared(home: Path | None = None) -> bool:
    """Whether the install shares the files in ``home`` (default: the active home) between accounts.

    Managed means any signal says so. A service's ``HERMES_MANAGED`` covers every profile it serves, while
    activation marks only the main home; and ``HERMES_MANAGED=false`` in one process does not undo the marker
    of a home other accounts read. So every process that writes into ``home`` reaches the same answer."""
    home = home or get_hermes_home()
    env = _environ_of(home)
    manager = env.get("HERMES_MANAGED", "").strip()
    return bool((manager and _names_a_manager(manager)) or _has_managed_marker(home) or _in_shared_root(home)
                or env.get("HERMES_CONTAINER") or env.get("HERMES_SKIP_CHMOD") or _detect_container())


def owner_only_opener(path: str, flags: int, home: Path | None = None) -> int:
    """For ``open(..., opener=owner_only_opener)``."""
    return os.open(path, flags, 0o666 if files_are_shared(home) else 0o600)


def write_private_text(path: Path, text: str, home: Path | None = None) -> None:
    """Write ``text`` to ``path``, creating its folder. ``home`` is the home ``path`` is in, for a caller
    outside that profile's scope."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", opener=partial(owner_only_opener, home=home)) as f:
        f.write(text)
