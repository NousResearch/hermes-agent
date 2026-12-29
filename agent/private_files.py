"""Creating the files Hermes writes a plain-text conversation into: trajectories, MoA traces, ``/save``.

They hold prompts and tool output, so a new one is owner-only from its first byte. The exceptions are
``hermes_cli.config._secure_file``'s: a managed install and a container share such files between accounts
on purpose, so the umask decides there. A file that already exists keeps the mode it has.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from hermes_cli.profile_env import is_process_home, load_env_file
from hermes_constants import (
    _IGNORED_MANAGED_VALUES, _MANAGED_FALSE_VALUES, _detect_container, get_hermes_home, get_managed_system)


def _environ_of(home: Path) -> Mapping[str, str]:
    """The environment a Hermes started for ``home`` has. ``os.environ`` also holds the launch profile's
    ``.env``, which says nothing about another profile; that profile's own ``.env`` is not in it."""
    if is_process_home(home):
        return os.environ
    # Not at the top: the terminal backend is a large import that only a process serving several profiles needs.
    from terminal_backends.local import restore_managed_env, strip_launch_profile_env
    env = strip_launch_profile_env(dict(os.environ), home, routed=True)
    return restore_managed_env({**env, **load_env_file(home / ".env")})


def files_are_shared(home: Path | None = None) -> bool:
    """Whether the install shares the files in ``home`` (default: the active home) between accounts.

    Managed means either signal says so. A service's ``HERMES_MANAGED`` covers every profile it serves, while
    activation marks only the main home; and ``HERMES_MANAGED=false`` in one process does not undo the marker
    of a home other accounts read. So every process that writes into ``home`` reaches the same answer."""
    home = home or get_hermes_home()
    env = _environ_of(home)
    # ``get_managed_system`` and ``_container_or_chmod_skipped`` read only ``os.environ``. Their values are read here
    # rather than through a new parameter: a process an update left running still holds the old functions.
    manager = env.get("HERMES_MANAGED", "").strip().lower()
    return bool((manager and manager not in _IGNORED_MANAGED_VALUES | _MANAGED_FALSE_VALUES)
                or get_managed_system(home, use_process_env=False) is not None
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
