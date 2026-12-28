"""Whether the files a running gateway was started from still exist.

A Windows package update deletes the old package folder under a gateway that keeps running. Python
files are not locked, so every later lazy import or data-file read in that process fails and no turn
can finish (#168592). Its control socket still answers, so only the disk can tell.
"""

from __future__ import annotations

import functools
import json
import ntpath
import os
from pathlib import Path
from typing import Any


def install_gone(root: Path) -> bool:
    """True only when both entry files of the tree at *root* are missing. Two of them, because a git
    checkout replaces files one at a time; an unreadable path proves nothing."""
    for name in ("hermes_bootstrap.py", os.path.join("hermes_cli", "main.py")):
        try:
            os.stat(root / name)
            return False
        except FileNotFoundError:
            continue
        except OSError:
            return False
    return True


@functools.cache
def _own_root() -> str:
    """This process's code root, read once: the lookup itself reads files that are gone later."""
    from hermes_cli._startup_fast import project_root_str

    return project_root_str()


def own_install_record(pid: int, start_time: Any) -> dict[str, Any]:
    """The ``install`` field of ``gateway_state.json``. It names its writer because the file is merged
    across lives: an older gateway keeps a newer one's field while replacing the rest."""
    return {"root": _own_root(), "pid": pid, "start_time": start_time}


def _packaged_launcher_root(entry: Path) -> Path | None:
    """The code root behind a Store package's own launcher, for a gateway that recorded only that path.

    A sign-in start runs the package's ``bin/hermes.exe``. The layout comes from THIS install's payload
    manifest, so it is answered only for a package of the same family whose launcher sits in the same
    place. The alias under ``%LOCALAPPDATA%`` and any other program locate no code."""
    from hermes_cli._startup_fast import project_root_str
    from hermes_platform.resolver.windows_package import package_family_name, package_member
    from pm.environments import payload_command_dir

    own = Path(project_root_str())
    commands = payload_command_dir(own)
    if commands is None:
        return None
    ours = package_member(str(commands), os.environ)
    theirs = package_member(str(entry.parent), os.environ)
    if (ours is None or theirs is None or ours[0].casefold() != theirs[0].casefold()
            or package_family_name(ours[1]).casefold() != package_family_name(theirs[1]).casefold()
            or ntpath.normcase(ours[2]) != ntpath.normcase(theirs[2])):
        return None
    return Path(os.path.normpath(entry.parent / os.path.relpath(own, commands)))


def _recorded_root(record: dict[str, Any]) -> Path | None:
    """The code root of the gateway that wrote *record*, or ``None`` when it does not say."""
    install = record.get("install")
    if (isinstance(install, dict) and isinstance(install.get("root"), str)
            and all(install.get(key) == record.get(key) for key in ("pid", "start_time"))):
        entry = Path(install["root"], "hermes_cli", "main.py")
    else:
        entry = Path(record["argv"][0])
    if not entry.is_absolute():
        return None
    if entry.name == "main.py" and entry.parent.name == "hermes_cli":
        return entry.parent.parent
    return _packaged_launcher_root(entry)


def owner_install_gone(home: str | Path) -> bool:
    """:func:`install_gone` for the gateway whose ``gateway_state.json`` is in *home*. A record that does
    not locate its code proves nothing."""
    try:
        record = json.loads((Path(home) / "gateway_state.json").read_text(encoding="utf-8-sig"))
        root = _recorded_root(record)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError):
        return False
    return root is not None and install_gone(root)
