"""Where a Windows app package (MSIX) lives, and the app execution aliases that start it.

Windows runs files under ``WindowsApps`` only for processes that carry the package's identity: the
app itself and everything it starts. Task Scheduler and Explorer start a sign-in launcher without
that identity, so a launcher there must start the package through one of its app execution
aliases, which Windows activates inside the package (#154335).

Paths are Windows paths, handled with ``ntpath`` so the rules are the same on every host. The
caller passes the environment it means (``LOCALAPPDATA``, ``ProgramFiles``, ``ProgramW6432``).
"""

from __future__ import annotations

from collections.abc import Mapping
import ntpath
import os

# <Name>_<Version>_<Architecture>_<ResourceId>_<PublisherId>; only the resource id may be empty.
_FULL_NAME_FIELDS = 5


def _parts(path: str) -> list[str]:
    drive, rest = ntpath.splitdrive(ntpath.normpath(path))
    return [drive.casefold(), *(part.casefold() for part in rest.split("\\") if part)]


def _is_full_name(name: str) -> bool:
    fields = name.split("_")
    return len(fields) == _FULL_NAME_FIELDS and all(fields[index] for index in (0, 1, 2, 4))


def package_full_name(path: str, environ: Mapping[str, str]) -> str | None:
    """The package full name when ``path`` lies inside an installed package's folder, else ``None``.

    The folder is ``%ProgramFiles%\\WindowsApps\\<full name>`` (``ProgramW6432`` too, for a 32-bit
    caller), or ``<drive>:\\WindowsApps\\<full name>`` when Settings moved new apps to another drive.
    """
    parts = _parts(path)
    roots = [_parts(ntpath.join(environ[key], "WindowsApps"))
             for key in ("ProgramW6432", "ProgramFiles") if environ.get(key)]
    if len(parts) > 2 and parts[1] == "windowsapps" and parts[0]:
        roots.append(parts[:2])  # a moved volume: the drive's own top-level WindowsApps
    for root in roots:
        if len(parts) > len(root) + 1 and parts[:len(root)] == root:
            # The original spelling: the family name is matched case-insensitively, but shown as is.
            name = ntpath.normpath(path).split("\\")[len(root)]
            return name if _is_full_name(name) else None
    return None


def package_family_name(full_name: str) -> str:
    """``<Name>_<PublisherId>``: the first and last fields of the full name."""
    fields = full_name.split("_")
    return f"{fields[0]}_{fields[-1]}"


def app_execution_alias(alias: str, full_name: str, environ: Mapping[str, str]) -> str | None:
    """Where Windows exposes ``<alias>.exe`` for this package: its per-package folder
    ``WindowsApps\\<family name>\\``, which holds only this package's aliases, so no other package can
    take that path. The shared ``WindowsApps\\<alias>.exe`` is never used: whichever package claims
    the name last owns it, and a launcher written for this package would then start that one.
    ``None`` without ``LOCALAPPDATA``.
    """
    local = environ.get("LOCALAPPDATA", "").strip()
    if not local:
        return None
    return ntpath.join(local, "Microsoft", "WindowsApps", package_family_name(full_name), f"{alias}.exe")


# The reparse tag of an app execution alias (winnt.h IO_REPARSE_TAG_APPEXECLINK).
APPEXECLINK_TAG = 0x8000001B


def _reparse_tag(path: str) -> int:
    """The reparse tag of the link at ``path`` itself, 0 for anything else (a test seam)."""
    try:
        return getattr(os.lstat(path), "st_reparse_tag", 0)
    except (OSError, ValueError):
        return 0


def alias_present(path: str) -> bool:
    """Whether ``path`` is an app execution alias: a link only the activation machinery follows, so
    an ordinary file someone put there is not one and would run without the package's identity."""
    return _reparse_tag(path) == APPEXECLINK_TAG
