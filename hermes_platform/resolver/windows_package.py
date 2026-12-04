"""Where a Windows app package (MSIX) lives.

Windows runs files under ``WindowsApps`` only for processes that carry the package's identity: the
app itself and everything it starts. Task Scheduler and Explorer start a sign-in launcher without
that identity, so a launcher there must start the package through one of its app execution
aliases, which Windows activates inside the package (#154335).

Paths are Windows paths, handled with ``ntpath`` so the rules are the same on every host. The
caller passes the environment it means (``ProgramFiles``, ``ProgramW6432``).
"""

from __future__ import annotations

from collections.abc import Mapping
import ntpath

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
