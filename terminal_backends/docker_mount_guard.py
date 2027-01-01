"""Host directories the Docker backend must not bind as the container's working directory.

The cwd bind (``terminal.docker_mount_cwd_to_workspace``, or a Windows drive path) is read-write, so
a source that is or contains a user home or a Hermes home would hand the container every profile's
``config.yaml``, ``.env`` and ``state.db``. The same holds for anything below a Hermes home
(``sessions/``, ``memories/``, the kanban board databases, a sibling profile under ``profiles/``)
except a short list of work trees Hermes itself starts sessions in: a profile's ``workspace/``, kanban
task workspaces (the dispatcher starts workers there and points ``TERMINAL_CWD`` at them) and a Docker
sandbox's ``workspace`` (another profile's shared container mounts its creator's sandbox at
``/workspace``). Those are trusted as work trees, not checked for content: a file the user put there
is still mounted. The ``hermes-agent`` install checkout is not one of them: a gateway the dashboard
starts runs there, and a writable bind would let the sandbox rewrite code the host runs.
"""

import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path

from hermes_constants import (
    account_default_hermes_home, get_default_hermes_root, get_hermes_home, get_process_hermes_home,
    get_real_home, get_routing_process_hermes_home,
)
from terminal_backends.config import _host_path_key
from utils.path_containment import is_within

# Path prefixes below a Hermes (or profile) home that are work trees; "*" matches one component.
_WORK_TREES = (
    ("workspace",), ("kanban", "workspaces", "*"), ("kanban", "boards", "*", "workspaces", "*"),
    ("sandboxes", "docker", "*", "workspace"),
)
# Docker Desktop reports some bind sources in its VM's namespace. These prefixes map back to a host
# path; a WSL distro bind (``/mnt/wsl/docker-desktop-bind-mounts/<distro>/<hash>``) cannot be.
_DESKTOP_DRIVE_PREFIXES = ("/run/desktop/mnt/host/", "/host_mnt/")
_UNMAPPABLE_PREFIXES = ("/mnt/wsl/docker-desktop-bind-mounts/", "/run/desktop/mnt/host/wsl/")
_MAX_PROFILES = 1000  # profile entries read under one root


def _distinct(paths) -> list[Path]:
    seen: dict[Path, None] = {}
    for path in paths:
        seen.setdefault(Path(path).expanduser().resolve(), None)
    return list(seen)


def _linked_profile_homes(roots: list[Path]) -> list[Path]:
    """Where the profile entries under each root's ``profiles/`` really live: a profile linked outside
    its root is still a profile home. At most ``_MAX_PROFILES`` entries per root; an entry that cannot
    be read or resolved is skipped."""
    found = []
    for root in roots:
        try:
            with os.scandir(root / "profiles") as entries:
                for entry in itertools.islice(entries, _MAX_PROFILES):
                    try:
                        if entry.is_dir():
                            found.append(Path(entry.path).resolve())
                    except (OSError, RuntimeError):
                        continue
        except OSError:
            continue
    return found


def _hermes_homes() -> list[Path]:
    """Active (possibly routed) profile home, the launch home (pinned or not), the roots holding them,
    and the real directories of the profiles under them."""
    active, launch = get_hermes_home(), get_routing_process_hermes_home()
    homes = _distinct((
        active, get_process_hermes_home(), launch, get_default_hermes_root(), get_default_hermes_root(home=active),
        get_default_hermes_root(home=launch), account_default_hermes_home()))
    return _distinct((*homes, *_linked_profile_homes(homes)))


def _is_work_tree(parts: tuple[str, ...]) -> bool:
    parts = tuple(map(os.path.normcase, parts))  # Windows: a name matches in any case
    if parts[:1] == ("profiles",):
        parts = parts[2:]  # inside a profile under the root: judge it relative to that profile
    return any(
        len(parts) >= len(tree) and all(want in ("*", got) for want, got in zip(tree, parts[:len(tree)], strict=True))
        for tree in _WORK_TREES)


def host_cwd_mount_refusal(host_dir: str) -> str | None:
    """Why *host_dir* must not be bound as the container's host working directory, or None.

    The path as spelled (normalized, links kept) and its resolved form are both judged, and either
    refusal counts: a link to the home is judged as the home, and a link below a Hermes home (a
    ``profiles/<name>`` or state dir pointing elsewhere) is still inside it.
    """
    hermes_homes = _hermes_homes()
    user_homes = _distinct((Path.home(), get_real_home()))
    for source in dict.fromkeys((Path(os.path.abspath(os.path.expanduser(host_dir))), Path(host_dir).resolve())):
        if reason := _source_refusal(source, hermes_homes, user_homes):
            return reason
    return None


def _source_refusal(source: Path, hermes_homes: list[Path], user_homes: list[Path]) -> str | None:
    for label, homes in (("a Hermes home", hermes_homes), ("the home directory", user_homes)):
        for home in homes:
            if home == source:
                return f"it is {label} ({home})"
            if home.is_relative_to(source):
                return f"it contains {label} ({home})"
    for home in hermes_homes:
        if source.is_relative_to(home) and not _is_work_tree(source.relative_to(home).parts):
            return f"it is inside the Hermes home ({home}) outside its work trees"
    return None


def is_within_host_dir(path: str | None, host_dir: str | None) -> bool:
    """True when host path *path* is *host_dir* or below it.

    Both sides are compared after ``realpath``: a symlink alias or ``a/../<dir>`` into *host_dir*
    counts, a ``<dir>/../sibling`` that leaves it does not, and ``<dir>2`` is a sibling, not a child.
    Only absolute paths are judged; anything else is not a host path under *host_dir*.
    """
    if not path or not host_dir or not os.path.isabs(path) or not os.path.isabs(host_dir):
        return False
    return is_within(path, host_dir, resolve=True)


def _host_spellings(source: str) -> list[str] | None:
    """*source* plus the host paths a Docker Desktop VM spelling of it may stand for; None when the
    daemon's spelling cannot be mapped back to a host path."""
    if source.startswith(_UNMAPPABLE_PREFIXES):
        return None
    spellings = [source]
    for prefix in _DESKTOP_DRIVE_PREFIXES:
        if source.startswith(prefix):
            rest = source[len(prefix) - 1:]  # keep the leading slash: /host_mnt/Users/me -> /Users/me
            spellings.append(rest)
            drive, _, tail = rest[1:].partition("/")
            if len(drive) == 1 and drive.isalpha():  # .../c/Users/me -> C:/Users/me
                spellings.append(f"{drive.upper()}:/{tail}")
    return spellings


@dataclass(frozen=True)
class MountEntry:
    """One entry of ``docker inspect --format '{{json .Mounts}}'``, with the fields reuse decides on."""

    type: str
    destination: str  # trailing slash stripped
    source: str  # "" for mounts without a host source (tmpfs)
    writable: bool  # only an explicit ``"RW": false`` is read-only


def parse_mounts(mounts_json: str | None) -> tuple[MountEntry, ...] | None:
    """The entries of *mounts_json*, or None when the answer cannot be read: not JSON, not a list, or
    an entry that is not an object or lacks a non-empty ``Type`` or ``Destination``."""
    try:
        raw = json.loads(mounts_json or "")
    except ValueError:
        return None
    if not isinstance(raw, list):
        return None
    entries = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        kind, destination = item.get("Type"), item.get("Destination")
        if not (isinstance(kind, str) and kind and isinstance(destination, str) and destination):
            return None
        entries.append(MountEntry(kind, destination.rstrip("/"), str(item.get("Source") or ""),
                                  item.get("RW") is not False))
    return tuple(entries)


def cwd_bind_refusal(mounts_json: str | None, targets, requested: dict[tuple[str, str], bool]) -> str | None:
    """Why an existing container must not be reused given ``docker inspect --format '{{json .Mounts}}'``
    output *mounts_json*, or None when its binds at the cwd mount *targets* pass the guard.

    A container created before the guard, or one carrying a bind through ``docker_extra_args`` (the
    reuse fingerprint label covers neither), may still bind a refused directory. Output that cannot be
    read, or a source that cannot be mapped to a host path, is a reason too: reuse fails closed. A bind
    this environment requests itself is the user's own choice and is not judged: *requested* maps
    ``(_host_path_key(source), destination)`` to whether that request is writable, and a writable bind
    only matches a writable request.
    """
    mounts = parse_mounts(mounts_json)
    if mounts is None:
        return "its mounts could not be read"
    for mount in mounts:
        destination, source = mount.destination, mount.source
        if mount.type != "bind" or destination not in targets:
            continue
        spellings = _host_spellings(source)
        if not source or spellings is None:
            return f"its {destination} source {source!r} cannot be mapped to a host path"
        if any(requested.get((_host_path_key(s), destination)) in ((True,) if mount.writable else (True, False))
               for s in spellings):
            continue
        for spelling in spellings:
            if reason := host_cwd_mount_refusal(spelling):
                return f"it binds {source} at {destination}: {reason}"
    return None
