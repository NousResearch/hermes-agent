"""Host directories the Docker backend must not bind as the container's working directory.

The cwd bind (``terminal.docker_mount_cwd_to_workspace``, or a Windows drive path) is read-write, so
a source that is or contains a user home or a Hermes home would hand the container every profile's
``config.yaml``, ``.env`` and ``state.db``. The same holds for anything below a Hermes home
(``sessions/``, ``memories/``, the kanban board databases, a sibling profile under ``profiles/``)
except a short list of work trees Hermes itself starts sessions in: the ``hermes-agent`` install
checkout, a profile's ``workspace/``, kanban task workspaces (the dispatcher starts workers there and
points ``TERMINAL_CWD`` at them) and a Docker sandbox's ``workspace`` (another profile's shared
container mounts its creator's sandbox at ``/workspace``). Those are trusted as work trees, not
checked for content: a checkout-local ``.env`` or a file the user put there is still mounted.
"""

import os
from pathlib import Path

from hermes_constants import (
    account_default_hermes_home, get_default_hermes_root, get_hermes_home, get_process_hermes_home,
    get_real_home, get_routing_process_hermes_home,
)

# Path prefixes below a Hermes (or profile) home that are work trees; "*" matches one component.
_WORK_TREES = (
    ("hermes-agent",), ("workspace",),
    ("kanban", "workspaces", "*"), ("kanban", "boards", "*", "workspaces", "*"),
    ("sandboxes", "docker", "*", "workspace"),
)


def _distinct(paths) -> list[Path]:
    seen: dict[Path, None] = {}
    for path in paths:
        seen.setdefault(Path(path).expanduser().resolve(), None)
    return list(seen)


def _hermes_homes() -> list[Path]:
    """Active (possibly routed) profile home, the launch home, and the roots holding them."""
    active = get_hermes_home()
    return _distinct((
        active, get_process_hermes_home(), get_routing_process_hermes_home(),
        get_default_hermes_root(), get_default_hermes_root(home=active), account_default_hermes_home()))


def _is_work_tree(parts: tuple[str, ...]) -> bool:
    if parts[:1] == ("profiles",):
        parts = parts[2:]  # inside a profile under the root: judge it relative to that profile
    return any(
        len(parts) >= len(tree) and all(want in ("*", got) for want, got in zip(tree, parts[:len(tree)], strict=True))
        for tree in _WORK_TREES)


def host_cwd_mount_refusal(host_dir: str) -> str | None:
    """Why *host_dir* must not be bound as the container's host working directory, or None.

    Symlinks are resolved on both sides, so a link to the home is judged as the home.
    """
    source = Path(host_dir).resolve()
    hermes_homes = _hermes_homes()
    user_homes = _distinct((Path.home(), get_real_home()))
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
    return Path(os.path.realpath(path)).is_relative_to(os.path.realpath(host_dir))
