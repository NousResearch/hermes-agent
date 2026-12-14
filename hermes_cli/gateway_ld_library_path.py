"""``LD_LIBRARY_PATH`` components that are safe to persist into a gateway service unit."""

from __future__ import annotations

import os
from typing import Callable


def is_appimage_mount_path(path: str) -> bool:
    """True for a component inside an AppImage runtime FUSE mount: ``<tmp>/.mount_<name>…`` directly
    under ``/tmp``, ``/var/tmp`` or ``$TMPDIR``. Anything else (relative, home, CUDA) is a choice."""
    if not path.startswith("/"):
        return False
    parent, _, rest = os.path.normpath(path).partition("/.mount_")
    if not rest or not parent:
        return False
    # no-tmp: ok — matches where the AppImage runtime mounts; nothing is written here.
    tmp_roots = {"/tmp", "/var/tmp"}
    tmpdir = os.environ.get("TMPDIR", "")
    if tmpdir.startswith("/"):
        tmp_roots.add(os.path.normpath(tmpdir))
    return parent in tmp_roots


def _durable_components(raw: str) -> list[str]:
    return [p for p in raw.split(":") if p and not is_appimage_mount_path(p)]


def durable_ld_library_path(env_value: str, installed_value: Callable[[], str]) -> list[str]:
    """The env's components, else the installed unit's, minus AppImage FUSE mount dirs: the mount
    vanishes when the app quits, so persisting it only hands the gateway a dead library dir, and an
    AppImage-only export must not shadow the installed unit's real value."""
    return _durable_components(env_value) or _durable_components(installed_value())
