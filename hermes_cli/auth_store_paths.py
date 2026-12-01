"""Where an ``auth.json`` store really lives: its canonical key and the lock file beside it."""
from __future__ import annotations

import os
from pathlib import Path


def _resolved_key(path: Path) -> str:
    """Canonical string for *path* (resolved when possible) used as a cache / lock-holder key."""
    try:
        return str(path.resolve(strict=False))
    except Exception:
        return str(path)


def store_lock_path(auth_path: Path) -> Path:
    """The lock file for *auth_path*, beside the file ``utils.files.atomic_replace`` writes into (a symlink's
    target), so every home whose ``auth.json`` links one shared store takes one lock. Beside the link instead when
    that directory is not writable to us and holds no usable lock yet: such a store still saves (the temp is staged
    beside the link, ``utils.files.mkstemp_beside``), and a lock it cannot create would fail the save first."""
    link_lock = auth_path.with_suffix(".lock")
    shared = Path(os.path.realpath(auth_path)).with_suffix(".lock") if auth_path.is_symlink() else link_lock
    if shared == link_lock or os.access(shared if shared.exists() else shared.parent, os.W_OK):
        return shared
    return link_lock
