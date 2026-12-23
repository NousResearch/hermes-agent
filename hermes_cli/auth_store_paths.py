"""Where an ``auth.json`` store really lives: its canonical key and the lock file beside it."""
from __future__ import annotations

import os
from pathlib import Path
from typing import IO


def _resolved_key(path: Path) -> str:
    """Canonical string for *path* (resolved when possible) used as a cache / lock-holder key."""
    try:
        return str(path.resolve(strict=False))
    except Exception:
        return str(path)


def same_dir(left: Path, right: Path) -> bool:
    """Whether two directory paths lead, now, to one directory.

    Compared by device and inode of two ``os.stat()`` calls: the answer resolving both paths
    gives, without ``Path.resolve()``'s lstat of every path component. Every credential read in a
    profile asks it (``auth._global_auth_file_path``: is the active home the root?), dozens of
    times per turn. While either path cannot be stat'ed (a home not created yet) the resolved
    paths are compared, as before. Nothing is remembered: a re-pointed link answers at once."""
    try:
        a, b = os.stat(left), os.stat(right)
    except OSError:
        return _resolved_key(left) == _resolved_key(right)
    if not (a.st_ino and b.st_ino):  # no file id on this filesystem: compare resolved paths
        return _resolved_key(left) == _resolved_key(right)
    return os.path.samestat(a, b)


def store_lock_path(auth_path: Path, *, append_suffix: bool = False) -> Path:
    """The lock file for *auth_path*, beside the file ``utils.files.atomic_replace`` writes into (a symlink's
    target), so every home whose store links one shared file takes one lock. Only when no lock exists there
    and we cannot create one (a read-only shared directory) does it stay beside the link: such a store still saves
    (the temp is staged beside the link, ``utils.files.mkstemp_beside``), and there is no shared lock to agree on. An
    existing shared lock is always the one taken, writable or not, so homes never split onto separate locks.

    ``append_suffix=False`` (default) maps ``auth.json`` → ``auth.lock``; ``append_suffix=True`` maps
    ``config.yaml`` → ``config.yaml.lock`` / ``.env`` → ``.env.lock``.
    """
    def _to_lock(path: Path) -> Path:
        return path.with_name(path.name + ".lock") if append_suffix else path.with_suffix(".lock")

    link_lock = _to_lock(auth_path)
    shared = _to_lock(Path(os.path.realpath(auth_path))) if auth_path.is_symlink() else link_lock
    if shared == link_lock or shared.exists() or os.access(shared.parent, os.W_OK):
        return shared
    return link_lock


def open_lock_file(lock_path: Path, mode: str) -> IO[str]:
    """Open (creating when absent) *lock_path* in *mode* for locking. An existing lock this account cannot
    write (made by another account sharing the store, which ``store_lock_path`` still selects) is opened
    read-only: the kernel lock needs no write access, only the best-effort pid stamp does."""
    try:
        return lock_path.open(mode, encoding="utf-8")
    except PermissionError:
        if not lock_path.exists():
            raise
        return lock_path.open("r", encoding="utf-8-sig")
