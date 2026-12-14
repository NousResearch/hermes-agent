"""Which process owns a held booking, and whether that process is still alive.

Every process that books a call holds an exclusive OS lock on ``<owners dir>/<token>.lock`` for
as long as it runs. The OS drops that lock when the process exits, however it exits, so another
process can tell a live owner from a dead one by trying to take the lock. Elapsed time never
decides it: a long stream keeps its booking for as long as its process is alive.
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> bool:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


TOKEN = uuid.uuid4().hex  # this process
_HELD: dict[str, int] = {}  # owners dir -> fd holding this process's lock there (kept open for life)
_GUARD = threading.Lock()


def claim(owners_dir: Path) -> str:
    """Hold this process's lock in *owners_dir* (one per profile ledger); returns the token."""
    key = str(owners_dir)
    with _GUARD:
        if key not in _HELD:
            owners_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(owners_dir / f"{TOKEN}.lock", os.O_RDWR | os.O_CREAT, 0o600)
            if not _try_lock(fd):
                os.close(fd)
                raise RuntimeError(f"spend-reserve could not lock its owner file in {owners_dir}")
            _HELD[key] = fd
    return TOKEN


def is_alive(owners_dir: Path, token: str) -> bool:
    """False when no process holds *token*'s lock any more (it exited, or never claimed one)."""
    if token == TOKEN and str(owners_dir) in _HELD:
        return True
    path = owners_dir / f"{token}.lock"
    try:
        fd = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        if not _try_lock(fd):
            return True
        _unlock(fd)
    finally:
        os.close(fd)
    path.unlink(missing_ok=True)
    return False
