"""Bounded process-lifetime locks for local receipt work. No PID/time-based steal.

A receiver holds its slot until process exit, not HTTP disconnect. All slot allocation
and recovery run inside the receipt database's IMMEDIATE transaction. A second live
receiver takes a different slot; a reservation without an owner has no death proof.
"""

from __future__ import annotations

import os
import stat
import threading
from uuid import uuid4

from pm.filesystem import lock_fd

_SLOTS = 32
_held = {}  # (process, profile directory) -> (slot, incarnation, open file descriptor)
_guard = threading.Lock()


def _try(directory, slot, *, create):
    path = directory / f"result-owner-{slot}.lock"
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | (os.O_CREAT if create else 0)
    fd = os.open(path, flags, 0o600)
    try:
        if (
            stat.S_ISREG(os.fstat(fd).st_mode)
            and not path.is_symlink()
            and lock_fd(fd, wait=False)
            and os.path.samestat(os.fstat(fd), os.stat(path, follow_symlinks=False))
        ):
            return fd
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


def acquire(directory, referenced):
    key = (os.getpid(), directory)
    with _guard:
        if key not in _held:
            for slot in range(_SLOTS):
                try:
                    fd = _try(directory, slot, create=slot not in referenced)
                except FileNotFoundError:
                    continue  # A missing existing lease file is not proof of owner exit.
                if fd is not None:
                    _held[key] = (slot, uuid4().hex, fd)
                    break
            else:
                raise ValueError("No receiver owner slot available; not submitted")
        slot, incarnation, _ = _held[key]
        return slot, incarnation


def departed(directory, slot, incarnation):
    if type(slot) is not int or not 0 <= slot < _SLOTS or not incarnation:
        return False
    with _guard:
        own = _held.get((os.getpid(), directory))
        if own and slot == own[0]:
            return incarnation != own[1]
        try:
            fd = _try(directory, slot, create=False)
        except OSError:
            return False  # A missing or unreadable lock is not a proved departure.
        if fd is None:
            return False
        os.close(fd)
        return True
