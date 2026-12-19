"""Cross-process use of a named browser-harness daemon, for its idle expiry (#121095).

A named daemon is shared by every Hermes process on the same profile and session name (the harness
keys it by its runtime dir + ``BU_NAME``), so one process's own bookkeeping cannot tell whether another
process is driving it. Beside the daemon's pid file each call holds a lease, and the call's start and
end stamp a shared activity file:

- ``<pid file>.lease-<pid>-<id>``: one file per call, byte-locked for the call's whole run. A lockable
  lease file belongs to a call that is over (its process may have died) and is removed by expiry.
- ``<pid file>.activity``: mtime = the last time any process started or ended a call on the daemon.
- ``<pid file>.expiry``: the gate. A call takes it (waiting) only while it creates its lease; expiry
  takes it without waiting and holds it through its check and the stop, so a call either is seen by
  the check or starts after the stop (on a fresh daemon).
"""
from __future__ import annotations

import contextlib
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from pm.filesystem import lock_fd, unlock_fd

logger = logging.getLogger(__name__)

_GATE_WAIT_S = 30.0  # a call waits this long for an in-progress expiry stop (a --reload takes up to 15 s)


@dataclass
class Lease:
    fd: Optional[int]
    path: Optional[Path]
    activity: Path


def _open_lock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)


def _stamp(activity: Path) -> None:
    with contextlib.suppress(OSError):
        activity.parent.mkdir(parents=True, exist_ok=True)
        activity.touch()
        os.utime(activity, None)


@contextlib.contextmanager
def _gate(pid_file: Path, *, wait: bool) -> Iterator[bool]:
    try:
        fd = _open_lock(Path(f"{pid_file}.expiry"))
    except OSError as exc:
        logger.debug("harness lease gate unavailable for %s: %s", pid_file, exc)
        yield False  # a call proceeds anyway; expiry never stops what it cannot coordinate
        return
    try:
        held = lock_fd(fd, wait=wait, timeout=_GATE_WAIT_S if wait else 0)
        try:
            yield held
        finally:
            if held:
                unlock_fd(fd)
    finally:
        os.close(fd)


def acquire(pid_file: Path) -> Lease:
    """Hold a lease on the daemon behind ``pid_file`` for one call, and stamp its activity."""
    activity = Path(f"{pid_file}.activity")
    path = Path(f"{pid_file}.lease-{os.getpid()}-{uuid.uuid4().hex[:12]}")
    fd = None
    with _gate(pid_file, wait=True):
        try:
            fd = _open_lock(path)
            if not lock_fd(fd, wait=False):
                os.close(fd)
                fd = None
        except OSError as exc:
            logger.debug("harness lease unavailable for %s: %s", pid_file, exc)
            fd = None
        _stamp(activity)
    return Lease(fd, path if fd is not None else None, activity)


def release(lease: Lease) -> None:
    """End the call ``acquire`` started: stamp its activity, then drop and remove its lease."""
    _stamp(lease.activity)
    if lease.fd is not None:
        unlock_fd(lease.fd)
        os.close(lease.fd)
    if lease.path is not None:
        with contextlib.suppress(OSError):
            lease.path.unlink()


def _lease_held(path: Path) -> bool:
    """Whether a live call holds ``path``; a lease nobody holds is removed."""
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return False  # already gone
    try:
        if not lock_fd(fd, wait=False):
            return True
        try:
            with contextlib.suppress(OSError):
                path.unlink()  # its call is over (or its process died)
        finally:
            unlock_fd(fd)
        return False
    finally:
        os.close(fd)


@contextlib.contextmanager
def expiry_window(pid_file: Path, idle_s: float) -> Iterator[bool]:
    """Yield True when no process is using the daemon behind ``pid_file`` and none has for ``idle_s``
    seconds; the caller stops it inside the window, which no new call can enter."""
    with _gate(pid_file, wait=False) as gated:
        if not gated:
            yield False
            return
        busy = any(_lease_held(p) for p in pid_file.parent.glob(f"{pid_file.name}.lease-*"))
        try:
            stamped = Path(f"{pid_file}.activity").stat().st_mtime
        except OSError:
            stamped = None
        yield not busy and (stamped is None or time.time() - stamped > idle_s)
