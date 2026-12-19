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


class GateBusy(RuntimeError):
    """An expiry stop of this daemon is still running after ``_GATE_WAIT_S``: the call must not start beside it."""


@contextlib.contextmanager
def _gate(pid_file: Path, *, wait: bool) -> Iterator[Optional[bool]]:
    """Hold the daemon's expiry gate: yields True when held, False when another holder has it (after up to
    ``_GATE_WAIT_S`` when waiting), None when this process cannot open the gate file (which says nothing
    about other processes: callers treat it as not held)."""
    try:
        fd = _open_lock(Path(f"{pid_file}.expiry"))
    except OSError as exc:
        logger.debug("harness lease gate unavailable for %s: %s", pid_file, exc)
        yield None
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
    """Hold a lease on the daemon behind ``pid_file`` for one call, and stamp its activity. Raises
    :class:`GateBusy` unless the call is provably coordinated: the expiry gate held (an expiry stop still
    holding it after ``_GATE_WAIT_S``, or a gate file that cannot be opened, persistent or transient such
    as descriptor exhaustion, proves nothing about other holders) and its own lease locked."""
    activity = Path(f"{pid_file}.activity")
    path = Path(f"{pid_file}.lease-{os.getpid()}-{uuid.uuid4().hex[:12]}")
    with _gate(pid_file, wait=True) as gated:
        if gated is False:  # an expiry is still stopping this daemon: never start beside it
            raise GateBusy(f"the browser helper behind {pid_file.name} is being shut down after sitting idle")
        if gated is None:
            raise GateBusy(f"the browser helper's coordination file beside {pid_file.name} cannot be opened")
        try:
            fd = _open_lock(path)
        except OSError as exc:  # without a lease another process's expiry would read this call as idle
            raise GateBusy(f"this call's lease beside {pid_file.name} cannot be created ({exc})") from exc
        if not lock_fd(fd, wait=False):
            os.close(fd)
            raise GateBusy(f"this call's lease beside {pid_file.name} cannot be locked")
        _stamp(activity)
    return Lease(fd, path, activity)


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
    if not lock_fd(fd, wait=False):
        os.close(fd)
        return True
    # Its call is over (or its process died). Close before unlinking: Windows cannot remove an open file.
    # Releasing the lock first is safe: the caller holds the expiry gate, and no call reopens another's lease.
    unlock_fd(fd)
    os.close(fd)
    with contextlib.suppress(OSError):
        path.unlink()
    return False


@contextlib.contextmanager
def expiry_window(pid_file: Path, idle_s: float) -> Iterator[bool]:
    """Yield True when no process is using the daemon behind ``pid_file`` and none has for ``idle_s``
    seconds; the caller stops it inside the window, which no new call can enter."""
    with _gate(pid_file, wait=False) as gated:
        if not gated:  # held elsewhere (a call creating its lease, another expiry) or unavailable
            yield False
            return
        busy = any(_lease_held(p) for p in pid_file.parent.glob(f"{pid_file.name}.lease-*"))
        try:
            stamped = Path(f"{pid_file}.activity").stat().st_mtime
        except OSError:
            stamped = None
        yield not busy and (stamped is None or time.time() - stamped > idle_s)
