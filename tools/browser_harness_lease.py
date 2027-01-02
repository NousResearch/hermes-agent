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


# The I/O this module does, by name, so a test can fail each call site on its own.
_os_open, _samefile, _scandir, _stat, _utime = os.open, os.path.samefile, os.scandir, os.stat, os.utime


def _open_lock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = _os_open(path, os.O_RDWR | os.O_CREAT, 0o600)
    if hasattr(os, "fchmod"):  # owner read/write whatever the umask, so any of the owner's processes can reopen it
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            os.close(fd)
            raise
    return fd


def _stamp(activity: Path) -> None:
    """Mark activity on the daemon now. Raises OSError: a stamp that did not land must not be mistaken for one
    that did (a stale start time would let another process stop a daemon that was just used)."""
    activity.parent.mkdir(parents=True, exist_ok=True)
    fd = _os_open(activity, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        if hasattr(os, "fchmod"):  # owner read/write whatever the umask, as the gate and the leases
            os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    _utime(activity, None)


class GateBusy(RuntimeError):
    """The call cannot be coordinated with other processes' expiry (an expiry stop still holds the gate after
    ``_GATE_WAIT_S``, or any I/O on the gate or the call's lease failed): it must not start."""


def _close(fd: Optional[int]) -> None:
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)


def acquire(pid_file: Path) -> Lease:
    """Hold a lease on the daemon behind ``pid_file`` for one call, and stamp its activity.

    Fails closed: every OSError on the gate or the lease (open or lock, persistent or transient such as
    descriptor exhaustion) raises :class:`GateBusy`, as does a gate another holder keeps, and every
    descriptor opened here is closed on every path that does not return a lease."""
    activity = Path(f"{pid_file}.activity")
    path = Path(f"{pid_file}.lease-{os.getpid()}-{uuid.uuid4().hex[:12]}")
    gate_fd = lease_fd = None
    gate_held = False
    try:
        try:
            gate_fd = _open_lock(Path(f"{pid_file}.expiry"))
            gate_held = lock_fd(gate_fd, wait=True, timeout=_GATE_WAIT_S)
        except OSError as exc:
            raise GateBusy(f"the browser helper's coordination file beside {pid_file.name} cannot be opened or "
                           f"locked ({exc})") from exc
        if not gate_held:  # an expiry is still stopping this daemon: never start beside it
            raise GateBusy(f"the browser helper behind {pid_file.name} is being shut down after sitting idle")
        try:
            lease_fd = _open_lock(path)
            locked = lock_fd(lease_fd, wait=False)
        except OSError as exc:  # without a lease another process's expiry would read this call as idle
            raise GateBusy(f"this call's lease beside {pid_file.name} cannot be created ({exc})") from exc
        if not locked:
            raise GateBusy(f"this call's lease beside {pid_file.name} cannot be locked")
        try:
            _stamp(activity)
        except OSError as exc:  # unrecorded, the call would leave the daemon looking idle for as long as it ran
            raise GateBusy(f"the browser helper's activity beside {pid_file.name} cannot be recorded ({exc})") from exc
        lease, lease_fd = Lease(lease_fd, path, activity), None  # handed over: not closed below
        return lease
    finally:
        if lease_fd is not None:
            _close(lease_fd)
            with contextlib.suppress(OSError):
                path.unlink()
        if gate_held and gate_fd is not None:
            with contextlib.suppress(OSError):
                unlock_fd(gate_fd)
        _close(gate_fd)


def release(lease: Lease) -> None:
    """End the call ``acquire`` started: stamp its activity, then drop and remove its lease. When the end stamp
    does not land, the lease file is left behind unlocked: the reclaimer refreshes the activity before it
    removes such residue, so the call's end still counts as recent use."""
    try:
        _stamp(lease.activity)
        stamped = True
    except OSError as exc:
        logger.warning("could not record the end of a browser call on %s (%s); its lease stays for the reclaimer",
                       lease.activity, exc)
        stamped = False
    if lease.fd is not None:
        with contextlib.suppress(OSError):
            unlock_fd(lease.fd)
        _close(lease.fd)
    if lease.path is not None and stamped:
        with contextlib.suppress(OSError):
            lease.path.unlink()


def _lease_held(path: Path) -> bool:
    """Whether ``path`` may belong to a live call. Fails closed: only a lease that is gone
    (FileNotFoundError) or was opened and locked here is not held; any other I/O error reads as held.
    A lease nobody holds is removed."""
    fd = None
    try:
        try:
            fd = _os_open(path, os.O_RDWR)
        except FileNotFoundError:
            return False  # its call ended and removed it
        if not lock_fd(fd, wait=False):
            return True
        # Its call is over (its process died, or its end stamp did not land). Its end counts as use now:
        # refresh the activity first (a failure keeps the lease and the daemon). Close before unlinking:
        # Windows cannot remove an open file. Releasing the lock first is safe: the caller holds the expiry
        # gate, and no call reopens another's lease.
        _stamp(Path(f"{str(path).rpartition('.lease-')[0]}.activity"))
        unlock_fd(fd)
        _close(fd)
        fd = None
        with contextlib.suppress(OSError):
            path.unlink()
        _unreadable_reported.discard(str(path))
        return False
    except OSError as exc:
        if str(path) not in _unreadable_reported:  # a persistent residue is reported once, never guessed away
            _unreadable_reported.add(str(path))
            logger.warning("browser harness lease %s cannot be checked (%s); its daemon is kept until it can be",
                           path, exc)
        return True
    finally:
        _close(fd)


_unreadable_reported: set[str] = set()


def _proved_idle(pid_file: Path, idle_s: Optional[float]) -> bool:
    """Positive proof that no process uses the daemon: the directory scan succeeded (errors reported, not
    skipped), every lease was readable and unlocked, and the activity stamp was read and is older than
    ``idle_s``. Anything else, including any OSError, is not proof."""
    exact = f"{pid_file.name}.lease-"
    folded = exact.lower()
    gate_path = Path(f"{pid_file}.expiry")

    def _matches_daemon(name: str) -> bool:
        if name.startswith(exact):
            return True
        if not name.lower().startswith(folded):
            return False
        # On case-insensitive, case-preserving volumes (macOS/Windows) a case-variant session shares this
        # daemon's expiry gate inode; on case-sensitive Linux the two gates are distinct files. A False
        # from _samefile or a FileNotFoundError proves distinctness; any other OSError fails closed below.
        cand_gate = pid_file.parent / f"{name[:len(pid_file.name)]}.expiry"
        try:
            return _samefile(gate_path, cand_gate)
        except FileNotFoundError:
            return False

    try:
        with _scandir(pid_file.parent) as entries:
            leases = [Path(entry.path) for entry in entries if _matches_daemon(entry.name)]
        if any(_lease_held(lease) for lease in leases):
            return False
        if idle_s is None:  # takeover requires quiescence, not an idle interval
            return True
        stamped = _stat(f"{pid_file}.activity").st_mtime
    except OSError as exc:
        logger.debug("idle check for %s failed, daemon kept: %s", pid_file, exc)
        return False
    return time.time() - stamped > idle_s


@contextlib.contextmanager
def expiry_window(pid_file: Path, idle_s: Optional[float]) -> Iterator[bool]:
    """Yield True only on positive proof (:func:`_proved_idle`) that no process is using the daemon behind
    ``pid_file`` and none has for ``idle_s`` seconds (None checks outstanding calls alone); the caller stops it inside the window, which no new
    call can enter. Fails closed: a gate held elsewhere or any gate I/O error yields False."""
    gate_fd = None
    held = False
    try:
        try:
            gate_fd = _open_lock(Path(f"{pid_file}.expiry"))
            held = lock_fd(gate_fd, wait=False)
        except OSError as exc:
            logger.debug("harness lease gate unusable for %s, daemon kept: %s", pid_file, exc)
        yield held and _proved_idle(pid_file, idle_s)
    finally:
        if held and gate_fd is not None:
            with contextlib.suppress(OSError):
                unlock_fd(gate_fd)
        _close(gate_fd)


@contextlib.contextmanager
def replace_window(pid_file: Path) -> Iterator[bool]:
    """Yield True while no call in any process can start on the daemon behind ``pid_file``, whether or not one is
    running: for a daemon that has to be replaced, not one that is idle. False when the gate can't be had in time."""
    gate_fd = None
    held = False
    try:
        try:
            gate_fd = _open_lock(Path(f"{pid_file}.expiry"))
            held = lock_fd(gate_fd, wait=True, timeout=_GATE_WAIT_S)
        except OSError as exc:
            logger.debug("harness lease gate unusable for %s: %s", pid_file, exc)
        yield held
    finally:
        if held and gate_fd is not None:
            with contextlib.suppress(OSError):
                unlock_fd(gate_fd)
        _close(gate_fd)
