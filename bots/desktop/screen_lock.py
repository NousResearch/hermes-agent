"""Proof that a profile's previous screen on a gateway host is gone: its X server holds ``screen.lock`` (flock, by
inheritance) for as long as it lives, so whoever takes that lock knows. A process table cannot tell: two containers
can share a profile volume and not see each other's processes."""

from __future__ import annotations

import fcntl  # windows-footgun: ok — imported only by runtime.py's Linux-only paths
import time
from pathlib import Path
from typing import IO, Optional

import psutil

from agent.deadline import poll_until

# Mounted by one kernel at a time, so a lock here is seen by every process that could hold it. A network or
# host-shared file system may grant a lock another machine holds; there it counts only within one boot.
_ONE_KERNEL = frozenset({"bcachefs", "btrfs", "ext2", "ext3", "ext4", "f2fs", "overlay", "tmpfs", "xfs", "zfs"})


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def _one_kernel(sd: Path) -> bool:
    mounts = [(len(m.mountpoint), i, m.fstype) for i, m in enumerate(psutil.disk_partitions(all=True))
              if sd.resolve().is_relative_to(m.mountpoint)]
    return bool(mounts) and max(mounts)[2] in _ONE_KERNEL


def name(launcher: tuple[int, float]) -> str:
    return f"{_boot_id()} {launcher[0]} {launcher[1]}"


def booted_at(sd: Path) -> Optional[float]:
    """When this kernel started, if no other one can have a screen on ``sd``. Not from ``/proc/stat``: LXC shows
    each container its own start there."""
    return time.time() - time.clock_gettime(time.CLOCK_BOOTTIME) if _one_kernel(sd) else None


def claim(sd: Path) -> tuple[Optional[IO[str]], Optional[str]]:
    """``(lock, gone)``: the lock for the new X server to inherit (None: this file system has none), and the name of
    the screen that held it before when it is proven gone. RuntimeError while another screen holds it."""
    lock = open(sd / "screen.lock", "a+", encoding="utf-8")

    def _take() -> bool:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    try:
        taken = poll_until(_take, 2.0, 0.05)  # a server just told to stop needs a moment to exit
    except OSError:
        lock.close()
        return None, None
    if not taken:
        lock.close()
        raise RuntimeError("This agent's screen is already running somewhere else, for example in another "
                           "container that uses the same profile. Stop it there first, then start it here.")
    lock.seek(0)
    last = lock.read().strip()
    boot = last.partition(" ")[0]
    return lock, last if boot and (boot == _boot_id() or _one_kernel(sd)) else None
