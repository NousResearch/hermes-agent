"""Whether the disk has room, and the emergency reserve that keeps a full disk recoverable.

On a full disk Hermes cannot write a session row, a log line or a lock file, so it cannot start, say
why, or run the command that would free space. While there is room the gateway keeps one file of
real bytes in the Hermes root. Deleting a file still works on a full disk, so releasing the reserve
gives back enough room to start, record what happened and clean up.

Stdlib and ``hermes_constants`` only: every command runs ``release_reserve_if_full`` before anything else.
"""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
from pathlib import Path

from hermes_constants import get_default_hermes_root

NO_SPACE_ERRNOS = (errno.ENOSPC, errno.EDQUOT)  # a per-user quota is the same condition to the user
# Arm only while this many times the reserve is free: arming must never be what fills the disk, and a
# reserve released on a full disk stays released until space has really been freed.
_ARM_HEADROOM = 16
# Reported free space below which startup runs the write probe. The figure is a gate, not the verdict:
# a full APFS volume reports megabytes free while refusing every new file.
_SUSPECT_FREE_BYTES = 64 << 20


def no_space_at(directory: str | os.PathLike) -> bool:
    """True when *directory*'s filesystem refuses a new file for lack of space.

    Neither the free-space figure (above) nor the error a caller holds can answer this: a SQLite open
    that cannot build its shared-memory file says ``disk I/O error`` or ``unable to open database
    file``, never ``disk full``. A missing or read-only directory answers False: a different failure
    with a different fix."""
    try:
        with tempfile.NamedTemporaryFile(prefix=".space-probe-", dir=directory, buffering=0) as probe:
            probe.write(b"\0" * 4096)  # ext4 hands out an empty inode on a full disk; a data block is the test
            os.fsync(probe.fileno())
    except OSError as exc:
        return exc.errno in NO_SPACE_ERRNOS
    return False


def _reserve() -> Path:
    return get_default_hermes_root() / ".disk_reserve"  # one per root: its profiles share the filesystem


def release_reserve() -> bool:
    """Delete the reserve; True when there was one."""
    try:
        _reserve().unlink()
    except OSError:
        return False
    return True


def release_reserve_if_full() -> bool:
    """Release the reserve when the disk under it is full. On a healthy disk this is two syscalls."""
    path = _reserve()
    suspect = path.exists() and shutil.disk_usage(path.parent).free < _SUSPECT_FREE_BYTES
    return suspect and no_space_at(path.parent) and release_reserve()


def ensure_reserve(megabytes: int) -> None:
    """Bring the reserve to *megabytes* (0 removes it). The bytes are random so a compressing
    filesystem cannot shrink them to nothing."""
    path, size = _reserve(), megabytes << 20
    if (path.stat().st_size if path.exists() else 0) == size:
        return
    release_reserve()
    try:
        if not size or shutil.disk_usage(path.parent).free < size * _ARM_HEADROOM:
            return
        with open(path, "wb") as reserve:
            reserve.writelines(os.urandom(1 << 20) for _ in range(megabytes))
    except OSError:  # no root yet, or the disk filled while arming: leave no partial file holding space
        release_reserve()
