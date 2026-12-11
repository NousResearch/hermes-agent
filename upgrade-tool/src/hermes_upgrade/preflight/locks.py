"""Probe existing kernel locks; do not copy the upstream Windows sentinel write.

v2026.8.3:gateway/status.py:47 reserves the byte at 1 MiB; checkout locking adds
16 child slots (v0.21.6:hermes_cli/update_lock.py:85). Other mutexes can use byte zero.
"""

import errno
import os
import stat
from pathlib import Path


def held(path: Path) -> bool:
    """Return whether an existing regular file has a conflicting lock; close the FD on every exit."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("not a regular lock file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a regular lock file")
        if os.name == "nt":
            import msvcrt

            for offset, size in ((0, 1), (1 << 20, 17)):
                os.lseek(fd, offset, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, size)
                except OSError as exc:
                    if exc.errno in {errno.EACCES, errno.EDEADLK, errno.EAGAIN}:
                        return True
                    raise
                msvcrt.locking(fd, msvcrt.LK_UNLCK, size)
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False
    finally:
        os.close(fd)
