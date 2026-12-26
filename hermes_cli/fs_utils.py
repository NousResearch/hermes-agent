"""Filesystem helpers shared across Hermes CLI subsystems."""

import contextlib
import os
import shutil
import stat
import time
from pathlib import Path

_RMTREE_ATTEMPTS = 4


def _clear_readonly(*paths: str) -> None:
    """Restore owner write access on each path, plus read and search on directories."""
    for p in paths:
        if not p:
            continue
        with contextlib.suppress(OSError):
            stat_result = os.lstat(p)
            if stat.S_ISLNK(stat_result.st_mode):
                continue
            if getattr(stat_result, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            mode = stat_result.st_mode
            needed = stat.S_IRWXU if stat.S_ISDIR(mode) else stat.S_IWUSR
            if mode & needed != needed:
                os.chmod(p, mode | needed)


def _retry_with_writable(func, path, exc):
    """``onexc``/``onerror`` hook: clear read-only bits, then retry the failed call.

    Windows refuses to unlink a read-only file and refuses to ``rmdir`` a directory
    carrying FILE_ATTRIBUTE_READONLY — the latter raises ``[WinError 5] Access is
    denied`` naming the directory itself. Both are attribute problems, so chmod +
    retry is the whole fix; anything that is not a ``PermissionError`` is re-raised.
    """
    if isinstance(exc, tuple):  # onerror gets the exc_info tuple, onexc the instance
        exc = exc[1]
    if not isinstance(exc, PermissionError):
        raise exc
    _clear_readonly(os.path.dirname(path), path)
    # ``os.open`` needs flags and cannot be replayed; the next attempt reopens.
    if func is os.open:
        raise exc
    func(path)


def rmtree_force(path: Path) -> None:
    """``shutil.rmtree`` that clears read-only bits and retries briefly.

    Windows refuses to delete a tree containing read-only files — git clones
    store objects read-only — and refuses to remove a read-only directory where
    POSIX unlinks them fine. The per-error hook chmods and retries; the outer loop
    also rides out a handle that is still closing (SQLite ``-wal``/``-shm``
    checkpoints, AV scanners holding the tree for a moment), which surfaces as a
    transient permission error rather than a permanent one.

    Returns silently when ``path`` is already gone; re-raises the last ``OSError``
    once every attempt fails.
    """
    target = Path(path)
    try:
        target_stat = target.lstat()
    except FileNotFoundError:
        return
    except OSError:
        target_stat = None
    if target_stat is not None:
        reparse = getattr(target_stat, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if stat.S_ISLNK(target_stat.st_mode) or reparse:
            target.unlink(missing_ok=True)
            return
    last_exc: OSError | None = None
    for attempt in range(_RMTREE_ATTEMPTS):
        if not target.exists():
            return
        try:
            try:
                shutil.rmtree(target, onexc=_retry_with_writable)
            except TypeError:  # ``onexc`` is 3.12+; older runtimes only take ``onerror``
                shutil.rmtree(target, onerror=_retry_with_writable)
            return
        except OSError as exc:
            last_exc = exc
            if attempt < _RMTREE_ATTEMPTS - 1:
                time.sleep(0.3 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
