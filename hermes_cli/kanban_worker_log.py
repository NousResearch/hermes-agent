"""Per-task worker log rotation, split out of ``hermes_cli.kanban_db_dispatch``."""

from __future__ import annotations

import contextlib
import os
import stat
import threading
from pathlib import Path
from typing import Optional

DEFAULT_LOG_ROTATE_BYTES = 2 * 1024 * 1024   # 2 MiB
DEFAULT_LOG_BACKUP_COUNT = 1

# Exact post-rotation byte offsets captured when ``_default_spawn`` opens a worker log,
# consumed once by ``_spawn_one`` so the respawn guard reads only the current attempt's slice.
_SPAWN_LOG_OFFSETS_LOCK = threading.Lock()
_SPAWN_LOG_OFFSETS: dict[tuple[str, str], int] = {}


def worker_log_rotation_config(kanban_cfg: Optional[dict] = None) -> tuple[int, int]:
    """Return ``(rotate_bytes, backup_count)`` for worker log rotation.
    Defaults: rotate at 2 MiB, keep one backup (``.log.1``); both overridable
    from ``config.yaml``.
    """
    if kanban_cfg is None:
        try:
            from hermes_cli.config import load_config

            kanban_cfg = (load_config().get("kanban") or {})
        except Exception:
            kanban_cfg = {}
    kanban_cfg = kanban_cfg or {}
    from hermes_cli.kanban_db_dispatch import _positive_int
    max_bytes = _positive_int(kanban_cfg.get("worker_log_rotate_bytes"), DEFAULT_LOG_ROTATE_BYTES, minimum=1)
    backup_count = _positive_int(kanban_cfg.get("worker_log_backup_count"), DEFAULT_LOG_BACKUP_COUNT, minimum=0)
    return max_bytes, backup_count


def _rotated_log_path(log_path: Path, generation: int) -> Path:
    return log_path.with_suffix(log_path.suffix + f".{generation}")


def rotate_worker_log(
    log_path: Path,
    max_bytes: int,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> None:
    """Rotate ``<log>`` when it exceeds ``max_bytes``: ``<log>`` → ``<log>.1``,
    older generations shift up to ``backup_count``.
    """
    try:
        if not log_path.exists() or log_path.stat().st_size <= max_bytes:
            return
        from hermes_cli.kanban_db_dispatch import _positive_int
        backup_count = _positive_int(backup_count, DEFAULT_LOG_BACKUP_COUNT, minimum=0)
        if backup_count == 0:
            log_path.unlink()
            return
        oldest = _rotated_log_path(log_path, backup_count)
        with contextlib.suppress(OSError):
            if oldest.exists():
                oldest.unlink()
        for generation in range(backup_count - 1, 0, -1):
            src = _rotated_log_path(log_path, generation)
            if not src.exists():
                continue
            with contextlib.suppress(OSError):
                src.rename(_rotated_log_path(log_path, generation + 1))
        rotated = _rotated_log_path(log_path, 1)
        log_path.rename(rotated)
        # A log written before worker logs were made private would carry its mode into the backup.
        rotated.chmod(rotated.stat().st_mode & 0o7770)
    except OSError:
        pass


def open_worker_log(log_path: Path):
    """Rotate ``log_path``, then open it for binary append as the worker's stdout/stderr."""
    rotate_worker_log(log_path, *worker_log_rotation_config())
    # Worker output is durable and may quote secrets: never world-readable. Only the other bits
    # are stripped (a shared-group home keeps group access), and a log created before this fix
    # is tightened on its next open.
    # A private log owned by another account (shared-group home) is reopened as is: chmod would
    # raise EPERM. One that is still world-readable fails closed, with the descriptor released.
    fd = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o660)
    try:
        mode = os.fstat(fd).st_mode
        if mode & 0o007:
            os.chmod(log_path, mode & 0o7770)
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "ab")


def _close_log_folder(log_dir: Path) -> None:
    """Take world access off the logs an earlier release wrote world-readable. Those of finished cards and
    older rotated ones are never opened again, so the folder has to cover them."""
    from hermes_cli.config_backend import drop_other_access
    if log_dir.is_symlink():  # the user's own folder
        return
    folder = log_dir.stat()
    # chmod by an account outside the folder's group silently clears setgid. New logs would then get this
    # account's own group and the shared group could not read them: close the old logs one by one instead.
    loses_setgid = (
        folder.st_mode & stat.S_ISGID and os.geteuid() != 0  # windows-footgun: ok -- folders have no setgid there
        and folder.st_gid not in (os.getegid(), *os.getgroups()))  # windows-footgun: ok -- see above
    if not loses_setgid:
        drop_other_access(log_dir)
        if not log_dir.stat().st_mode & 0o007:
            return
        # Only its owner can close the folder. Another account of a shared home still closes the logs it wrote.
    for log in log_dir.glob("*.log*"):
        if not log.is_symlink() and log.is_file():
            drop_other_access(log)


def open_task_worker_log(task, board: Optional[str]):
    """Append-mode per-task log (a re-run on unblock appends, never overwrites),
    rotated first. Anchored at the board root (not the shared kanban root) so
    `hermes kanban log` reads its own file and boards sharing task ids don't
    collide. Reached as ``kanban_db_dispatch._open_worker_log``."""
    from hermes_cli import kanban_db as _kb
    log_path = _kb.worker_log_path(task.id, board=board)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _close_log_folder(log_path.parent)
    return open_worker_log(log_path)


def worker_log_size(task_id: str, *, board: Optional[str] = None) -> int:
    """Current byte size of ``task_id``'s worker log, or 0 when missing/unreadable."""
    from hermes_cli import kanban_db as _kb
    try:
        return _kb.worker_log_path(task_id, board=board).stat().st_size
    except OSError:
        return 0


def record_spawn_log_offset(task_id: str, board: Optional[str], offset: int) -> None:
    """Stash the post-rotation launch byte offset for ``_spawn_one`` to persist."""
    with _SPAWN_LOG_OFFSETS_LOCK:
        _SPAWN_LOG_OFFSETS[(task_id, board or "")] = max(0, int(offset))


def consume_spawn_log_offset(
    task_id: str, board: Optional[str], *, fallback: Optional[int] = None,
) -> Optional[int]:
    """Pop the launch offset recorded by ``_default_spawn``, falling back to ``fallback``."""
    with _SPAWN_LOG_OFFSETS_LOCK:
        recorded = _SPAWN_LOG_OFFSETS.pop((task_id, board or ""), None)
    if recorded is not None:
        return recorded
    return max(0, int(fallback)) if fallback is not None else None


def read_worker_log_from_offset(
    task_id: str, offset: int, *, tail_bytes: int = 4000, board: Optional[str] = None,
) -> str:
    """Read only the bytes written at or after ``offset`` (never prior attempts' output).

    If the file rotated or shrank below ``offset``, reads from byte 0; if nothing was appended
    after ``offset``, returns ``""``. Caps reads at the final ``tail_bytes`` of the current
    attempt's slice so a large attempt log stays bounded without dipping below ``offset``.
    """
    from hermes_cli import kanban_db as _kb
    try:
        path = _kb.worker_log_path(task_id, board=board)
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            start = 0 if offset < 0 or offset > size else offset
            if start >= size:
                return ""
            read_start = max(start, size - tail_bytes) if tail_bytes > 0 else start
            f.seek(read_start)
            if read_start > start:
                probe = f.tell()
                if not f.readline().endswith(b"\n") and f.tell() >= size:
                    f.seek(probe)
            return f.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):  # ValueError: the id names no log file
        return ""


def read_worker_log(
    task_id: str, *, tail_bytes: Optional[int] = None, board: Optional[str] = None,
) -> Optional[str]:
    """Worker log text (last ``tail_bytes`` when set); None when missing or id is invalid."""
    from hermes_cli import kanban_db as _kb
    try:
        path = _kb.worker_log_path(task_id, board=board)
    except ValueError:
        return None
    if not path.exists():
        return None
    try:
        if tail_bytes is None:
            return path.read_text(encoding="utf-8-sig", errors="replace")
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > tail_bytes:
                f.seek(size - tail_bytes)
                # Skip the partial first line unless the window has no newline
                # at all (readline() would eat everything).
                probe = f.tell()
                if not f.readline().endswith(b"\n") and f.tell() >= size:
                    f.seek(probe)
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
