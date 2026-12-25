"""Per-task worker log rotation, split out of ``hermes_cli.kanban_db_dispatch``."""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
from typing import Optional

DEFAULT_LOG_ROTATE_BYTES = 2 * 1024 * 1024   # 2 MiB
DEFAULT_LOG_BACKUP_COUNT = 1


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


def open_task_worker_log(task, board: Optional[str]):
    """Append-mode per-task log (a re-run on unblock appends, never overwrites),
    rotated first. Anchored at the board root (not the shared kanban root) so
    `hermes kanban log` reads its own file and boards sharing task ids don't
    collide. Reached as ``kanban_db_dispatch._open_worker_log``."""
    from hermes_cli import kanban_db as _kb
    log_path = _kb.worker_log_path(task.id, board=board)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return open_worker_log(log_path)


# ---------------------------------------------------------------------------
# Run boundary. The per-task log is append-only across attempts, so text in it does not by
# itself belong to the attempt being judged. Each spawn writes one marker line, naming the
# task, the run and a short digest of the claim, AFTER the log is opened (and rotated) and
# BEFORE the child starts. A diagnostic read takes only the bytes between this run's marker
# and the next marker (or EOF), and tails THAT slice. No marker for this exact run means the
# attempt's own output is unknown; older text is never used in its place.
# ---------------------------------------------------------------------------

RUN_START_PREFIX = "[hermes-kanban run-start "
# Bound on how much of the file one diagnostic read scans; a marker outside it counts as absent.
MAX_RUN_SCAN_BYTES = 16 * 1024 * 1024


def run_start_marker(task_id: str, run_id: int, claim_lock: Optional[str]) -> str:
    digest = hashlib.sha256(str(claim_lock or "").encode("utf-8")).hexdigest()[:12]
    return f"{RUN_START_PREFIX}task={task_id} run={int(run_id)} claim={digest}]"


def mark_run_start(log_f, task_id: str, run_id: Optional[int], claim_lock: Optional[str]) -> bool:
    """Write this run's start marker to the open (append) log; False when it could not be recorded.

    Failure is safe: with no marker the run's diagnostics read as unknown, never as old text."""
    if run_id is None or not claim_lock:
        return False
    try:
        log_f.write(("\n" + run_start_marker(task_id, run_id, claim_lock) + "\n").encode("utf-8"))
        log_f.flush()
        return True
    except (OSError, ValueError):
        return False


def read_run_log(
    task_id: str, run_id: Optional[int], claim_lock: Optional[str], *,
    board: Optional[str] = None, tail_bytes: Optional[int] = None,
) -> Optional[str]:
    """Log text written by exactly this run, or None when no trustworthy boundary exists.

    Scope first, then tail: ``tail_bytes`` is applied to the run's own slice, so a long earlier
    attempt can neither supply nor push out the current attempt's text."""
    if run_id is None or not claim_lock:
        return None
    from hermes_cli import kanban_db as _kb
    path = _kb.worker_log_path(task_id, board=board)
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > MAX_RUN_SCAN_BYTES:
                f.seek(size - MAX_RUN_SCAN_BYTES)
            raw = f.read()
    except OSError:
        return None
    marker = ("\n" + run_start_marker(task_id, run_id, claim_lock) + "\n").encode("utf-8")
    at = raw.rfind(marker)
    if at == -1:
        return None
    body = raw[at + len(marker):]
    nxt = body.find(("\n" + RUN_START_PREFIX).encode("utf-8"))
    if nxt != -1:
        body = body[:nxt]
    if tail_bytes is not None and len(body) > tail_bytes:
        body = body[-tail_bytes:]
    return body.decode("utf-8", errors="replace")
