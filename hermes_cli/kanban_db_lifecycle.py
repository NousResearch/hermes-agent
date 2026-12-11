"""Task-data lifecycle helpers for the Kanban DB: retention-window validation,
the ``gc`` sweeps (old events, stale worker logs) and the worker-log accessor
used by the dispatcher and ``hermes kanban log``.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Optional

from utils import unlink_files_older_than


# Automatic specified/decomposed/promoted events are NOT release decisions.
# Event ids, not second-resolution timestamps, order escalation and recovery.
# Synthetic status/unblocked writers mark automatic=true. For pre-marker
# history, ancestor_reopened status and deadline-bearing unblocked are also
# synthetic. Legacy status with a text status is an operator move (not just
# the dashboard's requested_status shape); absent/invalid status is ambiguous
# and retains the hold. SQL-NULL unblocked is the explicit CLI/API's original
# audit shape, as are object payloads without a deadline. Malformed/non-object
# payloads fail closed. Dedicated manual-promote/recovery events are releases
# independently of UI notification kinds. No schema migration is required.
_LOOP_PARKED_SQL = """COALESCE((
    SELECT kind FROM task_events
    WHERE task_id = tasks.id AND kind IN (
        'block_loop_detected', 'triage_escalation_recovered',
        'unblocked', 'status', 'promoted_manual'
    ) AND CASE WHEN kind IN ('status', 'unblocked') THEN CASE
        WHEN payload IS NULL THEN kind = 'unblocked'
        WHEN NOT json_valid(payload) THEN 0
        WHEN json_type(payload) != 'object' THEN 0
        WHEN json_extract(payload, '$.automatic') = 1 THEN 0
        WHEN kind = 'status' THEN
            json_type(payload, '$.status') = 'text'
            AND COALESCE(json_extract(payload, '$.reason'), '') != 'ancestor_reopened'
        ELSE json_type(payload, '$.deadline') IS NULL
    END ELSE 1 END
    ORDER BY id DESC LIMIT 1
) = 'block_loop_detected', 0)"""


def is_loop_parked(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the most recent explicit lifecycle decision is an escalation.

    Shared by automatic selection and transactional promotion guards. Ordinary
    model-generated promotions cannot release it, including pre-fix history.
    Existing operator status moves, unblock and manual promote remain releases.
    """
    return conn.execute(
        "SELECT 1 FROM tasks WHERE id = ? AND " + _LOOP_PARKED_SQL, (task_id,),
    ).fetchone() is not None


def restore_loop_triage(conn: sqlite3.Connection, task_id: str, *statuses: str) -> bool:
    """Reconcile leaked automatic landings inside the caller's write txn.

    Used before claims as well as promotion: a pre-fix writer may already have
    reached ready/review. Restore the targeted recovery surface without a run
    or release event. Historical, explicitly released escalations pass through.
    """
    if not is_loop_parked(conn, task_id):
        return False
    placeholders = ', '.join('?' for _ in statuses)
    conn.execute(
        f"UPDATE tasks SET status = 'triage' WHERE id = ? AND status IN ({placeholders}) "
        "AND claim_lock IS NULL", (task_id, *statuses),
    )
    return True


def release_loop_park(conn: sqlite3.Connection, task_id: str) -> None:
    """Record successful explicit recovery inside the caller's write transaction."""
    if is_loop_parked(conn, task_id):
        conn.execute(
            "UPDATE tasks SET block_kind = NULL, block_recurrences = 0 WHERE id = ?", (task_id,),
        )
        _kb._append_event(conn, task_id, "triage_escalation_recovered", None)


def list_automatic_triage_ids(
    conn: sqlite3.Connection, *, tenant: Optional[str] = None, limit: Optional[int] = 1000,
) -> list[str]:
    """Filter before ordering/limiting so parked cards cannot starve fresh intake."""
    query = "SELECT id FROM tasks WHERE status = 'triage' AND NOT " + _LOOP_PARKED_SQL
    params: list = []
    if tenant is not None:
        query += " AND tenant = ?"
        params.append(tenant)
    query += " ORDER BY priority DESC, created_at ASC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)
    return [row["id"] for row in conn.execute(query, params)]


# --- Retention + garbage collection ---

def _retention_seconds(older_than_seconds: int) -> int:
    """Normalise a gc retention window, rejecting negatives.

    Shared by both gc sweeps: a negative window puts the cutoff in the future,
    so "older than cutoff" would match every row / file instead of none —
    refuse before any sweep runs.
    """
    older_than_seconds = int(older_than_seconds)
    if older_than_seconds < 0:
        raise ValueError(
            f"older_than_seconds must be >= 0, got {older_than_seconds!r}: "
            "a negative retention selects everything."
        )
    return older_than_seconds


def gc_events(conn: sqlite3.Connection, *, older_than_seconds: int = 30 * 24 * 3600) -> int:
    """Prune old done/archived events, retaining decomposition identity until task deletion.

    ``older_than_seconds=0`` means everything older than now; the CLI maps
    ``--event-retention-days 0`` to "disabled" before calling this.
    """
    cutoff = int(time.time()) - _retention_seconds(older_than_seconds)
    with _kb.write_txn(conn):
        cur = conn.execute(
            "DELETE FROM task_events WHERE created_at < ? AND kind != 'decomposed' AND task_id IN "
            "(SELECT id FROM tasks WHERE status IN ('done', 'archived'))", (cutoff,),
        )
    return int(cur.rowcount or 0)


def gc_worker_logs(*, older_than_seconds: int = 30 * 24 * 3600, board: Optional[str] = None) -> int:
    """Delete worker log files older than the cutoff on one board; returns the count.

    ``older_than_seconds=0`` means everything older than now; the CLI maps
    ``--log-retention-days 0`` to "disabled" before calling this.
    """
    older_than_seconds = _retention_seconds(older_than_seconds)
    log_dir = _kb.worker_logs_dir(board=board)
    if not log_dir.exists():
        return 0
    return unlink_files_older_than(log_dir, "*", older_than_seconds)


# --- Worker log accessor ---

def worker_log_path(task_id: str, *, board: Optional[str] = None) -> Path:
    """Worker log path (may not exist). The dispatcher always passes ``board``
    explicitly to avoid resolution ambiguity."""
    return _kb.worker_logs_dir(board=board) / f"{task_id}.log"


def read_worker_log(
    task_id: str, *, tail_bytes: Optional[int] = None, board: Optional[str] = None,
) -> Optional[str]:
    """Worker log text (last ``tail_bytes`` when set); None when the file is missing."""
    path = worker_log_path(task_id, board=board)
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


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb