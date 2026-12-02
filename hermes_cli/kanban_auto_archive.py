"""Automated archival of long-finished tasks across every active board.

``hermes kanban auto-archive`` (t_4e7e30d0, spec: Anforderungen.md of t_75e57be4).
Scans every non-archived board (:func:`kanban_db_boards.list_boards`), finds
tasks with ``status = 'done'`` whose ``completed_at`` is at least
``threshold_days`` (default 14) old, and flips them to ``status = 'archived'``
via the SAME soft-archive transition ``hermes kanban archive`` already uses —
no separate storage, no hard-delete (AC 7).

Key behaviours driven by the spec:
  * AC 4/5: threshold is measured from ``completed_at`` (UTC epoch seconds,
    already timezone-neutral), boundary is inclusive (``>=``).
  * AC 8: idempotent — an already-archived task is no longer ``status='done'``
    so a repeat run simply finds nothing to do for it.
  * AC 9: a task whose status changes between the selection scan and the
    archiving write (e.g. reactivated by another worker) is re-checked INSIDE
    the same write transaction that performs the flip, so it loses the race
    and is reported as a ``conflict`` skip instead of being archived anyway.
  * AC 10: every run returns/logs a structured report (per board: checked /
    archived / skipped+reasons / error, plus run duration); every actual
    archival also gets the normal ``archived`` task_event, tagged
    ``by: "auto-archiver"`` so ``hermes kanban show`` keeps full history.
  * AC 12: a board that fails to open/scan is caught, logged with its error,
    and does not stop the remaining boards from being processed.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD_DAYS = 14
_AUTO_ARCHIVE_BY = "auto-archiver"


def _archive_if_still_done(conn, task_id: str) -> str:
    """Atomically flip ONE 'done' task to 'archived'; returns the outcome.

    The ``AND status = 'done'`` guard is re-evaluated inside this write
    transaction (not just at selection time), so a task that raced to a
    different status in between (reactivated, reclaimed, ...) fails the
    UPDATE's row match and is reported as ``"conflict"`` — never silently
    archived out from under whoever just changed it (AC 9).
    """
    with kb.write_txn(conn):
        cur = conn.execute(
            "UPDATE tasks SET status = 'archived', claim_lock = NULL, "
            "    claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
            "WHERE id = ? AND status = 'done'",
            (task_id,),
        )
        if cur.rowcount != 1:
            return "conflict"
        kb._append_event(conn, task_id, "archived", {"by": _AUTO_ARCHIVE_BY})
    # Same follow-up as the manual archive_task() path: release children
    # gated on this parent, reap the (rare) lingering scratch workspace.
    kb.recompute_ready(conn)
    kb._cleanup_workspace(conn, task_id)
    return "archived"


def run_board_auto_archive(
    board_slug: str, *, threshold_seconds: int, now: Optional[int] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Archive every ``done`` task older than ``threshold_seconds`` on ONE board.

    Never raises: a connection/query failure on this board is caught and
    reported via ``report["error"]`` so the caller's board loop (AC 12) can
    keep going. Returns:
    ``{"board", "checked", "archived", "archived_ids", "skipped",
    "skip_reasons", "error"}``.
    """
    now_epoch = int(time.time()) if now is None else int(now)
    report: dict[str, Any] = {
        "board": board_slug, "checked": 0, "archived": 0, "archived_ids": [],
        "skipped": 0, "skip_reasons": {}, "error": None,
    }
    try:
        with kbc.connect_closing(board=board_slug) as conn:
            rows = conn.execute(
                "SELECT id, completed_at FROM tasks "
                "WHERE status = 'done' AND completed_at IS NOT NULL"
            ).fetchall()
            report["checked"] = len(rows)
            due_ids = [
                row["id"] for row in rows
                if now_epoch - int(row["completed_at"]) >= threshold_seconds
            ]
            for task_id in due_ids:
                if dry_run:
                    report["archived"] += 1
                    report["archived_ids"].append(task_id)
                    continue
                outcome = _archive_if_still_done(conn, task_id)
                if outcome == "archived":
                    report["archived"] += 1
                    report["archived_ids"].append(task_id)
                else:
                    report["skipped"] += 1
                    report["skip_reasons"][task_id] = outcome
    except Exception as exc:  # per-board isolation is the point (AC 12)
        report["error"] = str(exc)
        logger.exception("auto-archive: board %r failed, skipping", board_slug)
    return report


def run_auto_archive(
    *, threshold_days: int = DEFAULT_THRESHOLD_DAYS, now: Optional[int] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan every active (non-archived) board and archive Done tasks past the
    threshold. Returns a structured run summary (AC 10) with a per-board
    breakdown; logs one line per board plus a final run-summary line."""
    if threshold_days < 0:
        raise ValueError("threshold_days must be >= 0")
    threshold_seconds = int(threshold_days) * 86400
    started_wall = int(time.time()) if now is None else int(now)
    started_perf = time.monotonic()
    boards = kbb.list_boards(include_archived=False)

    board_reports: list[dict[str, Any]] = []
    for meta in boards:
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        report = run_board_auto_archive(
            slug, threshold_seconds=threshold_seconds, now=started_wall, dry_run=dry_run,
        )
        board_reports.append(report)
        logger.info(
            "auto-archive board=%s checked=%d archived=%d skipped=%d error=%s",
            report["board"], report["checked"], report["archived"],
            report["skipped"], report["error"],
        )

    summary = {
        "started_at": started_wall,
        "threshold_days": threshold_days,
        "dry_run": dry_run,
        "duration_seconds": round(time.monotonic() - started_perf, 3),
        "boards": board_reports,
        "total_checked": sum(r["checked"] for r in board_reports),
        "total_archived": sum(r["archived"] for r in board_reports),
        "total_skipped": sum(r["skipped"] for r in board_reports),
        "total_errors": sum(1 for r in board_reports if r["error"]),
    }
    logger.info(
        "auto-archive run complete boards=%d checked=%d archived=%d skipped=%d "
        "errors=%d duration=%.3fs dry_run=%s",
        len(board_reports), summary["total_checked"], summary["total_archived"],
        summary["total_skipped"], summary["total_errors"], summary["duration_seconds"],
        dry_run,
    )
    return summary
