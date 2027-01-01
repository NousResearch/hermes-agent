"""Persist load-path acceptance with the same ownership snapshot as the terminal write.

Sibling of :mod:`hermes_cli.kanban_pr_acceptance_store`: the verification runs
outside the write transaction, the receipt is recorded inside it only if the
card has not moved underneath us, and a refusal leaves a named reason on
``last_failure_error`` plus a ``load_path_acceptance`` event.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

_LOG = logging.getLogger(__name__)


def _snapshot(conn, task_id):
    row = conn.execute(
        "SELECT current_run_id, status, body, workspace_path FROM tasks WHERE id=?",
        (task_id,),
    ).fetchone()
    return tuple(row) if row else None


def prepare_load_path(conn, task_id, expected_run_id, metadata: Any) -> Optional[tuple]:
    """Verify the completion's claims against the loaded trees, outside any transaction.

    Returns ``None`` when there is nothing to check (no structured claims, or the
    card is not in a completable state — the terminal UPDATE's own ownership
    fence owns that refusal), and ``(snapshot, receipt)`` otherwise. An internal
    error fails open: a wrong refusal blocks legitimate work.
    """
    from hermes_cli.kanban_load_path import describe, verify

    try:
        snapshot = _snapshot(conn, task_id)
        if snapshot is None:
            return None
        run_id, status, body, workspace = snapshot
        if status not in {"running", "ready", "blocked", "review"}:
            return None
        if expected_run_id is not None and run_id != expected_run_id:
            return None
        verdict = verify(workspace=workspace, body=body, metadata=metadata)
        if verdict.ok and not verdict.claims:
            return None
        receipt = verdict.receipt()
        receipt["detail"] = describe(verdict)
        return snapshot, receipt
    except Exception:
        _LOG.warning("kanban load-path gate failed open for %s", task_id, exc_info=True)
        return None


def record_load_path(conn, task_id, prepared) -> bool:
    """Called under complete_task's write_txn, before its terminal UPDATE."""
    from hermes_cli.kanban_db import _append_event

    snapshot, receipt = prepared
    if _snapshot(conn, task_id) != snapshot:
        # The card moved (another run claimed it, or the body changed under us).
        # Not this gate's fence: complete_task's UPDATE carries the run guard.
        return True
    _append_event(conn, task_id, "load_path_acceptance", receipt, run_id=snapshot[0])
    if not receipt["ok"]:
        detail = f"completion_refused: {receipt['detail']}"
        conn.execute("UPDATE tasks SET last_failure_error=? WHERE id=?", (detail, task_id))
    return receipt["ok"]
