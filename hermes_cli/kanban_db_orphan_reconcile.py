"""Orphaned-card reconciliation: the pass that recovers ``running`` cards
whose claim bookkeeping is broken.

Split out of ``hermes_cli.kanban_db_dispatch`` per the code-health ratchet's
sibling route. Origin-resident helpers are reached late-bound via ``_kb``
(import-cycle breaking) so monkeypatching ``kanban_db.<name>`` keeps working.
``kanban_db_dispatch`` re-imports :func:`reconcile_orphaned_running` at the
bottom of the module — callers and tests keep reading/patching
``kanban_db_dispatch.reconcile_orphaned_running``.
"""

from __future__ import annotations

import sqlite3
import time


def reconcile_orphaned_running(conn: sqlite3.Connection) -> list[str]:
    """Reconcile orphaned ``running`` cards; returns their ids.

    A task ``running`` with NULL ``claim_lock``/``claim_expires`` (crash
    mid-claim, manual SQL, DB restore) is a zombie forever: ``release_stale_claims``
    needs ``claim_expires``, ``detect_crashed_workers`` needs a host-local lock +
    pid, ``detect_stale_running`` is off by default. An orphan whose latest
    review-lifecycle run is ``review_requested`` is restored to ``review``;
    a later ``changes_requested`` routes it back to the legacy ``ready`` fallback.
    A row with a live host-local PID is deferred so no
    duplicate spawns beside it.
    """
    now = int(time.time())
    reconciled: list[str] = []
    rows = conn.execute(
        "SELECT id, claim_lock, claim_expires, worker_pid, worker_started_at FROM tasks "
        "WHERE status = 'running' "
        "  AND (claim_lock IS NULL OR claim_expires IS NULL)"
    ).fetchall()
    from hermes_cli.kanban_db_dispatch import _worker_alive
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        tid = row["id"]
        pid = row["worker_pid"]
        if pid and _worker_alive(pid, _kb._row_get(row, "worker_started_at")):
            # Never requeue beside a live process. Retry next tick.
            _kb._log.debug(
                "kanban reconcile: task %s has broken claim bookkeeping but "
                "pid %s is alive on this host — deferring", tid, pid,
            )
            continue
        with _kb.write_txn(conn):
            if owner_reclaim_blocked(conn, tid):
                continue
            evidence_run = conn.execute(
                "SELECT id, outcome FROM task_runs WHERE task_id = ? "
                "AND outcome IN ('review_requested', 'changes_requested') "
                "ORDER BY id DESC LIMIT 1",
                (tid,),
            ).fetchone()
            target_status = "review" if evidence_run and evidence_run["outcome"] == "review_requested" else "ready"
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND claim_lock IS ? AND claim_expires IS ?",
                (target_status, tid, row["claim_lock"], row["claim_expires"]),
            )
            if cur.rowcount != 1:
                continue
            restored_review = target_status == "review"
            payload = {
                "reason": (
                    "orphaned_running_with_prior_review_requested"
                    if restored_review else "orphaned_running"
                ),
                "claim_lock": row["claim_lock"],
                "claim_expires": _kb._to_epoch(row["claim_expires"]),
                "worker_pid": int(pid) if pid else None,
                "now": now,
            }
            if evidence_run is not None:
                payload.update({
                    "evidence_run_id": int(evidence_run["id"]),
                    "evidence_outcome": evidence_run["outcome"],
                })
            run_id = _kb._end_run(
                conn, tid,
                outcome="reclaimed", status="reclaimed",
                error="orphaned running card (broken claim bookkeeping)",
                metadata=payload,
            )
            if restored_review:
                _kb._insert_comment(
                    conn, tid, "dispatcher",
                    "reconciliation: card was 'running' with no valid claim "
                    "(dead/gone worker) after a review handoff — restored to review",
                    now,
                )
                _kb._append_event(conn, tid, "reconciled_to_review", payload, run_id=run_id)
            else:
                _kb._insert_comment(
                    conn, tid, "dispatcher",
                    "reconciliation: card was 'running' with no valid claim "
                    "(dead/gone worker) — requeued to ready",
                    now,
                )
                _kb._append_event(conn, tid, "reconciled", payload, run_id=run_id)
            reconciled.append(tid)
        _kb._log.info(
            "kanban reconcile: requeued orphaned running task %s "
            "(claim_lock=%r, worker_pid=%r)", tid, row["claim_lock"], pid,
        )
    return reconciled


from hermes_cli import kanban_db as _kb
