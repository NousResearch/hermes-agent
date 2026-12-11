"""Run-scoped evidence and operator holds for typed provider policy refusals."""

import logging
import os
import sqlite3
from pathlib import Path

from hermes_cli.turn_exit import POLICY_REFUSAL_REASON_VALUES, turn_exit_code

logger = logging.getLogger(__name__)


def _bounded_detail(values, *, provider="unknown", model="unknown") -> dict:
    from hermes_cli import kanban_db as kb

    defaults = {"provider": provider, "model": model, "reason": "policy_refused", "message": ""}
    limits = {"provider": 80, "model": 160, "reason": 80, "message": 240}
    detail = {}
    for key in limits:
        value = values.get(key)
        detail[key] = value if isinstance(value, str) and value else defaults[key]
    detail = kb.redact_review_value(detail)
    return {key: " ".join(detail[key].split())[:limit] for key, limit in limits.items()}


def record_policy_refusal(agent, result, *, context=None) -> None:
    """Record the resolved route and bounded provider diagnostic under this exact claim.

    Shared by CLI and authority-owned workers. This is diagnostic evidence, not a lifecycle
    transition; the exit sentinel remains authoritative even if this best-effort write fails.
    """
    from agent.delegation_context import is_dispatcher_owned_worker_context
    from hermes_cli import kanban_db as kb

    if not is_dispatcher_owned_worker_context():
        return
    if context is None:
        if not os.environ.get("HERMES_KANBAN_TASK", "").strip():
            return
        context = {"task_id": os.environ["HERMES_KANBAN_TASK"].strip(),
                   "run_id": os.environ.get("HERMES_KANBAN_RUN_ID"),
                   "claim_lock": os.environ.get("HERMES_KANBAN_CLAIM_LOCK"),
                   "db": os.environ.get("HERMES_KANBAN_DB")}
    if turn_exit_code(result, kanban_worker=True) != kb.KANBAN_POLICY_REFUSAL_EXIT_CODE:
        return
    try:
        from hermes_cli.kanban_db_connect import connect_closing
        task_id, raw_run_id, claim, db = (context[key] for key in ("task_id", "run_id", "claim_lock", "db"))
        if (not isinstance(task_id, str) or not isinstance(raw_run_id, (str, int))
                or not isinstance(claim, str) or not isinstance(db, (str, Path))):
            return
        run_id = int(raw_run_id)
        with connect_closing(Path(db)) as conn, kb.write_txn(conn):
            task = kb.get_task(conn, task_id)
            if (task is None or task.status != "running" or task.current_run_id != run_id
                    or task.claim_lock != claim):
                return
            if task.worker_pid not in (None, os.getpid()):
                bound = kb._latest_event(conn, task_id, "worker_bound", run_id)
                bound = kb._json_dict(bound["payload"]) if bound else {}
                if (bound.get("pid"), bound.get("claim_lock")) != (os.getpid(), claim):
                    return
            # Redact BEFORE truncation, including identifiers a custom route may supply.
            detail = _bounded_detail({
                "provider": str(getattr(agent, "provider", "") or "unknown"),
                "model": str(getattr(agent, "model", "") or "unknown"),
                "reason": result["failure_reason"],
                "message": str(result.get("error") or ""),
            })
            kb._append_event(conn, task_id, "worker_policy_refusal", detail, run_id=run_id)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        # Never turn a known refusal back into an ordinary crash over a diagnostic failure.
        logger.warning("Could not record Kanban worker policy-refusal details")
        logger.debug("Kanban policy-refusal diagnostic write failed: %s", type(exc).__name__)


def prepare_policy_refusal(conn, task_id, dead) -> None:
    """Enrich the exit sentinel only from THIS run's structured evidence, not log prose."""
    from hermes_cli import kanban_db as kb

    task = kb.get_task(conn, task_id)
    if task is None:
        return
    event = kb._latest_event(conn, task_id, "worker_policy_refusal", task.current_run_id)
    detail = kb._json_dict(event["payload"]) if event else {}
    if not isinstance(detail.get("reason"), str) or detail["reason"] not in POLICY_REFUSAL_REASON_VALUES:
        detail = {}
    detail = _bounded_detail(detail, provider=task.provider_override or "unknown", model=task.model_override or "unknown")
    dead.event_payload.update(detail)
    dead.error_text = (
        f"Provider policy refusal ({detail['provider'][:40]}/{detail['model'][:80]}, {detail['reason']}). "
        f"Change route with hermes kanban set-model {task_id} MODEL --provider PROVIDER, "
        "or revise the task; then unblock. No automatic retry. "
        f"Provider message: {detail['message'][:160]}"
    )[:500]


def hold_policy_refusal(conn, task_id, dead, run_id, retry_status) -> None:
    """Make the hold sticky without charging the crash breaker or losing the review lane."""
    from hermes_cli import kanban_db as kb

    conn.execute("UPDATE tasks SET block_kind='needs_input', last_failure_error=? WHERE id=?",
                 (dead.error_text, task_id))
    kb._append_event(conn, task_id, "blocked", {
        "reason": dead.error_text, "kind": "needs_input", "source_status": retry_status,
    }, run_id=run_id)
