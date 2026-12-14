"""Board-enforced swarm verdicts: the contract a swarm verifier completes under.

``kanban_swarm.create_swarm`` records one contract per verifier card as a
``swarm_gate_contract`` event (events are written only by the kernel, so a
worker cannot forge or edit one). ``kanban_db.complete_task`` consults it:

* no contract -> the card completes exactly as before (ordinary tasks);
* ``metadata.gate == "pass"`` -> completes only when no worker in the contract
  re-completed after the verifier's run started; a stale pass requeues the
  verifier for a fresh review instead of releasing synthesis;
* ``metadata.gate == "fail"`` with ``findings`` naming workers -> those workers
  (and only those) are reopened with the finding, the verifier waits for them
  again, and after ``repair_rounds`` failed rounds the verifier goes to
  ``review`` for the swarm owner instead;
* anything else -> refused with the exact expected shape, nothing changes.

The board module is reached late-bound as ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Optional

CONTRACT_EVENT = "swarm_gate_contract"
REPAIRS_EVENT = "swarm_repairs_requested"
DEFAULT_REPAIR_ROUNDS = 2
_FINDING_LIMIT = 2000


class SwarmGateError(ValueError):
    """A swarm verifier's completion did not meet its contract; nothing changed
    unless the message says the review was requeued."""


class SwarmRepairRouted(SwarmGateError):
    """A failing verdict was recorded: repairs went to the named workers (or the
    verifier was escalated to review). The verifier's run is closed."""

    def __init__(self, message: str, *, routed: dict[str, str], escalated: bool):
        super().__init__(message)
        self.routed = routed
        self.escalated = escalated


def record_contract(
    conn: sqlite3.Connection, verifier_id: str, *, root_id: str, worker_ids: list[str],
    synthesizer_id: str, owner: str, repair_rounds: int = DEFAULT_REPAIR_ROUNDS,
) -> None:
    """Write the immutable contract inside the caller's create transaction."""
    from hermes_cli import kanban_db as _kb
    _kb._append_event(conn, verifier_id, CONTRACT_EVENT, {
        "root_id": root_id, "worker_ids": list(worker_ids), "synthesizer_id": synthesizer_id,
        "owner": owner, "repair_rounds": int(repair_rounds),
    })


def contract_for(conn: sqlite3.Connection, task_id: str) -> Optional[dict[str, Any]]:
    """The FIRST contract recorded on *task_id*, or ``None`` for ordinary cards."""
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id LIMIT 1",
        (task_id, CONTRACT_EVENT),
    ).fetchone()
    if row is None:
        return None
    try:
        payload = json.loads(row["payload"] or "{}")
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _newer_worker_runs(conn: sqlite3.Connection, contract: dict, since_run_id: int) -> list[tuple[str, int]]:
    workers = [str(w) for w in contract.get("worker_ids") or []]
    if not workers:
        return []
    marks = ",".join("?" for _ in workers)
    rows = conn.execute(
        f"SELECT task_id, MAX(id) AS run_id FROM task_runs WHERE task_id IN ({marks}) "
        "AND outcome = 'completed' AND id > ? GROUP BY task_id ORDER BY task_id",
        (*workers, int(since_run_id)),
    ).fetchall()
    return [(r["task_id"], int(r["run_id"])) for r in rows]


def _reviewed_runs(conn: sqlite3.Connection, contract: dict) -> dict[str, Optional[int]]:
    out: dict[str, Optional[int]] = {}
    for worker in contract.get("worker_ids") or []:
        row = conn.execute(
            "SELECT MAX(id) AS run_id FROM task_runs WHERE task_id = ? AND outcome = 'completed'",
            (worker,),
        ).fetchone()
        out[str(worker)] = int(row["run_id"]) if row and row["run_id"] is not None else None
    return out


def _verifier_run(conn: sqlite3.Connection, task_id: str) -> tuple[Optional[str], Optional[int]]:
    row = conn.execute("SELECT status, current_run_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        return None, None
    run = row["current_run_id"]
    return row["status"], (int(run) if run is not None else None)


def settle_verdict(
    conn: sqlite3.Connection, task_id: str, metadata: Optional[dict], expected_run_id: Optional[int],
) -> Optional[dict]:
    """Pre-transaction gate for ``complete_task``; returns the metadata to store.

    Ordinary cards pass through untouched. A swarm verifier must carry a
    verdict; see the module docstring for each outcome.
    """
    contract = contract_for(conn, task_id)
    if contract is None:
        return metadata
    meta = metadata if isinstance(metadata, dict) else {}
    gate = str(meta.get("gate") or "").strip().lower()
    if gate == "fail":
        route_repairs(conn, task_id, contract, meta, expected_run_id)
    if gate != "pass":
        raise SwarmGateError(
            "this card is a swarm verifier: complete it with metadata {\"gate\": \"pass\"} when every "
            "worker's evidence is sufficient, or {\"gate\": \"fail\", \"findings\": [{\"task_id\": "
            "\"<worker id>\", \"finding\": \"<what is missing>\"}]} to send repairs to the workers "
            "that own them. Nothing changed."
        )
    _requeue_if_stale(conn, task_id, contract)
    return {**meta, "gate": "pass", "reviewed_runs": _reviewed_runs(conn, contract)}


def assert_current(conn: sqlite3.Connection, task_id: str) -> None:
    """In-transaction recheck: a worker re-completing between :func:`settle_verdict`
    and the write never lets a stale pass through."""
    contract = contract_for(conn, task_id)
    if contract is None:
        return
    _status, run_id = _verifier_run(conn, task_id)
    if run_id is not None and _newer_worker_runs(conn, contract, run_id):
        raise SwarmGateError("worker evidence changed while this pass was being recorded; retry the review.")


def _requeue_if_stale(conn: sqlite3.Connection, task_id: str, contract: dict) -> None:
    from hermes_cli import kanban_db as _kb
    status, run_id = _verifier_run(conn, task_id)
    if run_id is None:
        return  # Manual completion with no review run: the caller attests now.
    newer = _newer_worker_runs(conn, contract, run_id)
    if not newer:
        return
    changed = ", ".join(f"{tid} (run {rid})" for tid, rid in newer)
    with _kb.write_txn(conn):
        _kb._end_run(conn, task_id, outcome="stale_inputs", status="reclaimed",
                     summary=f"pass refused: worker evidence changed after this review began: {changed}")
        conn.execute(
            "UPDATE tasks SET status = 'ready', claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
            "WHERE id = ? AND status = ?", (task_id, status),
        )
        _kb._append_event(conn, task_id, "swarm_gate_stale", {"changed": [t for t, _ in newer]}, run_id=run_id)
    raise SwarmGateError(
        f"pass refused: worker evidence changed after this review began ({changed}). The review was "
        "requeued so a fresh run checks the current outputs; stop here."
    )


def _parse_findings(contract: dict, meta: dict) -> dict[str, str]:
    workers = {str(w) for w in contract.get("worker_ids") or []}
    raw = meta.get("findings")
    findings: dict[str, str] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("task_id") or "").strip()
        text = str(item.get("finding") or "").strip()
        if tid in workers and text:
            findings[tid] = (findings.get(tid, "") + "\n" + text).strip()[:_FINDING_LIMIT]
    if not findings:
        raise SwarmGateError(
            "a failing swarm verdict needs findings naming the responsible workers: "
            f"[{{\"task_id\": <one of {', '.join(sorted(workers))}>, \"finding\": \"...\"}}]. Nothing changed."
        )
    return findings


def route_repairs(
    conn: sqlite3.Connection, task_id: str, contract: dict, meta: dict, expected_run_id: Optional[int],
) -> None:
    """Reopen only the workers a failing verdict names, or escalate after the round limit.

    Always raises :class:`SwarmRepairRouted` (success) or :class:`SwarmGateError`.
    """
    from hermes_cli import kanban_db as _kb
    findings = _parse_findings(contract, meta)
    limit = int(contract.get("repair_rounds") or DEFAULT_REPAIR_ROUNDS)
    owner = str(contract.get("owner") or "") or None
    verdict = {"gate": "fail", "findings": [{"task_id": k, "finding": v} for k, v in findings.items()]}
    rounds = conn.execute(
        "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?", (task_id, REPAIRS_EVENT),
    ).fetchone()[0]
    if rounds >= limit:
        # The shared review handoff closes the run and records provenance.
        ok, why = _kb.request_review(
            conn, task_id, summary=f"swarm repairs failed {rounds} round(s); needs the owner's decision",
            metadata=verdict, reviewer=owner, expected_run_id=expected_run_id, force=True, with_reason=True,
        )
        if not ok:
            raise SwarmGateError(f"could not escalate the failing verdict: {why}. Nothing changed.")
        raise SwarmRepairRouted(
            f"verdict recorded: repairs already failed {rounds} round(s), the limit; this verifier moved to "
            f"review for {owner or 'the swarm owner'}. Synthesis stays locked. Stop here.",
            routed={}, escalated=True,
        )
    with _kb.write_txn(conn):
        status, run_id = _verifier_run(conn, task_id)
        if status not in ("running", "ready"):
            raise SwarmGateError(f"verifier is {status}; only an active review can record a verdict.")
        if expected_run_id is not None and run_id != int(expected_run_id):
            raise SwarmGateError("run_id mismatch: this review run is no longer current.")
        terminations = _reopen_owners(conn, task_id, findings, rounds + 1, verdict, contract)
    for pid, claim_lock, started_at in terminations:
        _kb._terminate_reclaimed_worker(pid, claim_lock, started_at=started_at)
    _kb.recompute_ready(conn)
    raise SwarmRepairRouted(
        f"verdict recorded: repairs routed to {', '.join(sorted(findings))} (round {rounds + 1} of {limit}). "
        "This review is closed and re-runs on only the repaired evidence once they finish. Stop here.",
        routed=findings, escalated=False,
    )


def _reopen_owners(
    conn: sqlite3.Connection, task_id: str, findings: dict[str, str], round_no: int, verdict: dict,
    contract: dict,
) -> list[tuple]:
    """Close this review run, then reopen each named worker through the shared
    done-reopen path so every descendant (other group verifiers included) is
    re-gated. Returns the descendant terminations to drain after commit."""
    from hermes_cli import kanban_db as _kb
    now = int(time.time())
    author = (conn.execute("SELECT assignee FROM tasks WHERE id = ?", (task_id,)).fetchone() or [None])[0]
    author = author or "swarm-verifier"
    # The verifier leaves the running set first, so the invalidation below
    # never reclaims (or kills) the very worker recording this verdict.
    _kb._end_run(conn, task_id, outcome="repairs_requested", status="done",
                 summary=f"round {round_no}: repairs sent to {', '.join(sorted(findings))}", metadata=verdict)
    conn.execute(
        "UPDATE tasks SET status = 'todo', claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
        "WHERE id = ?", (task_id,),
    )
    terminations: list[tuple] = []
    for worker, finding in findings.items():
        conn.execute(
            "UPDATE tasks SET status = 'ready', completed_at = NULL WHERE id = ? AND status = 'done'",
            (worker,),
        )
        _kb._insert_comment(conn, worker, author,
                            f"Repair requested by verifier {task_id} (round {round_no}):\n{finding}", now)
        _kb._append_event(conn, worker, "swarm_repair_requested",
                          {"verifier": task_id, "round": round_no, "finding": finding[:400]})
        terminations += _kb.invalidate_descendants_for_parent_reopen(conn, worker, author=author)["terminations"]
    kept = [w for w in contract.get("worker_ids") or [] if w not in findings]
    _kb._insert_comment(
        conn, task_id, author,
        f"Round {round_no} re-check: only {', '.join(sorted(findings))} changed; "
        f"{', '.join(kept) or 'no other worker'} already passed and need no re-review.", now,
    )
    _kb._append_event(conn, task_id, REPAIRS_EVENT, {"round": round_no, "workers": sorted(findings)})
    return terminations
