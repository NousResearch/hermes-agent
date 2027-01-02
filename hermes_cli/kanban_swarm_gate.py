"""The check a Kanban swarm must pass before its final write-up starts.

``create_swarm`` records a contract on the verifier card (the workers it checks, the swarm root,
how many repair rounds are allowed). ``complete_task`` asks :func:`settle_verdict` before it
completes any card; only a card with a contract is affected:

* ``{"gate": "pass"}``: the card completes, which releases the synthesizer.
* ``{"gate": "fail", "findings": [{"task_id", "finding"}]}``: each named worker card reopens with
  its finding, and the verifier waits for them and runs again. Past the allowed rounds the verifier
  blocks for a person and the swarm root says why.
* anything else: :class:`SwarmGateError`, nothing changes, the message asks for a verdict.

The contract is a ``task_events`` row that ``gc_events`` keeps for the life of the card. Verifier
cards without one (swarms created before the check existed) complete as they always did.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional

from hermes_cli import kanban_db as _kb
from hermes_cli.kanban_comment_origin import agent_origin

CONTRACT_EVENT = "swarm_gate_contract"
REPAIR_EVENT = "swarm_repair_requested"
_ROUND_EVENT = "swarm_repair_round"
DEFAULT_REPAIR_ROUNDS = 2


class SwarmGateError(ValueError):
    """The verdict is missing, malformed or not this caller's to give; nothing changed."""


def record_contract(
    conn: sqlite3.Connection, verifier_id: str, *, root_id: str, worker_ids: list[str], repair_rounds: int,
) -> None:
    """Attach the contract to a new verifier card, inside the transaction that creates the swarm."""
    _kb._append_event(conn, verifier_id, CONTRACT_EVENT, {
        "root_id": root_id, "worker_ids": list(worker_ids), "repair_rounds": int(repair_rounds),
    })


def repair_pending(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether a failed check reopened this card and it has not completed since: the dispatcher must
    start it now, whatever its earlier success or pull request would otherwise hold back."""
    row = conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? AND kind IN (?, 'completed') ORDER BY id DESC LIMIT 1",
        (task_id, REPAIR_EVENT),
    ).fetchone()
    return row is not None and row["kind"] == REPAIR_EVENT


def settle_verdict(
    conn: sqlite3.Connection, task_id: str, metadata: Any, *, expected_run_id: Optional[int], force: bool,
) -> bool:
    """True when a failing verdict was carried out here, so the card must not complete. False lets
    ``complete_task`` go on: an ordinary card, or a pass."""
    contract = _kb._json_dict(_kb._row_get(_kb._latest_event(conn, task_id, CONTRACT_EVENT), "payload"))
    if not contract:
        return False
    metadata = metadata if isinstance(metadata, dict) else {}
    verdict = str(metadata.get("gate") or "").strip().lower()
    if verdict == "pass":
        return False
    workers = [w for w in contract["worker_ids"] if _kb._task_status(conn, w) == "done"]
    if verdict != "fail":
        raise SwarmGateError(
            f"{task_id} is the check of a swarm, so it needs a verdict in its metadata and the final write-up "
            f"waits for a pass. Complete it with {{\"gate\": \"pass\"}} when every worker's evidence is "
            f"sufficient, or {_fail_shape(workers)} to send the work back. Nothing changed."
        )
    findings = _findings(metadata, workers)
    run_id, rounds = _open_review(conn, task_id, expected_run_id, force)
    limit = contract["repair_rounds"]
    if rounds >= limit:
        _stop(conn, task_id, contract["root_id"], findings, limit, run_id)
    else:
        _send_back(conn, task_id, findings, f"{rounds + 1} of {limit}", run_id)
    return True


def _fail_shape(workers: list[str]) -> str:
    return ("{\"gate\": \"fail\", \"findings\": [{\"task_id\": \"<worker card>\", \"finding\": \"<what is wrong "
            f"or missing>\"}}]}} (worker cards: {', '.join(workers) or 'none left to reopen'})")


def _findings(metadata: dict, workers: list[str]) -> dict[str, str]:
    """``{worker card: what it must fix}``. One unusable entry refuses the whole verdict: dropping it
    would lose a finding without the verifier knowing."""
    raw = metadata.get("findings")
    found: dict[str, str] = {}
    for item in raw if isinstance(raw, list) else []:
        item = item if isinstance(item, dict) else {}
        worker, text = str(item.get("task_id") or "").strip(), str(item.get("finding") or "").strip()
        if worker not in workers or not text:
            found = {}
            break
        text = str(_kb.redact_review_value(text))
        found[worker] = f"{found[worker]}\n{text}" if worker in found else text
    if not found:
        raise SwarmGateError(
            f"a failed check must say which worker fixes what: {_fail_shape(workers)}. Nothing changed.")
    return found


def _open_review(
    conn: sqlite3.Connection, task_id: str, expected_run_id: Optional[int], force: bool,
) -> tuple[Optional[int], int]:
    """``(current run, repair rounds used)`` once the caller may speak for this check: the same
    ownership rule as ``complete_task``. Rounds restart when a person unblocks the card."""
    row = conn.execute(
        "SELECT status, current_run_id, claim_lock, worker_pid, worker_started_at FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if expected_run_id is None and not force and _kb._claim_is_live(row):
        raise _kb.LiveClaimError(task_id)
    if row["status"] not in ("running", "ready") or (
            expected_run_id is not None and row["current_run_id"] != int(expected_run_id)):
        raise SwarmGateError(f"this run is no longer the open check of {task_id} (now {row['status']}). Nothing changed.")
    rounds = conn.execute(
        "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ? AND id > COALESCE("
        "(SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'unblocked'), 0)",
        (task_id, _ROUND_EVENT, task_id),
    ).fetchone()[0]
    return row["current_run_id"], rounds


def _lines(findings: dict[str, str]) -> str:
    return "\n".join(f"- {worker}: {text}" for worker, text in findings.items())


def _stop(
    conn: sqlite3.Connection, task_id: str, root_id: str, findings: dict[str, str], limit: int, run_id: Optional[int],
) -> None:
    """Out of repair rounds: block the check for a person and say why on the swarm root."""
    tried = f"after {limit} repair round{'' if limit == 1 else 's'}" if limit else "and no repair rounds are allowed"
    reason = f"The swarm's check failed {tried}:\n{_lines(findings)}"
    if not _kb.block_task(conn, task_id, reason=reason, kind="needs_input", expected_run_id=run_id):
        raise SwarmGateError(f"{task_id} changed while its verdict was being recorded. Nothing changed.")
    _kb.add_comment(
        conn, root_id, _author(conn, task_id),
        f"Swarm stopped, no final write-up. {reason}\n"
        f"To go on, unblock {task_id} (checks again, with new repair rounds), or accept the work as it is: "
        f"hermes kanban complete {task_id} --summary \"<why>\" --metadata '{{\"gate\": \"pass\"}}'",
        origin=agent_origin(task_id),
    )


def _author(conn: sqlite3.Connection, task_id: str) -> str:
    return conn.execute("SELECT assignee FROM tasks WHERE id = ?", (task_id,)).fetchone()["assignee"] or "verifier"


def _send_back(
    conn: sqlite3.Connection, task_id: str, findings: dict[str, str], round_label: str, run_id: Optional[int],
) -> None:
    """Close this check, reopen each named worker with its finding, re-gate everything below them."""
    author = _author(conn, task_id)
    terminations: list[tuple] = []
    with _kb.write_txn(conn):
        # The verifier leaves ``running`` first, so re-gating the workers' descendants below never
        # kills the process that is recording this verdict.
        claimed = conn.execute(
            "UPDATE tasks SET status = 'todo', claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
            "WHERE id = ? AND status IN ('running', 'ready') AND current_run_id IS ?", (task_id, run_id),
        ).rowcount
        if claimed != 1:
            raise SwarmGateError(f"{task_id} changed while its verdict was being recorded. Nothing changed.")
        ended = _kb._end_or_synthesize_run(
            conn, task_id, outcome="repairs_requested", status="repairs_requested", synthesize=True,
            summary=f"Check failed (repair round {round_label}):\n{_lines(findings)}",
        )
        _kb._append_event(conn, task_id, _ROUND_EVENT, {"round": round_label, "workers": sorted(findings)}, run_id=ended)
        for worker, text in findings.items():
            reopened = conn.execute(
                "UPDATE tasks SET status = 'ready', completed_at = NULL, consecutive_failures = 0 "
                "WHERE id = ? AND status = 'done'", (worker,),
            ).rowcount
            if reopened != 1:
                raise SwarmGateError(f"{worker} is no longer done, so it cannot be sent back. Nothing changed.")
            _kb._insert_comment(
                conn, worker, author, f"The swarm's check ({task_id}) failed on this card, repair round "
                f"{round_label}. Fix this, then complete the card again:\n{text}", int(time.time()),
                origin=agent_origin(task_id),
            )
            _kb._append_event(conn, worker, REPAIR_EVENT, {"verifier": task_id, "round": round_label, "finding": text[:400]})
            terminations += _kb.invalidate_descendants_for_parent_reopen(conn, worker, author=author)["terminations"]
    for pid, claim_lock, started_at in terminations:
        _kb._terminate_reclaimed_worker(pid, claim_lock, started_at=started_at)
