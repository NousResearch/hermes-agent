"""``hermes kanban edit --completion-contract``: replace a card's PR-acceptance
contract in place, with the old and the new value recorded as a task event.

The contract is a gate, not a task field: loosening it after the fact re-grades
work the card was already judged on, so the change is audited and refused while
a live worker claim owns the card. Kept out of ``hermes_cli.kanban_db`` (which is
at its FILE_LINES ratchet); the origin-resident helpers are reached late-bound
through ``_kb`` so the import cycle stays broken.
"""

from __future__ import annotations

import sqlite3

from hermes_cli.kanban_pr_acceptance import validate_contract

# What ``prepare_acceptance`` reads as "no contract at all": a card that never
# set one stores NULL and is gated exactly like an explicit ``local-only``.
NO_CONTRACT = "local-only"


def set_completion_contract(
    conn: sqlite3.Connection, task_id: str, contract: str
) -> bool:
    """Replace the card's completion contract; ``True`` once the new value stands.

    ``contract`` is validated with
    :func:`~hermes_cli.kanban_pr_acceptance.validate_contract` -- anything but
    ``local-only``, ``OWNER/REPO``, or an exact GitHub PR URL raises
    ``ValueError`` before any write. An unknown id, and an ``archived`` card, are
    refused (``False``): the archive is terminal and has no path back. A card
    running under a live worker claim raises
    :class:`~hermes_cli.kanban_db.LiveClaimError`, the same fence
    :func:`~hermes_cli.kanban_db.complete_task` applies -- the contract a running
    worker is about to be judged against must not change underneath it. Setting
    the value the gate already reads (``local-only`` on a card that never set
    one) is a no-op that records no event.
    """
    from hermes_cli import kanban_db as _kb

    new = validate_contract(contract)
    with _kb.write_txn(conn):
        row = conn.execute(
            "SELECT status, claim_lock, worker_pid, worker_started_at, completion_contract "
            "FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if row is None or row["status"] == "archived":
            return False
        if _kb._claim_is_live(row):
            raise _kb.LiveClaimError(task_id)
        old = row["completion_contract"] or NO_CONTRACT
        if old == new:
            return True
        conn.execute(
            "UPDATE tasks SET completion_contract = ? WHERE id = ?", (new, task_id)
        )
        _kb._append_event(
            conn, task_id, "completion_contract_changed", {"from": old, "to": new}
        )
        return True
