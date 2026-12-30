"""The atomic ``triage -> todo`` rewrite behind ``specify`` and a decomposition without children."""

from __future__ import annotations

import sqlite3
import time
from typing import Any, NamedTuple, Optional

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_triage.hold import is_loop_parked, release_loop_park


class ProposalInput(NamedTuple):
    """Card fields that determine the prompt and routing for automatic decomposition."""

    title: str
    body: Optional[str]
    assignee: Optional[str]

    def matches(self, row: sqlite3.Row) -> bool:
        return self == (row["title"], row["body"], row["assignee"])


def specify_triage_task(
    conn: sqlite3.Connection, task_id: str, *, title: Optional[str] = None,
    body: Optional[str] = None, assignee: Optional[str] = None, author: Optional[str] = None,
    allow_loop_parked: bool = False, expected: Optional[ProposalInput] = None,
) -> bool:
    """Update title/body/assignee (when given) and move ``triage -> todo`` in one
    txn; False when no longer in triage or the proposal is stale. Lands in ``todo`` (not ``ready``) so parent
    gating still applies; the audit comment is written only when a field changed.
    A held card is refused unless ``allow_loop_parked``: the caller acts for a person who named it.
    """
    if title is not None and not title.strip():
        raise ValueError("title cannot be blank")
    assignee = kb._canonical_assignee(assignee)
    with kb.write_txn(conn):
        existing = conn.execute(
            "SELECT title, body, assignee FROM tasks WHERE id = ? AND status = 'triage'",
            (task_id,),
        ).fetchone()
        if existing is None or (not allow_loop_parked and is_loop_parked(conn, task_id)):
            return False
        if expected is not None and not expected.matches(existing):
            return False
        sets: list[str] = ["status = 'todo'"]
        params: list[Any] = []
        changed_fields: list[str] = []
        if title is not None and title.strip() != (existing["title"] or ""):
            sets.append("title = ?")
            params.append(title.strip())
            changed_fields.append("title")
        if body is not None and (body or "") != (existing["body"] or ""):
            sets.append("body = ?")
            params.append(body)
            changed_fields.append("body")
        if assignee is not None and assignee != (existing["assignee"] or None):
            sets.append("assignee = ?")
            params.append(assignee)
            changed_fields.append("assignee")
        params.append(task_id)
        cur = conn.execute(
            f"UPDATE tasks SET {', '.join(sets)} "
            f"WHERE id = ? AND status = 'triage'", tuple(params),
        )
        if cur.rowcount != 1:
            return False
        if changed_fields and author and author.strip():
            # Not add_comment (own txn + 'commented' event); 'specified' below records it.
            kb._insert_comment(
                conn, task_id, author.strip(),
                "Specified — updated " + ", ".join(changed_fields) + " and promoted to todo.",
                int(time.time()),
            )
        if allow_loop_parked:
            release_loop_park(conn, task_id)
        kb._append_event(
            conn, task_id, "specified",
            {"changed_fields": changed_fields} if changed_fields else None,
        )
    # Own IMMEDIATE txn (outside the one above): a parent-free specified task
    # flips to 'ready' now instead of idling until the next tick.
    kb.recompute_ready(conn)
    return True
