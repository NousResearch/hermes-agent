"""The archive policy shared by the CLI, the dashboard and the agent tool.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound
via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import sqlite3
from typing import Any, Optional


def archive_refusal_reason(task_id: str, status: Optional[str]) -> Optional[str]:
    """Why a direct archive of ``status`` is refused, or ``None`` when allowed.

    One shared sentence for every archive surface (DB lifecycle, operator CLI,
    dashboard, agent tool) so the guard and its explanation cannot drift."""
    if status is None or status not in _kb.ARCHIVE_PROTECTED_STATUSES:
        return None
    action = {
        "ready": "fence it from the dispatcher",
        "running": "stop the worker",
        "review": "stop the review",
    }[status]
    return (
        f"{task_id} is {status!r} — work in flight; {action} first by blocking it "
        f"(`hermes kanban block {task_id} <reason>`, or kanban_block), then archive. "
        f"Nothing changed."
    )


def _archive_row(conn: sqlite3.Connection, task_id: str):
    """``archive_task``'s diagnostic pre-read: the whole row the refusal copy needs.

    Deliberately separate from (and weaker than) the guard: a transition that
    lands between this read and the guarded UPDATE makes the archive lose on
    ``rowcount != 1`` instead of archiving from a stale row."""
    return conn.execute(
        "SELECT status, worker_pid, worker_started_at FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()


def archive_task(
    conn: sqlite3.Connection, task_id: str, *, with_reason: bool = False,
    event_payload: Optional[dict] = None,
) -> Any:
    """Archive a task under the shared archive policy.

    One policy for every surface (DB lifecycle, operator CLI, dashboard, agent
    tool), so none of them can drift or bypass the others:

    * ``ready`` / ``running`` / ``review`` are work in flight and are refused
      with the block/stop-first copy from :func:`archive_refusal_reason`;
      nothing is written on refusal.
    * every other status archives directly, including legacy/unrecognized raw
      statuses (``completed`` and friends): unknown is not refused.
    * ``archived`` keeps its already-archived refusal; no second event is written.
    * a live worker identity (``worker_pid`` + start-time fingerprint) blocks the
      archive until that process can be proven gone. A block whose stop could not
      be verified leaves exactly this identity on the row, so the archive refuses.

    The guard is the SAME statement as the flip, inside this IMMEDIATE txn, so a
    concurrent transition cannot slip between the check and the archive: the
    loser sees ``rowcount != 1`` and changes nothing. ``with_reason=True``
    returns ``(ok, reason)`` for a caller that must quote the precise refusal.

    ``event_payload`` is written as THIS event's payload in the same guarded
    flip. The agent tool passes its provenance (``source``/``actor``/``reason``)
    so the archive carries who/why for later audit; the operator CLI and the
    dashboard pass none and keep the payload-less ``archived`` event.
    """
    if event_payload is not None and not isinstance(event_payload, dict):
        raise ValueError(
            f"event_payload must be a dict or None, got {type(event_payload).__name__}")

    def _ret(ok: bool, reason: Optional[str] = None):
        return (ok, reason) if with_reason else ok

    with _kb.write_txn(conn):
        row = _kb._archive_row(conn, task_id)  # resolved on kanban_db, where tests and callers patch it
        if not row:
            return _ret(False, f"no such task: {task_id}")
        status = row["status"]
        if status == "archived":
            return _ret(False, f"{task_id} is already archived; nothing changed")
        refusal = archive_refusal_reason(task_id, status)
        if refusal is not None:
            return _ret(False, refusal)
        # A status alone is not "no work in flight": a live worker identity keeps
        # the card unarchivable until that process can be proven gone.
        pid, started_at = row["worker_pid"], row["worker_started_at"]
        if pid and _kb._worker_alive(pid, started_at):
            return _ret(False, (
                f"{task_id} still has a live worker (pid {int(pid)}); its execution "
                f"cannot be proven stopped, so nothing was archived. Stop the worker "
                f"(blocking the card stops it) and retry."
            ))
        # The guard lives in the UPDATE predicate itself: the pre-read above is
        # only for diagnostics/refusal copy, never the authority.
        guard = "id = ? AND status NOT IN ('ready', 'running', 'review')"
        params: list[Any] = [task_id]
        if pid:
            # The liveness probe above is authoritative: if the recorded identity
            # moved underneath us, lose the race rather than archive blind.
            guard += " AND (worker_pid IS NULL OR worker_pid = ?)"
            params.append(pid)
        cur = conn.execute(
            "UPDATE tasks SET status = 'archived', "
            "    claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
            f"WHERE {guard}",
            tuple(params),
        )
        if cur.rowcount != 1:
            return _ret(False, (
                f"{task_id} changed concurrently; nothing was archived — re-read the "
                f"card and retry"
            ))
        # Leaked run on a non-running card: close it so history isn't orphaned.
        run_id = _kb._end_run(
            conn, task_id, outcome="reclaimed", status="reclaimed",
            summary="task archived with run still active",
        )
        _kb._append_event(conn, task_id, "archived", event_payload, run_id=run_id)
    # ``archived`` parents no longer block children; promote them now.
    _kb.recompute_ready(conn)
    # Reap the workspace on archive too (never-completed tasks kept it forever).
    _kb._cleanup_workspace(conn, task_id)
    return _ret(True, None)


from hermes_cli import kanban_db as _kb  # bottom import: cycle breaking
