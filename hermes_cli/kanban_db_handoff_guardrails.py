"""Kanban handoff guardrails: hygiene-board PR-contract rejection and the
review-handoff reviewer check.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working. ``kanban_db`` re-imports the public
names at the bottom of the module.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional


def _check_hygiene_contract(
    assignee: Optional[str], completion_contract: Optional[str], board: Optional[str] = None,
) -> None:
    """Reject a PR completion contract on a hygiene coder/planner card: their
    handoff never pushes or opens a PR, so the contract could never be met."""
    if completion_contract in (None, "local-only") or assignee not in ("coder", "planner"):
        return
    if (_kb._slug_or_default(board) if board else _kb.get_current_board()) != "hygiene":
        return
    raise ValueError(
        f"hygiene implementation cards cannot require PR publication "
        f"(completion_contract={completion_contract}): the normal coder/planner handoff "
        "does not push or open PRs. Omit --completion-contract; the reviewer publishes "
        "after a clean review.")


def _conn_board(conn: sqlite3.Connection) -> Optional[str]:
    """Slug of the board ``conn`` is open on: ``DEFAULT_BOARD`` for the default
    DB, the named slug for ``<boards_root>/<slug>/kanban.db``, ``None`` when the
    path (e.g. a ``HERMES_KANBAN_DB`` pin) cannot tell. Paths are compared
    resolved because SQLite reports the real path (symlinked homes, ``/tmp``)."""
    row = conn.execute("PRAGMA database_list").fetchone()
    if not row or not row[2]:
        return None
    path = Path(row[2]).resolve()
    if path.parent.parent == _kb.boards_root().resolve():
        return path.parent.name
    if path == (_kb.kanban_home() / "kanban.db").resolve():
        return _kb.DEFAULT_BOARD
    return None


NO_REREVIEW_PROVENANCE = (
    "re-review has no durable reviewer provenance (the latest changes_requested "
    "event is missing or malformed); pass reviewer= explicitly")


def _check_reassignment_contract(conn: sqlite3.Connection, task_id: str, profile: Optional[str]) -> None:
    profile = _kb._canonical_assignee(profile)
    # completion_contract is immutable after create, so reading it outside a
    # write_txn is safe.
    row = conn.execute("SELECT completion_contract FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row:
        _check_hygiene_contract(profile, row["completion_contract"], _conn_board(conn))


_IMPLEMENTATION_METADATA_KEYS = ("head_sha", "branch", "worktree", "verify_command")


def validate_review_handoff(
    conn: sqlite3.Connection, task_id: str, *, reviewer: Optional[str] = None,
    metadata: Optional[dict] = None,
):
    """Resolve the reviewer for a review handoff, raising ``ValueError`` when an
    implementation handoff (assignee ``coder``/``planner``, or metadata carrying
    ``head_sha``/``branch``/``worktree``/``verify_command``) has none or names
    its own implementer: a null reviewer leaves the implementer assigned in
    ``review``, so the dispatcher re-spawns it to approve its own work.

    Returns the canonical reviewer, falling back to the prior ``changes_requested``
    reviewer; ``None`` for a first non-implementation review; ``False`` when
    re-review provenance is malformed."""
    row = conn.execute(
        "SELECT assignee, current_run_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assignee = _kb._canonical_assignee(row["assignee"]) if row else None
    run_profile = None
    if row and row["current_run_id"] is not None:
        prow = conn.execute(
            "SELECT profile FROM task_runs WHERE id = ?", (row["current_run_id"],)).fetchone()
        run_profile = _kb._canonical_assignee(prow["profile"]) if prow and prow["profile"] else None
    if reviewer is None:
        reviewer = _kb._prior_reviewer(conn, task_id)
        if reviewer is False:
            return False
    reviewer = _kb._canonical_assignee(reviewer)
    keys = {str(k).strip().lower() for k in metadata} if isinstance(metadata, dict) else set()
    implementation = assignee in ("coder", "planner") or any(
        key in keys for key in _IMPLEMENTATION_METADATA_KEYS)
    # The run profile is always the implementer. A never-claimed card assigned to
    # its reviewer ("already applied") has no implementer, so the assignee only
    # counts once a worker ran it or the handoff is an implementation one.
    implementers = {run_profile} if run_profile else set()
    if implementation or run_profile:
        implementers.add(assignee)
    if reviewer and reviewer in implementers:
        raise ValueError(
            f"reviewer {reviewer!r} is the task's implementer; a different reviewer "
            "profile must review handoffs.")
    if not implementation:
        return reviewer
    if not reviewer:
        raise ValueError(
            'reviewer is required for implementation handoffs; pass reviewer="reviewer" '
            "(or another installed reviewer profile) so the implementer cannot reclaim "
            "the review lane.")
    return reviewer


# Imported last: ``kanban_db`` imports this module at its own tail, so it is
# fully populated before this line runs.
from hermes_cli import kanban_db as _kb
