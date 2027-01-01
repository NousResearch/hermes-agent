"""The same-card review handoff (``request_review``) and read-only evidence about the review lane.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound
via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional


def request_review(
    conn: sqlite3.Connection, task_id: str, *, summary: Optional[str] = None,
    metadata: Optional[dict] = None, reviewer: Optional[str] = None,
    expected_run_id: Optional[int] = None, force: bool = False, with_reason: bool = False,
    caller_cwd: Optional[str] = None, deliver_files: bool = True,
):
    """``running``/``ready`` -> ``review``; never touches block recurrence accounting.

    Implementer and reviewer are recorded on the event so requested changes
    route back to the right profile; ``reviewer`` reassigns the task, and on
    re-review defaults to the latest ``changes_requested`` provenance. A live
    claim is only cleared with proof of ownership (``expected_run_id``) or
    ``force=True``. Returns ``bool``, or ``(ok, reason)`` with ``with_reason``.

    ``metadata["artifacts"]`` names the handoff's deliverable
    files; a review handoff is the last implementer transition, and the
    *reviewer's* completion is what cleans the managed scratch workspace up, so
    the files are staged into the task's durable attachments dir here and the
    staged paths ride the ``review_requested`` payload for the notifier to
    upload. A declared artifact that cannot be preserved raises
    :class:`ArtifactPreservationError`, rolling the whole transition back: the
    task stays ``running`` and retryable, with no attachments and no event.
    """

    def _ret(ok: bool, reason: Optional[str] = None):
        return (ok, reason) if with_reason else ok

    summary = _kb.redact_review_value(summary)
    metadata = _kb.redact_review_value(metadata)
    # Resolve + validate the reviewer BEFORE the write txn so a refused handoff
    # is a pure read: a gated card's saved reviewer wins over any caller-supplied
    # name (review routing can never be silently re-pointed), and whoever lands
    # in the review lane must already carry the dispatcher's review skill.
    gate_row = conn.execute(
        "SELECT status, required_reviewer, review_policy FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if gate_row is None:
        return _ret(False, "task not found")
    # Refused before any state, event, claim or assignment changes. A disabled card has
    # no native review. The tool surface also hides kanban_request_review; this check is
    # the control that holds on every route (tool, CLI, dashboard, forced handoff).
    if (gate_row["review_policy"] or "").strip() == "disabled":
        return _ret(
            False,
            f"native review is disabled for {task_id} (review_policy=disabled): finish with "
            f"kanban_complete(summary=...) instead. Nothing changed.",
        )
    reviewer, refusal = _resolve_review_target(
        conn, task_id, (gate_row["required_reviewer"] or "").strip(), reviewer)
    if refusal is not None:
        return _ret(False, refusal)
    # Declared (metadata["artifacts"]) and prose-referenced files
    # must be durable BEFORE anything can clean the scratch workspace up: for a
    # review-bound card the reviewer's completion is the cleanup trigger.
    metadata = _kb._merge_completion_prose_artifacts(
        conn, task_id, metadata, summary=summary, result=None, caller_cwd=caller_cwd)
    now = int(time.time())
    # Staged copies live outside the txn: a rollback after staging must not
    # leave orphans that make the retry stage ``name_1.ext`` beside them.
    staged_copies: list[_kb.Path] = []
    try:
        with _kb.write_txn(conn):
            if not _kb._parents_satisfied(conn, task_id):
                return _ret(False, "parent dependencies are not satisfied")
            trow = conn.execute(
                "SELECT assignee, status, claim_lock, current_run_id, worker_pid, "
                "worker_started_at FROM tasks WHERE id = ?", (task_id,),
            ).fetchone()
            if trow is None:
                return _ret(False, "task not found")
            # Refuse to clear a live worker's claim without proof of ownership
            # (expected_run_id) or an explicit human override (force=True);
            # the same fence as complete_task (_claim_is_live).
            if expected_run_id is None and not force and _kb._claim_is_live(trow):
                return _ret(
                    False, "task is running under a live claim; pass expected_run_id "
                    "(worker ownership) or force=True (explicit operator "
                    "override) instead of clearing the live run's claim",
                )
            reviewer = _kb._canonical_assignee(reviewer)
            # The actor is the run that did the work. ``assignee`` is the actor
            # only while a worker holds the card; on a never-claimed card it is
            # whoever the operator assigned -- possibly the reviewer itself,
            # which is what ``kanban create --assignee <reviewer>`` followed by
            # ``request-review`` produces. Recording the reviewer as its own
            # implementer is worse than recording nothing: request_changes()
            # routes on this field, and it already refuses a handoff that
            # carries no implementer provenance.
            implementer = None
            if trow["current_run_id"] is not None:
                arow = conn.execute(
                    "SELECT profile FROM task_runs WHERE id = ?",
                    (trow["current_run_id"],),
                ).fetchone()
                implementer = arow["profile"] if arow else None
            if implementer is None and trow["assignee"] != reviewer:
                implementer = trow["assignee"]
            assignee_sql = ", assignee = ?" if reviewer is not None else ""
            run_guard = "" if expected_run_id is None else " AND current_run_id = ?"
            params: tuple[Any, ...] = (
                *(() if reviewer is None else (reviewer,)), task_id,
                *(() if expected_run_id is None else (int(expected_run_id),)),
            )
            cur = conn.execute(
                """
                UPDATE tasks
                   SET status        = 'review',
                       claim_lock    = NULL,
                       claim_expires = NULL,
                       worker_pid    = NULL
                """ + assignee_sql + """
                 WHERE id = ?
                   AND status IN ('running', 'ready')
                """ + run_guard,
                params,
            )
            if cur.rowcount != 1:
                return _ret(
                    False, "task is not in running/ready (or expected_run_id did not match the current run)",
                )
            if isinstance(metadata, dict):
                staged_copies = _kb._stage_completion_artifacts(
                    conn, task_id, metadata, now, uploaded_by="kanban_request_review",
                )
            run_id = _kb._end_or_synthesize_run(
                conn, task_id, outcome="review_requested", status="review",
                summary=summary, metadata=metadata, synthesize=bool(summary or metadata),
                profile=implementer,
            )
            payload: dict = {
                "summary": _kb._first_line(summary, 400) or None,
                "implementer": implementer,
                "reviewer": reviewer,
            }
            payload.update(_kb._artifact_event_fields(metadata, deliver_files))
            _kb._append_event(conn, task_id, "review_requested", payload, run_id=run_id)
    except Exception:
        if staged_copies:
            _kb._discard_staged_copies(staged_copies, staged_copies[0].parent)
        raise
    return _ret(True)


def _resolve_review_target(
    conn: sqlite3.Connection, task_id: str, saved_reviewer: str, reviewer: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """``(reviewer, refusal)`` for one handoff. Read-only: a refusal changes nothing."""
    if saved_reviewer:
        if reviewer is not None:
            supplied = _kb._canonical_assignee(reviewer)
            if supplied != saved_reviewer:
                return None, (
                    f"reviewer override is not allowed: {task_id} has required reviewer "
                    f"{saved_reviewer!r} and it is preserved across retries/resume; drop "
                    f"reviewer= (got {supplied!r}). Nothing changed.")
        reviewer = saved_reviewer
    elif reviewer is None:
        reviewer = _prior_reviewer(conn, task_id)
        if reviewer is False:
            return None, (
                "re-review has no durable reviewer provenance (the "
                "latest changes_requested event is missing or "
                "malformed); pass reviewer= explicitly")
        if reviewer is None:
            # First review with nothing saved or supplied: the card would stay
            # assigned to its holder, so that holder must pass the same gates a
            # named reviewer does. Read-only; refused before any write.
            refusal = _kb._unreviewed_holder_refusal(conn, task_id)
            if refusal is not None:
                return None, refusal
    if reviewer:
        reviewer = str(_kb._canonical_assignee(reviewer))
        # Capability, not just existence: routing review to a profile without
        # the skill the dispatcher force-loads would spawn a reviewer that
        # cannot do the job (existence is checked on the surface that accepts
        # a caller-supplied name).
        try:
            if saved_reviewer:
                # Required gate: the saved reviewer must EXIST and carry the skill. A
                # reviewer deleted after creation has no profile home, and the skill
                # resolver then falls back to the bundled tree, which would wrongly
                # report sdlc-review as present for a profile that can no longer spawn.
                from hermes_cli.kanban_validation import require_reviewer

                require_reviewer(reviewer)
            else:
                _kb._require_review_phase_skills(reviewer)
        except ValueError as exc:
            hint = (
                " Routing/capability issue for the orchestrator: the saved reviewer cannot run "
                "review. The required gate never falls back to completion."
                if saved_reviewer else ""
            )
            return None, f"{exc}{hint}"
    return reviewer, None


def _prior_reviewer(conn: sqlite3.Connection, task_id: str):
    """Reviewer recorded by the latest ``changes_requested`` run's event.
    ``None`` = first review (no such run); ``False`` = a run exists but its
    provenance is missing/malformed."""
    changes_run = conn.execute(
        "SELECT id FROM task_runs "
        "WHERE task_id = ? AND outcome = 'changes_requested' "
        "ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    if changes_run is None:
        return None
    changes_event = _kb._latest_event(conn, task_id, "changes_requested", changes_run["id"])
    reviewer = _kb._json_dict(_kb._row_get(changes_event, "payload")).get("reviewer")
    return reviewer if isinstance(reviewer, str) and reviewer.strip() else False


def review_association(conn: sqlite3.Connection, task_id: str) -> dict:
    """Read-only evidence about the review lane on ``task_id`` (never mutates).

    The review flow is SAME-CARD: ``request_review`` parks this card in
    ``review`` and the dispatcher's ``claim_review_task`` claims the SAME card
    into a new reviewer run, identified by that run's ``claimed`` event
    carrying ``source_status='review'``. Nothing here is inferred into a second
    card: blocking this card stops its own review run, and what an archive
    affects is surfaced by the ordinary dependency graph (``linked``) plus the
    archive impact receipt — dependents are reported, never mutated on this
    card's behalf.
    """
    empty: dict = {
        "task_id": task_id, "found": False, "lane": "same_card", "status": None,
        "reviewer": None, "active_review_run": None, "review_runs": [], "linked": [],
    }
    trow = conn.execute(
        "SELECT status, assignee, current_run_id FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    if trow is None:
        return empty
    handoff = _kb._json_dict(_kb._row_get(_kb._latest_event(conn, task_id, "review_requested"), "payload"))
    reviewer = _kb._nonblank_str(handoff.get("reviewer"))
    claimed = {
        int(r["run_id"]): _kb._json_dict(r["payload"])
        for r in conn.execute(
            "SELECT run_id, payload FROM task_events "
            "WHERE task_id = ? AND kind = 'claimed' AND run_id IS NOT NULL",
            (task_id,),
        ).fetchall()
    }
    review_runs = [
        {"id": int(r["id"]), "profile": r["profile"], "status": r["status"],
         "outcome": r["outcome"], "started_at": r["started_at"], "ended_at": r["ended_at"]}
        for r in conn.execute(
            "SELECT id, profile, status, outcome, started_at, ended_at "
            "FROM task_runs WHERE task_id = ? ORDER BY id", (task_id,),
        ).fetchall()
        if claimed.get(int(r["id"]), {}).get("source_status") == "review"
    ]
    current = int(trow["current_run_id"] or 0)
    linked = [
        {"id": r["id"], "title": r["title"], "status": r["status"],
         "assignee": r["assignee"], "current_run_id": r["current_run_id"]}
        for r in conn.execute(
            "SELECT t.id, t.title, t.status, t.assignee, t.current_run_id "
            "FROM task_links l JOIN tasks t ON t.id = l.child_id "
            "WHERE l.parent_id = ? ORDER BY t.id", (task_id,),
        ).fetchall()
    ]
    return {
        "task_id": task_id, "found": True, "lane": "same_card",
        "status": trow["status"], "reviewer": reviewer,
        "active_review_run": next((r for r in review_runs if r["id"] == current), None),
        "review_runs": review_runs, "linked": linked,
    }


from hermes_cli import kanban_db as _kb  # bottom import: cycle breaking
