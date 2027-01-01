"""Review gate and review policy: who may receive a card, and when an implementation run may close it.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound
via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import sqlite3
from typing import Iterable, Optional


def _require_task_skills(profile: str, skills: Optional[Iterable[str]]) -> None:
    """Explicit forced skills must resolve in ``profile``'s effective library."""
    from hermes_cli.kanban_validation import require_skills

    require_skills(profile, skills)


def _require_required_reviewer(profile: str) -> str:
    """A saved reviewer must exist AND carry the dispatcher's review skill."""
    from hermes_cli.kanban_validation import require_reviewer

    return require_reviewer(profile)


def _require_review_phase_skills(profile: str) -> None:
    """Review routing may only land on a profile that already carries the skill
    the dispatcher force-loads for a review-lane worker (existence of the
    profile itself is the checking surface's job — this is capability)."""
    from hermes_cli.kanban_validation import REVIEW_SKILLS, require_skills

    require_skills(profile, REVIEW_SKILLS)


def _check_create_gates(
    assignee: Optional[str], skills: Optional[list[str]], reviewer: Optional[str], review_policy: Optional[str],
) -> tuple[Optional[str], str]:
    """``(saved reviewer, review policy)`` for a new card. Read-only, and run before any
    side effect: a refusal here leaves no task row, edge, event or workspace.

    Explicit forced skills must resolve in the ASSIGNEE's effective skill library; a mixed
    valid/missing list is rejected as one unit. Omitted skills keep their historical
    behaviour. A reviewer installs the review gate and must both exist and carry the
    dispatcher's review skill.
    """
    from hermes_cli.kanban_validation import check_review_policy

    if skills and assignee:
        _require_task_skills(assignee, skills)
    # Policy verdict on the RAW inputs FIRST: a contradictory request is refused as a
    # conflict (not as a reviewer-profile error) and before any profile lookup.
    policy = check_review_policy(review_policy, reviewer)
    if reviewer is None:
        return None, policy
    if not str(reviewer).strip():
        raise ValueError("reviewer must be a non-empty profile name")
    return _require_required_reviewer(reviewer), policy


def review_gate_env(task) -> dict:
    """Startup context for a review-gated card; ``{}`` when the card is ungated.

    ``HERMES_KANBAN_RUN_PHASE`` carries the dispatcher's own claim decision
    (only the review lane earns ``review``), never a profile string the child
    could have influenced. Both values are conveniences for tool visibility —
    ``complete_task`` re-derives the same verdict from lifecycle/run state, so
    a spoofed or absent env var changes nothing about what the backend accepts.
    """
    if (getattr(task, "review_policy", None) or "") == "disabled":
        # Tool visibility only: kb.request_review refuses a disabled card from the row.
        return {"HERMES_KANBAN_REVIEW_POLICY": "disabled"}
    if not task.required_reviewer:
        return {}
    return {
        "HERMES_KANBAN_REQUIRED_REVIEWER": task.required_reviewer,
        "HERMES_KANBAN_RUN_PHASE": getattr(task, "run_phase", None) or "implementation",
    }


def _validate_reassign_destination(
    conn: sqlite3.Connection, task_id: str, profile: Optional[str], *, gate_status: Optional[str] = None,
) -> bool:
    """Read-only half of a reassignment: resolve the card, then refuse a
    destination that cannot honour what the card already promises — every
    explicitly forced skill must resolve for the new assignee, and a card
    sitting in the review phase keeps the reviewer the gate saved (moving it
    would strand the gate on a profile that never agreed to it). Neither check
    writes, so a refusal changes nothing. Returns False when ``task_id`` does
    not resolve.

    ``gate_status`` overrides the status the reviewer gate is judged against.
    It exists for ``reassign_task(reclaim_first=True)``: releasing a claim is
    precisely what can turn ``running`` back into ``review``, so that caller
    passes the status the card WILL hold once the reclaim lands and gets the
    same verdict BEFORE the reclaim mutates anything instead of after.
    """
    existing = _kb.get_task(conn, task_id)
    if existing is None:
        return False
    status = existing.status if gate_status is None else gate_status
    if existing.skills and profile:
        _require_task_skills(profile, existing.skills)
    if existing.required_reviewer and status == "review" and profile != existing.required_reviewer:
        raise ValueError(
            f"cannot reassign {task_id}: it is in the review phase with required "
            f"reviewer {existing.required_reviewer!r}, which the gate preserves "
            f"across retries/resume (got {profile!r}). Nothing changed."
        )
    return True


def _post_reclaim_status(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Status the card WILL hold once ``reclaim_task`` releases its claim, or
    its current status when there is nothing to reclaim (``reclaim_task`` is a
    documented no-op then). Mirrors ``reclaim_task``'s own "nothing to
    reclaim" predicate and reuses ``_retry_status_for_run``, so the prediction
    is the same computation the reclaim itself applies. None for an unknown id.
    """
    row = conn.execute(
        "SELECT status, claim_lock FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if row is None:
        return None
    if row["status"] != "running" and row["claim_lock"] is None:
        return str(row["status"])
    return _kb._retry_status_for_run(conn, task_id)


class ReviewerGateError(ValueError):
    """``complete_task`` refused: the card carries a required reviewer and the
    caller is not an approval from the review phase.

    A ``ValueError`` so every surface (tool handler, CLI, dashboard API) treats
    it as a recoverable, user-facing refusal rather than a crash. Raised before
    the write transaction, so nothing changed.
    """

    def __init__(self, task_id: str, required_reviewer: str, *, reason: str):
        self.task_id = task_id
        self.required_reviewer = required_reviewer
        self.reason = reason
        super().__init__(
            f"cannot complete {task_id}: it has a required reviewer "
            f"{required_reviewer!r} ({reason}). Finish with request_review so "
            f"the saved reviewer is selected automatically, or an operator can "
            f"override the gate explicitly (CLI: --override-reviewer; API: "
            f"review_gate_override=true). Nothing changed."
        )


def _required_reviewer_of(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Saved review gate for ``task_id``; None when the card is ungated."""
    row = conn.execute(
        "SELECT required_reviewer FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if row is None:
        return None
    value = (row["required_reviewer"] or "").strip()
    return value or None


def _live_run_phase(
    conn: sqlite3.Connection, task_id: str, run_id: int,
) -> tuple[Optional[str], Optional[str]]:
    """``(claimed source_status, run profile)`` for a live run — the lifecycle
    record the dispatcher wrote when it claimed the card, never an env string."""
    run = _kb.get_run(conn, run_id)
    claimed_event = _kb._latest_event(conn, task_id, "claimed", run_id)
    payload = _kb._json_dict(_kb._row_get(claimed_event, "payload"))
    source_status = payload.get("source_status")
    return (
        source_status if isinstance(source_status, str) else None,
        run.profile if run is not None else None,
    )


def _gate_reviewer_phase(
    conn: sqlite3.Connection, task_id: str, *, review_gate_override: bool,
) -> bool:
    """Refuse an implementation completion on a gated card.

    Returns True when an explicit ``review_gate_override`` was consumed (the
    caller records the audit event), False otherwise. Raises
    :class:`ReviewerGateError` when the gate holds.

    The verdict comes from lifecycle/run state — which run is live, where that
    run was claimed from, and which profile owns it — so neither a spoofed
    ``expected_run_id`` nor an env/profile string can re-label a phase.
    """
    row = conn.execute(
        "SELECT status, required_reviewer, claim_lock, current_run_id "
        "FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return False
    gate = (row["required_reviewer"] or "").strip()
    if not gate:
        return False  # ungated card: behaviour unchanged
    status = row["status"]
    if status not in ("running", "ready", "blocked", "review"):
        return False  # not completable anyway; let the transition report it

    live = row["claim_lock"] is not None and row["current_run_id"] is not None
    reason = "it is not in the review phase"
    if live:
        source_status, profile = _live_run_phase(conn, task_id, int(row["current_run_id"]))
        if source_status == "review":
            if (profile or "") == gate:
                return False  # the saved reviewer's own review run
            reason = "the live run is not the saved reviewer's review run"
        # An implementation run holds the card: it may not close a gated card.
    elif status == "review":
        return False  # unclaimed review column: an explicit approval out of review

    if review_gate_override:
        return True
    raise ReviewerGateError(task_id, gate, reason=reason)


def _unreviewed_holder_refusal(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Why a reviewer-less first handoff would land on an unfit holder, else ``None``.

    With no saved, supplied, or prior reviewer the review lane is the card's
    current assignee. The gates a named reviewer gets apply to that holder:
    it must carry the review skill, and it must not be the implementer that
    did the work (the same derivation :func:`request_review` uses). Every
    failing gate is named, so the retry knows the whole fix.
    """
    row = conn.execute(
        "SELECT assignee, current_run_id FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    holder = _kb._canonical_assignee(row["assignee"]) if row and row["assignee"] else None
    if not holder:
        return None
    implementer = None
    if row["current_run_id"] is not None:
        arow = conn.execute(
            "SELECT profile FROM task_runs WHERE id = ?", (row["current_run_id"],),
        ).fetchone()
        implementer = arow["profile"] if arow else None
    problems: list[str] = []
    if implementer is not None and holder == implementer:
        problems.append("cannot review its own work")
    # Existence first: a holder that is not a profile would otherwise pass the skill
    # check through the bundled-tree fallback and land a review nobody can run.
    from hermes_cli.kanban_validation import profile_exists as _holder_exists

    if not _holder_exists(holder):
        problems.append("is not a profile")
    else:
        try:
            _require_review_phase_skills(holder)
        except ValueError:
            problems.append("lacks sdlc-review")
    if not problems:
        return None
    return (
        f"cannot request review for {task_id}: no reviewer is saved, supplied, or previously "
        f"used, and the card would stay assigned to {holder!r}, which {' and '.join(problems)}. "
        f"Retry kanban_request_review with reviewer=<profile> (see kanban_discover). "
        f"Nothing changed."
    )


from hermes_cli import kanban_db as _kb  # bottom import: cycle breaking
