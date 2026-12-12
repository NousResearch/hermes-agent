"""Decider-seat hand-off for kanban completions (card t_3c111494).

Moved verbatim out of ``kanban_db/__init__.py`` per the health ratchet's
FILE_LINES remedy (that module is over its line cap and may only shrink;
moved code keeps its caps). ``hermes_cli.kanban_db`` re-exports
``DeployerSeatVerdictError`` and ``try_decider_handoff``. The package
internals these functions lean on are imported lazily inside each body:
this module is loaded by the package ``__init__``, so a module-level
import back into the package would deadlock the cycle.
"""

from __future__ import annotations

import sqlite3
from typing import Optional

from hermes_cli.kanban_db.microhelpers import _json_dict, _row_get


class DeployerSeatVerdictError(ValueError):
    """``complete_task`` refused at the decider seat: the board's live
    ``kanban.reviewer_roles`` table makes the decider's complete a *hand-off*
    to the deployer seat, and a hand-off needs a verdict the deployer can act
    on. Either the summary's first line was not ``[<profile>] VERDICT: go``
    (the same contract ``deploy_gate`` reads from board comments), or the
    verdict was ``no-go`` — which must travel back to the author via
    :func:`request_changes`, never to a deployer.

    Nothing was mutated except an audit event; the reviewer corrects the
    summary and calls ``kanban_complete`` again (go) or
    ``kanban_request_changes`` (no-go). ``ValueError`` so tool handlers treat
    it as recoverable.
    """

    def __init__(self, task_id: str, deployer: str, reason: str):
        self.task_id = task_id
        self.deployer = deployer
        super().__init__(f"{task_id}: decider-seat completion refused — {reason}")


def _deployer_seat_plan(
    conn: sqlite3.Connection, task_id: str, expected_run_id: Optional[int],
    *, force: bool, summary: Optional[str],
) -> Optional[dict]:
    """Is this completing run the decider seat's review run? ``None`` if not.

    A plan (seat profiles, run id, parsed verdict) exists only when ALL hold:
    the live ``kanban.reviewer_roles`` table names distinct ``decider`` and
    ``deployer`` profiles; the card is ``running`` under exactly this run; the
    run was a review-lane run (its ``claimed`` event carries
    ``source_status == "review"`` — the same evidence :func:`request_changes`
    demands); and the run's profile is the decider. ``force=True`` is the
    operator override and keeps the plain terminal close: the seat routes
    agents, never a human's explicit override. The verdict is parsed from the
    summary's FIRST line only, per the contract line rule in
    :mod:`hermes_cli.pr_pipeline` — prose mentioning a verdict never plans a
    hand-off.
    """
    from hermes_cli.kanban_db import _latest_event
    if expected_run_id is None or force:
        return None
    from hermes_cli import reviewer_roles

    decider, deployer = reviewer_roles.seat_profiles()
    if not decider:
        return None
    row = conn.execute(
        "SELECT status, assignee, current_run_id FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if row is None or row["status"] != "running" or row["current_run_id"] != int(expected_run_id):
        return None
    run = conn.execute(
        "SELECT profile FROM task_runs WHERE id = ?", (int(expected_run_id),),
    ).fetchone()
    reviewer = str((run["profile"] if run else None) or row["assignee"] or "").strip()
    if reviewer.lower() != decider.lower():
        return None
    claimed = _latest_event(conn, task_id, "claimed", int(expected_run_id))
    if not claimed or _json_dict(_row_get(claimed, "payload")).get("source_status") != "review":
        return None  # a ready-lane run of the same profile is not a review
    from hermes_cli.pr_pipeline import _GO_WORDS, verdict_from_first_line

    raw = verdict_from_first_line(summary, decider)
    return {
        "decider": decider,
        "deployer": deployer,
        "run_id": int(expected_run_id),
        # deploy_gate's own vocabulary: approve and go both mean hand-off.
        "verdict": "go" if raw in _GO_WORDS else raw,
    }


def _refuse_decider_completion(conn: sqlite3.Connection, task_id: str, seat: dict) -> None:
    """Audit and raise; runs before the hand-off txn, so nothing else touched
    the card. The reviewer fixes the summary (go) or switches to
    ``request_changes`` (no-go) — both retries stay inside its own live run."""
    from hermes_cli.kanban_db import _append_event, _first_line, write_txn
    if seat["verdict"] == "no-go":
        reason = (
            "the verdict is no-go. A no-go travels back to the author via "
            f"kanban_request_changes (cite the findings verbatim) — never to "
            f"{seat['deployer']}, and never as a completion."
        )
    else:
        reason = (
            f"the summary's first line was not `[{seat['decider']}] VERDICT: go`. "
            "This board runs the ship chain: complete the review with that exact "
            "contract line first (bracket tag = your profile), followed by the "
            "review evidence; deploy_gate reads that record off the board. "
            "No-go instead? kanban_request_changes. See docs/ops/deploy-runbook.md."
        )
    with write_txn(conn):
        _append_event(conn, task_id, "deployer_handoff_refused", {
            "reviewer": seat["decider"], "deployer": seat["deployer"],
            "verdict": seat["verdict"], "reason": _first_line(reason, 500),
        }, run_id=seat["run_id"])
    raise DeployerSeatVerdictError(task_id, seat["deployer"], reason)


def _apply_deployer_handoff(
    conn: sqlite3.Connection, task_id: str, seat: dict, *,
    result: Optional[str], summary: Optional[str], metadata: Optional[dict],
) -> bool:
    """Record the verdict comment, close the decider's run, reassign the card
    to the deployer seat (``ready``: the dispatcher spawns the deployer worker).

    Returns ``True`` when the hand-off landed — the card is deliberately NOT
    done — and ``False`` when the card moved under the CAS (same stale-run
    report as a completion miss). ``consecutive_failures`` is PRESERVED, per
    the :func:`request_changes` precedent: a review transition is not evidence
    the implementer-side pathology cleared; only ``complete_task`` resets it.
    """
    from hermes_cli.kanban_db import (
        _append_event, _end_run, _first_line, _parents_satisfied, add_comment, write_txn,
    )
    from hermes_cli.kanban_pr_acceptance import _PR

    text = ((summary if summary is not None else result) or "").strip()
    handoff: dict = {"reviewer": seat["decider"], "deployer": seat["deployer"], "verdict": "go"}
    # A PR named in the handoff is the payload the deployer seat acts on; the
    # pr-merged gate itself trusts metadata.published_pr, never this prose.
    pr_match = _PR.search(text)
    if pr_match:
        handoff["pr_url"] = pr_match.group(0)
    handoff_meta = dict(metadata) if isinstance(metadata, dict) else {}
    handoff_meta["deployer_handoff"] = handoff
    with write_txn(conn):
        # Same reopen race the terminal completion re-checks inside its txn.
        if not _parents_satisfied(conn, task_id):
            return False
        cur = conn.execute(
            "UPDATE tasks SET status = 'ready', assignee = ?, claim_lock = NULL, "
            "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
            "block_kind = NULL, block_recurrences = 0 "
            "WHERE id = ? AND status = 'running' AND current_run_id = ?",
            (seat["deployer"], task_id, int(seat["run_id"])),
        )
        if cur.rowcount != 1:
            return False
        # Author = the decider profile verbatim: deploy_gate's
        # verdict_from_comments requires comment.author == the reviewer
        # profile exactly, and tag == profile case-insensitively.
        add_comment(conn, task_id, seat["decider"], text)
        run_id = _end_run(
            conn, task_id, outcome="completed", status="ready",
            summary=text or None, metadata=handoff_meta,
        )
        _append_event(
            conn, task_id, "deployer_handoff",
            {**handoff, "summary": _first_line(text, 400)}, run_id=run_id,
        )
    return True


def try_decider_handoff(
    conn: sqlite3.Connection, task_id: str, expected_run_id: Optional[int], *,
    force: bool, summary: Optional[str], result: Optional[str], metadata: Optional[dict],
) -> Optional[bool]:
    """``complete_task``'s decider-seat hook. Returns the completion's return
    value when this run is the decider's review run (hand-off landed or
    refusal raised); ``None`` when the legacy terminal path applies."""
    seat = _deployer_seat_plan(conn, task_id, expected_run_id, force=force, summary=summary)
    if seat is None:
        return None
    if seat["verdict"] != "go":
        _refuse_decider_completion(conn, task_id, seat)
    return _apply_deployer_handoff(
        conn, task_id, seat, result=result, summary=summary, metadata=metadata,
    )


# house: t_9dbdf1af — the ship chain's other dispatcher-authored bookkeeping:
# when a held card's PR turns CI-green, the pr_hold auto-route synthesizes the
# review hand-off the implementer never requested. The run booked for that
# transition must not wear a profile that never executed — runs 2709/2755
# landed under the deployer seat's name with started_at == ended_at, so every
# later reader (reviewer, next ops run) had to decode the 0-second signature
# to avoid treating it as an attempted merge. The route books dispatcher-origin
# with an explicit synthetic flag instead. The review_requested EVENT keeps the
# inferred implementer: that field is routing provenance for request_changes,
# not an execution record. Lives in the ship-chain module beside the seat
# hand-off for the same reason: both are dispatcher-visible ship-chain state.
DISPATCHER_ORIGIN_PROFILE = "dispatcher"  # precedent: dispatcher-signed comments


def synthetic_route_run_fields(
    dispatcher_origin: Optional[str], metadata: Optional[dict], implementer: Optional[str],
    *, expected_run_id: Optional[int] = None, force: bool = False,
) -> tuple[Optional[str], Optional[dict]]:
    """Resolve ``(run_profile, run_metadata)`` for a ``review_requested`` run
    write. ``dispatcher_origin=None`` — every worker-driven transition —
    returns the caller's values untouched. A named origin is the dispatcher's
    own act: no profile executed, so the run books under
    :data:`DISPATCHER_ORIGIN_PROFILE` with ``synthetic``/``origin`` metadata,
    and run-ownership arguments are refused (fail fast at the API seam)."""
    if not dispatcher_origin:
        return implementer, metadata
    if expected_run_id is not None or force:
        raise ValueError(
            "dispatcher_origin marks a dispatcher-synthesized route; "
            "it takes no expected_run_id/force"
        )
    return DISPATCHER_ORIGIN_PROFILE, {**(metadata or {}), "synthetic": True, "origin": dispatcher_origin}


def _prior_reviewer(conn: sqlite3.Connection, task_id: str):
    """Reviewer recorded by the latest ``changes_requested`` run's event.
    ``None`` = first review (no such run); ``False`` = a run exists but its
    provenance is missing/malformed. Ship-chain hand-off provenance, moved out
    of the over-cap facade per its own FILE_LINES remedy; the package accessor
    is bound lazily inside the body like every other package internal here."""
    from hermes_cli import kanban_db as _kb

    changes_run = conn.execute(
        "SELECT id FROM task_runs "
        "WHERE task_id = ? AND outcome = 'changes_requested' "
        "ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    if changes_run is None:
        return None
    changes_event = _kb._latest_event(conn, task_id, "changes_requested", changes_run["id"])
    reviewer = _json_dict(_row_get(changes_event, "payload")).get("reviewer")
    return reviewer if isinstance(reviewer, str) and reviewer.strip() else False
