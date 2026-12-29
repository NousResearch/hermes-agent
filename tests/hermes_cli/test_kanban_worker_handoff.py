"""Tests for ``reassign_from_worker`` — the worker-initiated own-card handoff.

The reviewer CLEAN -> qa transition WORKFLOW.md S2 mandates had no supported
path: the CLI reassign is write-fenced for delegated-child contexts and the
kanban agent toolset had no reassign tool, so review-complete cards stalled
until a router hand-executed the move (t_890641c7, t_75d19a75, t_6da04c05).

``reassign_from_worker`` is the kernel mutator behind the ``kanban_reassign``
worker tool: own live card only (run-ownership CAS), lane restored from the
run's ``claimed`` event (``review`` for a review-lane run, else ``ready``),
claim cleared, run ended ``outcome='reassigned'``, standard ``assigned`` event
appended, failure streak reset with the assignee (assign_task semantics). It
never touches block recurrence accounting — a handoff is not a block.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _row(conn, tid):
    return conn.execute(
        "SELECT status, assignee, claim_lock, claim_expires, consecutive_failures, "
        "block_kind, block_recurrences FROM tasks WHERE id = ?", (tid,),
    ).fetchone()


def _claimed(conn, tid, *, lane="ready", claimer="worker"):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (lane, tid))
    if lane == "review":
        assert kb.claim_review_task(conn, tid, claimer=claimer) is not None
    else:
        assert kb.claim_task(conn, tid, claimer=claimer) is not None
    return kb._current_run_id(conn, tid)


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_review_lane_handoff_restores_lane_and_clears_claim(kanban_home: Path) -> None:
    """The mandated handoff: a reviewer run on a review-lane card hands the card
    to ``qa``; the card lands back in ``review`` for the new assignee (the
    dispatcher claims review rows for their assignee — no router relay)."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="review me", assignee="reviewer")
        run_id = _claimed(conn, tid, lane="review", claimer="reviewer")
        ok, fail = kb.reassign_from_worker(
            conn, tid, "qa", expected_run_id=run_id, reason="CLEAN, round 1")
        assert ok, fail
        row = _row(conn, tid)
        assert (row["status"], row["assignee"]) == ("review", "qa")
        assert (row["claim_lock"], row["claim_expires"]) == (None, None)
        run = conn.execute(
            "SELECT outcome, ended_at, profile FROM task_runs WHERE id = ?", (run_id,),
        ).fetchone()
        assert run["outcome"] == "reassigned" and run["ended_at"] is not None
        assert run["profile"] == "reviewer"
        assigned = [e for e in kb.list_events(conn, tid) if e.kind == "assigned"][-1].payload
        assert (assigned["assignee"], assigned["from"], assigned["reason"]) == (
            "qa", "reviewer", "CLEAN, round 1")
        # Block accounting untouched — a handoff is not a block.
        assert (row["block_kind"], row["block_recurrences"]) == (None, 0)


def test_ready_lane_handoff_lands_ready(kanban_home: Path) -> None:
    """A ready-lane run hands off to ``ready`` — the lane is restored from the
    run's claimed event, never hardcoded."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="impl", assignee="worker")
        run_id = _claimed(conn, tid, lane="ready", claimer="worker")
        ok, fail = kb.reassign_from_worker(conn, tid, "reviewer", expected_run_id=run_id)
        assert ok, fail
        row = _row(conn, tid)
        assert (row["status"], row["assignee"]) == ("ready", "reviewer")


def test_handoff_is_dispatcher_routable_without_router(
    kanban_home: Path, all_assignees_spawnable,
) -> None:
    """End-to-end proof of the acceptance criterion: after the handoff a single
    ``dispatch_once`` tick spawns the NEXT assignee on the review-lane card —
    no router relay required."""
    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 4242

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="review me", assignee="reviewer")
        run_id = _claimed(conn, tid, lane="review", claimer="reviewer")
        ok, fail = kb.reassign_from_worker(conn, tid, "qa", expected_run_id=run_id, reason="CLEAN")
        assert ok, fail
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
        assert tid in [row[0] for row in res.spawned]
        row = _row(conn, tid)
        assert (row["status"], row["assignee"]) == ("running", "qa")


def test_handoff_resets_failure_streak_with_assignee(kanban_home: Path) -> None:
    """assign_task semantics: the new assignee starts with a fresh failure
    budget — the prior lane's streak must not trip the dispatcher's limit."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="flaky history", assignee="worker")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET consecutive_failures = 2, last_failure_error = 'boom' WHERE id = ?",
                (tid,),
            )
        run_id = _claimed(conn, tid)
        ok, fail = kb.reassign_from_worker(conn, tid, "qa", expected_run_id=run_id)
        assert ok, fail
        row = _row(conn, tid)
        assert (row["consecutive_failures"], row["assignee"]) == (0, "qa")


# ---------------------------------------------------------------------------
# Ownership fences
# ---------------------------------------------------------------------------


def test_handoff_rejects_stale_run_id(kanban_home: Path) -> None:
    """A worker whose run moved on cannot hand off (CAS on current_run_id)."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="live", assignee="worker")
        run_id = _claimed(conn, tid)
        ok, fail = kb.reassign_from_worker(conn, tid, "qa", expected_run_id=run_id + 999)
        assert ok is False and "stale worker" in (fail or "")
        assert _row(conn, tid)["assignee"] == "worker"


def test_handoff_requires_running_status(kanban_home: Path) -> None:
    """Unclaimed / parked cards are not worker-handoff-able (that is the
    orchestrator's ``assign_task`` surface)."""
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="parked", assignee="worker")
        ok, fail = kb.reassign_from_worker(conn, tid, "qa", expected_run_id=None)
        assert ok is False and "live claim" in (fail or "")


def test_handoff_rejects_same_assignee(kanban_home: Path) -> None:
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="self", assignee="worker")
        run_id = _claimed(conn, tid)
        ok, fail = kb.reassign_from_worker(conn, tid, "worker", expected_run_id=run_id)
        assert ok is False and "already assigned" in (fail or "")


def test_handoff_rejects_missing_profile(kanban_home: Path) -> None:
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="no profile", assignee="worker")
        run_id = _claimed(conn, tid)
        assert kb.reassign_from_worker(conn, tid, None, expected_run_id=run_id) == (
            False, "profile is required")
        assert kb.reassign_from_worker(conn, tid, "  ", expected_run_id=run_id) == (
            False, "profile is required")