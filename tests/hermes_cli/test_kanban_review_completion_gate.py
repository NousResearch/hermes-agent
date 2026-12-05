"""Review-completion gate: a worker-owned completion of a run claimed from
``review`` must carry the reviewer verdict ``review_outcome: "approved"``.

Regression for #145063-family bypasses where dispatcher-spawned worker runs
claimed from a review-status source closed review cards with junk results. The
manual (no-claim, no worker stamp) approval path and non-review completions
stay exempt."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _claimed_review(conn, title="review card"):
    """A task currently held by a reviewer run (claimed from ``review``)."""
    task_id = kb.create_task(conn, title=title, assignee="builder")
    impl = kb.claim_task(conn, task_id, claimer="builder:1")
    assert impl is not None
    assert kb.request_review(
        conn,
        task_id,
        summary="ready",
        reviewer="reviewer",
        expected_run_id=impl.current_run_id,
    )
    review = kb.claim_review_task(conn, task_id, claimer="reviewer:1")
    assert review is not None
    return task_id, review


def test_worker_completion_of_review_claimed_run_without_verdict_refused(conn):
    task_id, review = _claimed_review(conn)
    with pytest.raises(kb.CompletionBlockedReviewVerdictError):
        kb.complete_task(
            conn,
            task_id,
            result="notes",
            expected_run_id=review.current_run_id,
        )
    # Auditable event exists; the task is NOT closed.
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assert row["status"] == "running"
    kinds = [
        r["kind"]
        for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (task_id,)
        ).fetchall()
    ]
    assert "completion_blocked_review_verdict" in kinds
    assert "completed" not in kinds


def test_worker_completion_with_verdict_succeeds(conn):
    task_id, review = _claimed_review(conn)
    assert kb.complete_task(
        conn,
        task_id,
        summary="LGTM",
        metadata={"review_outcome": "approved", "reviewer_checks": ["smoke"]},
        expected_run_id=review.current_run_id,
    ) is True
    assert kb.get_task(conn, task_id).status == "done"


def test_manual_approval_of_review_card_still_works(conn):
    # No claimed reviewer event, no expected_run_id, no worker_session_id: the
    # human-approval path stays exempt.
    task_id = kb.create_task(conn, title="manual", assignee="builder")
    impl = kb.claim_task(conn, task_id, claimer="builder:1")
    assert impl is not None
    assert kb.request_review(
        conn, task_id, summary="ready", expected_run_id=impl.current_run_id
    )
    assert kb.get_task(conn, task_id).status == "review"
    assert kb.complete_task(conn, task_id, summary="approved") is True
    assert kb.get_task(conn, task_id).status == "done"


def test_non_review_worker_completion_still_succeeds(conn):
    # Claimed from ``ready`` (no review source_status), worker-owned: unaffected.
    task_id = kb.create_task(conn, title="plain", assignee="builder")
    run = kb.claim_task(conn, task_id, claimer="builder:1")
    assert run is not None
    assert kb.complete_task(
        conn, task_id, result="shipped", expected_run_id=run.current_run_id
    ) is True
    assert kb.get_task(conn, task_id).status == "done"


def test_worker_session_id_stamp_alone_triggers_gate(conn):
    # Even without expected_run_id, a server-stamped worker_session_id marks
    # the completion worker-owned; a review-claimed run still needs the verdict.
    task_id, review = _claimed_review(conn)
    with pytest.raises(kb.CompletionBlockedReviewVerdictError):
        kb.complete_task(
            conn,
            task_id,
            result="junk",
            metadata={"worker_session_id": "sess_abc"},
        )
    assert kb.get_task(conn, task_id).status == "running"


def test_force_overrides_review_verdict_gate(conn):
    task_id, review = _claimed_review(conn)
    assert kb.complete_task(
        conn, task_id, result="operator override", force=True,
        expected_run_id=review.current_run_id,
    ) is True
    assert kb.get_task(conn, task_id).status == "done"