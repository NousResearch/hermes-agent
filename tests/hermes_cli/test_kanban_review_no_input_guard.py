"""Review-lane no-input reclaim guard.

A review-lane run that already ended (review handback, manual reclaim, crash,
timeout) must not be re-dispatched on a bare dispatcher tick: with no fresh
board input the reviewer sees the identical card again — in one production
incident (2026-11-15) a review card was reclaimed twice in a row, and the
reviewer runs in between wrote hundreds of zero-increment comments. Re-spawn
now requires fresh input (a new comment, unblock, reassign, changes-request,
reopen) after the run ended; implementation-run review handoffs still
dispatch normally.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import time

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _end_run_as(conn, tid: str, run_id: int, outcome: str, ended_at: int) -> None:
    """Close ``run_id`` the way a reclaim would: outcome + ended_at, claim released,
    card parked back in ``review`` (a reclaim never demotes the lane)."""
    conn.execute(
        "UPDATE task_runs SET outcome = ?, status = ?, ended_at = ? WHERE id = ? AND task_id = ?",
        (outcome, outcome, ended_at, run_id, tid),
    )
    conn.execute(
        "UPDATE tasks SET status = 'review', claim_lock = NULL, claim_expires = NULL, "
        "worker_pid = NULL, current_run_id = NULL WHERE id = ?",
        (tid,),
    )
    kb._append_event(conn, tid, "reclaimed", {"reason": "manual_reclaim"}, run_id=run_id)
    conn.commit()


def _review_run(conn, tid: str, *, ended_at: int | None = None, outcome: str = "reclaimed") -> None:
    """One ended review-lane run (claimed with source_status=review).

    Lifecycle mirrors the incident: implementer hands the card to review
    (ready-lane run ends review_requested), the review lane claims it, the run
    then dies (reclaim / handback). ``ended_at`` defaults to now, captured
    AFTER the upstream transitions so run ordering stays monotonic."""
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    assert kb.request_review(
        conn, tid, summary="impl done",
        expected_run_id=kb.get_task(conn, tid).current_run_id,
    )
    claimed = kb.claim_review_task(conn, tid)
    assert claimed is not None
    run_id = kb.get_task(conn, tid).current_run_id
    assert run_id is not None
    event = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'claimed' AND run_id = ?",
        (tid, run_id),
    ).fetchone()
    import json

    assert json.loads(event["payload"]).get("source_status") == "review"
    if ended_at is None:
        ended_at = int(time.time())
    _end_run_as(conn, tid, run_id, outcome, ended_at)


def test_review_lane_reclaim_without_input_is_guarded(kanban_home: Path) -> None:
    import time

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="review handback loop", assignee="reviewer")
        _review_run(conn, tid)
        assert kb.get_task(conn, tid).status == "review"
        assert (
            kbd.check_respawn_guard(conn, tid, lane="review") == "review_awaiting_input"
        )


def test_review_lane_handback_without_input_is_guarded(kanban_home: Path) -> None:
    import time

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="reviewer re-requests review", assignee="reviewer")
        _review_run(conn, tid, outcome="review_requested")
        assert kbd.check_respawn_guard(conn, tid, lane="review") == "review_awaiting_input"


def test_new_comment_lifts_review_no_input_guard(kanban_home: Path) -> None:
    import time

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="human replied", assignee="reviewer")
        _review_run(conn, tid, ended_at=int(time.time()) - 5)
        kb.add_comment(conn, tid, author="jacky", body="Decision: go with option A")
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_unblock_lifts_review_no_input_guard(kanban_home: Path) -> None:
    import time

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="reopened", assignee="reviewer")
        _review_run(conn, tid, ended_at=int(time.time()) - 5)
        kb._append_event(conn, tid, "unblocked", {"source": "test"})
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_mechanical_events_do_not_lift_review_no_input_guard(kanban_home: Path) -> None:
    import time

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="guarded tick writes no input", assignee="reviewer")
        _review_run(conn, tid)
        # A guarded tick appends exactly this mechanical event; it must not
        # become the "fresh input" that lets the next tick spawn (no flip-flop).
        kb._append_event(conn, tid, "respawn_guarded", {"reason": "review_awaiting_input"})
        conn.commit()
        assert (
            kbd.check_respawn_guard(conn, tid, lane="review") == "review_awaiting_input"
        )


def test_implementation_review_handoff_still_dispatches(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The normal reviewer dispatch is untouched: an IMPLEMENTER run (ready-lane
    claim, claimed event without source_status) ending in review_requested is
    the canonical reviewer dispatch input, not a reclaim loop."""
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="impl done", assignee="reviewer")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="done",
            expected_run_id=kb.get_task(conn, tid).current_run_id,
        )
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None
        res = kbd.dispatch_once(conn, dry_run=True)
        assert tid in [s[0] for s in res.spawned]


def test_guarded_review_row_is_not_spawned_and_records_reason(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="loop card", assignee="reviewer")
        _review_run(conn, tid)
        res = kbd.dispatch_once(conn, dry_run=True)
        assert tid not in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded).get(tid) == "review_awaiting_input"
