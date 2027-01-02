"""The review lane's ``verdict_parked`` respawn guard.

``kanban.review_dispatch`` re-claims every unclaimed ``review`` row each tick,
so a card parked for a human gate (JD sign-off after QA PASS) was
indistinguishable from one awaiting its first review: re-claimed, re-spawned,
re-parked — forever (board card t_3ebc7a00; production t_f4800267 needed four
manual orchestrator reclaims in one day, and QA worked around the loop by
blocking the card instead of letting it rest in ``review``).

The guard parks a card whose newest review handoff is a terminal SELF-park —
the run that wrote it carries the named reviewer's own profile and was
claimed from ``review`` — until a deliberate invalidator event (re-assign to
a DIFFERENT profile, unblock, reclaim, re-promotion, re-queue,
``changes_requested``, review reopen, dependency wait) lifts it. A no-op
re-assign, an unassign or the dispatcher's ``kanban.default_assignee``
fill-in stamps an ``assigned`` event too, but is not new review work and does
not lift the park. Cross-profile handoffs stay dispatchable:
a reviewer CLEAN -> qa handoff is real review work (terminal means the QA
park, not the reviewer's CLEAN), and a ``reviewer=None`` first review keeps
the pre-existing behavior. The park's ``respawn_guarded`` event follows the
``skipped_nonspawnable`` write-once cadence (#122422): it never expires on
its own, so one row per parking episode.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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


def _set_status(conn, task_id: str, status: str) -> None:
    conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, task_id))


def _events(conn, tid: str, kind: str | None = None):
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (tid,),
    ).fetchall()
    return [
        (r["kind"], json.loads(r["payload"]) if r["payload"] else None)
        for r in rows if kind is None or r["kind"] == kind
    ]


def _seed_self_park(conn, *, assignee: str = "qa", reviewer: str = "qa") -> str:
    """Park a review card through the real transition path: review-lane
    claim, verdict comment, ``request_review``. ``reviewer != assignee``
    models a cross-profile handoff (e.g. reviewer CLEAN -> qa) instead.
    Returns the task id."""
    tid = kb.create_task(conn, title="verdict-parked", assignee=assignee)
    _set_status(conn, tid, "review")
    conn.commit()
    claimed = kb.claim_review_task(conn, tid, claimer="test-claimer")
    assert claimed is not None
    kb.add_comment(
        conn, tid, assignee,
        "QA PASS at head abc123 - terminal verdict; awaiting JD sign-off",
    )
    assert kb.request_review(
        conn, tid, summary="QA PASS; parked for JD sign-off",
        reviewer=reviewer, expected_run_id=claimed.current_run_id,
    ) is True
    conn.commit()
    return tid


# ---------------------------------------------------------------------------
# The guard decision
# ---------------------------------------------------------------------------


def test_self_park_is_guarded(kanban_home: Path) -> None:
    """The production shape: QA claimed from review, posted the verdict, and
    handed the card back to itself for JD sign-off. The dispatcher must not
    re-claim it."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        assert kbd.check_respawn_guard(conn, tid, lane="review") == "verdict_parked"


def test_cross_profile_handoff_stays_dispatchable(kanban_home: Path) -> None:
    """reviewer CLEAN -> qa: the qa handoff is real review work and must be
    dispatched exactly once (the fix plan's semantics: terminal means the QA
    park, not the reviewer's CLEAN)."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn, assignee="reviewer", reviewer="qa")
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_implementer_ready_lane_handoff_stays_dispatchable(kanban_home: Path) -> None:
    """dev claims from READY and requests review: not the review lane's own
    output — the guard must not touch the implementer's handoff."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="fresh", assignee="dev")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="story done", reviewer="reviewer",
            expected_run_id=claimed.current_run_id,
        ) is True
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_ready_lane_handoff_resolving_to_self_is_not_a_verdict_park(kanban_home: Path) -> None:
    """The t_f4800267 run-193 shape: a ready-lane handoff whose reviewer
    resolved to the actor's own profile is a provenance defect, not a terminal
    verdict — out of this guard's scope, so it stays dispatchable (the
    provenance fix is tracked separately)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="self-resolved", assignee="dev")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="story done", reviewer="dev",
            expected_run_id=claimed.current_run_id,
        ) is True
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_first_review_without_reviewer_stays_dispatchable(kanban_home: Path) -> None:
    """``reviewer=None`` (first review, no provenance): the card keeps its
    assignee and the pre-existing dispatch behavior."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no-provenance", assignee="dev")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="story done", expected_run_id=claimed.current_run_id,
        ) is True
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


@pytest.mark.parametrize("kind", [
    "changes_requested", "unblocked", "reclaimed",
    "promoted", "status", "review_reopened", "dependency_wait",
])
def test_deliberate_invalidator_lifts_the_park(kanban_home: Path, kind: str) -> None:
    """A human/board action after the park makes the verdict stale: dispatch
    resumes (the fix plan's invalidator list). ``assigned`` is covered by the
    two dedicated tests below instead: only a handoff to a DIFFERENT profile
    lifts the park, and the real ``assign_task`` path is what writes it."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        kb._append_event(conn, tid, kind, {"note": "test"})
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_noop_reassign_does_not_lift_the_park(kanban_home: Path) -> None:
    """Re-assigning the SAME profile is not new review work: ``assign_task``
    still stamps an ``assigned`` event (with ``from``), but the guard runs
    assignment candidates through ``_is_handoff_event`` and the park holds
    (upstream review item on PR #175880)."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)  # assignee defaults to "qa"
        assert kb.assign_task(conn, tid, "qa") is True
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") == "verdict_parked"


def test_reassign_to_another_profile_lifts_the_park(kanban_home: Path) -> None:
    """Moving the card to a DIFFERENT profile through the same real path IS a
    deliberate handoff: the verdict is stale and dispatch resumes."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        assert kb.assign_task(conn, tid, "dev") is True
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") is None


def test_bookkeeping_events_do_not_lift_the_park(kanban_home: Path) -> None:
    """A comment, and the guard's own (deduped) event, are not state changes —
    the park holds; the guard must not lift on its own output."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        kb.add_comment(conn, tid, "default", "noted - awaiting JD sign-off")
        kb._append_event(conn, tid, "respawn_guarded", {"reason": "verdict_parked"})
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") == "verdict_parked"


def test_re_park_after_a_deliberate_resume_is_guarded_again(kanban_home: Path) -> None:
    """Park -> deliberate reclaim -> the profile runs again and re-parks: the
    NEWEST handoff anchors the park, so the second park holds."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        kb._append_event(conn, tid, "reclaimed", {"manual": True, "retry_status": "review"})
        claimed = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="re-verified; still parked",
            reviewer="qa", expected_run_id=claimed.current_run_id,
        ) is True
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid, lane="review") == "verdict_parked"


def test_verdict_park_is_review_lane_only(kanban_home: Path) -> None:
    """The ready lane never reports ``verdict_parked`` (lane-scoped branch)."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        assert kbd.check_respawn_guard(conn, tid, lane="ready") is None


# ---------------------------------------------------------------------------
# Dispatcher integration: one tick, both acceptance-criteria directions
# ---------------------------------------------------------------------------


def test_tick_parks_the_verdict_card_and_still_spawns_fresh_review(
    kanban_home: Path, all_assignees_spawnable,
) -> None:
    """A verdict-parked card is NOT re-claimed on a dispatcher tick (no spawn,
    no new run, still ``review``), while a fresh cross-profile handoff IS
    claimed and spawned in the same tick."""
    with kbc.connect() as conn:
        parked = _seed_self_park(conn)
        fresh = kb.create_task(conn, title="fresh handoff", assignee="dev")
        claimed = kb.claim_task(conn, fresh)
        assert claimed is not None
        assert kb.request_review(
            conn, fresh, summary="story done", reviewer="reviewer",
            expected_run_id=claimed.current_run_id,
        ) is True
        conn.commit()

    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 4242

    with kbc.connect() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert (parked, "verdict_parked") in res.respawn_guarded
    assert spawns == [fresh]
    with kbc.connect() as conn:
        assert kb.get_task(conn, parked).status == "review"
        runs = conn.execute(
            "SELECT COUNT(*) AS n FROM task_runs WHERE task_id = ?", (parked,),
        ).fetchone()["n"]
        # Only the seeding run — the tick opened no new run on the parked card.
        assert runs == 1


def test_verdict_park_event_is_written_once_per_parking_episode(
    kanban_home: Path, all_assignees_spawnable,
) -> None:
    """The park never expires on its own, so its ``respawn_guarded`` event
    follows the write-once cadence (#122422): one row per episode, repeated
    only after other activity on the card — not one row per tick forever."""
    with kbc.connect() as conn:
        tid = _seed_self_park(conn)
        conn.commit()

    def fake_spawn(task, workspace, board=None):
        return 4242

    for _ in range(3):
        with kbc.connect() as conn:
            kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    with kbc.connect() as conn:
        rows = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'respawn_guarded'", (tid,),
        ).fetchall()
        assert len(rows) == 1
        # Something else happened on the card -> the guard re-announces itself.
        kb.add_comment(conn, tid, "default", "still parked")
        conn.commit()

    with kbc.connect() as conn:
        kbd.dispatch_once(conn, spawn_fn=fake_spawn)
    with kbc.connect() as conn:
        rows = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'respawn_guarded'", (tid,),
        ).fetchall()
        assert len(rows) == 2


# ---------------------------------------------------------------------------
# Review-lane re-handoff provenance (fixed; full suite in test_kanban_review_provenance.py)
# ---------------------------------------------------------------------------


def test_review_lane_rehandoff_implementer_provenance_characterization(kanban_home: Path) -> None:
    """Was a DEFECT characterization (pinned on t_3ebc7a00): a review-lane
    re-handoff used to record the ACTING run's profile as ``implementer``,
    overwriting the real implementer, so a later ``request_changes`` routed
    back to the reviewer instead of the implementer (production t_f4800267:
    run 194's CLEAN->qa handoff recorded ``implementer=reviewer``; run 196's
    changes_requested misrouted to the reviewer as run 197). The provenance
    fix (t_60e4d0af) now carries the previous handoff's implementer forward on
    a review-lane re-handoff, so the assertion is flipped to the true
    implementer. The verdict-park guard is orthogonal: it reads ``reviewer``,
    not ``implementer``. Full routing/regression suite:
    tests/hermes_cli/test_kanban_review_provenance.py."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="provenance", assignee="dev")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="story done", reviewer="reviewer",
            expected_run_id=claimed.current_run_id,
        ) is True
        # The reviewer claims from review and re-hands off (CLEAN -> qa shape).
        reviewer_run = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert reviewer_run is not None
        assert kb.request_review(
            conn, tid, summary="CLEAN", reviewer="qa",
            expected_run_id=reviewer_run.current_run_id,
        ) is True
        conn.commit()
        payload = _events(conn, tid, kind="review_requested")[-1][1]
        # Fixed: the review-lane re-handoff carries the original implementer
        # forward instead of stamping the acting reviewer.
        assert payload["implementer"] == "dev"
        assert payload["reviewer"] == "qa"
