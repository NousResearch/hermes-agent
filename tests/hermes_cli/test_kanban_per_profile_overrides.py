"""Tests for per-profile concurrency cap OVERRIDES in the kanban dispatcher.

``kanban.max_in_progress_per_profile_overrides`` is a dict of
``{profile_name: int}`` that overrides the uniform
``kanban.max_in_progress_per_profile`` for the listed profiles only:

- Override takes priority over the scalar cap for listed profiles.
- Unlisted profiles fall back to the scalar cap.
- When the scalar cap is unset (null), only listed profiles are capped;
  unlisted profiles run unconstrained.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd
from hermes_cli.kanban_limits.concurrency import DispatchLimits


@pytest.fixture()
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("alpha", "beta"):
        profile = home / "profiles" / name
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("{}\n", encoding="utf-8")
    with kbc.connect_closing() as conn:
        yield conn


def _seed_tasks(conn, alpha: int = 5, beta: int = 5):
    for i in range(alpha):
        kb.create_task(conn, title=f"a{i}", assignee="alpha")
    for i in range(beta):
        kb.create_task(conn, title=f"b{i}", assignee="beta")


def test_override_caps_only_listed_profile_when_scalar_unset(board):
    """Scalar cap null + override {alpha: 2}: alpha capped at 2, beta
    unconstrained (all 5 dispatch)."""
    _seed_tasks(board)
    res = kbd.dispatch_once(
        board, dry_run=True,
        max_in_progress_per_profile=None,
        max_in_progress_per_profile_overrides={"alpha": 2},
    )
    spawn_assignees = [s[1] for s in res.spawned]
    capped_assignees = [c[1] for c in res.skipped_per_profile_capped]
    assert spawn_assignees.count("alpha") == 2
    assert spawn_assignees.count("beta") == 5
    assert capped_assignees.count("alpha") == 3
    assert "beta" not in capped_assignees


def test_override_takes_priority_over_scalar_cap(board):
    """Scalar cap=4 but override {alpha: 1}: alpha gets 1 (override wins),
    beta falls back to the scalar cap of 4."""
    _seed_tasks(board)
    res = kbd.dispatch_once(
        board, dry_run=True,
        max_in_progress_per_profile=4,
        max_in_progress_per_profile_overrides={"alpha": 1},
    )
    spawn_assignees = [s[1] for s in res.spawned]
    capped_assignees = [c[1] for c in res.skipped_per_profile_capped]
    assert spawn_assignees.count("alpha") == 1
    assert spawn_assignees.count("beta") == 4
    assert capped_assignees.count("alpha") == 4
    assert capped_assignees.count("beta") == 1


def test_invalid_override_entries_are_ignored(board):
    """Non-numeric / <1 override values are ignored; the valid entry still
    applies. Overrides dict entirely invalid == no overrides."""
    _seed_tasks(board, alpha=3, beta=3)
    res = kbd.dispatch_once(
        board, dry_run=True,
        max_in_progress_per_profile_overrides={
            "alpha": 2,
            "beta": "not-a-number",
            "gamma": 0,
        },
    )
    spawn_assignees = [s[1] for s in res.spawned]
    assert spawn_assignees.count("alpha") == 2
    # beta's invalid override is ignored -> unconstrained
    assert spawn_assignees.count("beta") == 3


def test_override_counts_pre_existing_running(board):
    """A task already in 'running' status counts toward the override cap."""
    running_alpha = kb.create_task(board, title="running alpha", assignee="alpha")
    assert kb.claim_task(board, running_alpha) is not None
    for i in range(3):
        kb.create_task(board, title=f"a{i}", assignee="alpha")
    res = kbd.dispatch_once(
        board, dry_run=True,
        max_in_progress_per_profile_overrides={"alpha": 1},
    )
    assert not [s for s in res.spawned if s[1] == "alpha"]
    assert len(res.skipped_per_profile_capped) == 3


@pytest.mark.parametrize("dry_run", [True, False])
def test_override_can_raise_the_fallback_but_not_the_host_limit(board, dry_run):
    _seed_tasks(board, alpha=4, beta=0)
    res = kbd.dispatch_once(
        board, spawn_fn=lambda *a, **kw: None, dry_run=dry_run, max_in_progress=2,
        max_in_progress_per_profile=1, max_in_progress_per_profile_overrides={"Alpha": 3},
    )
    assert len(res.spawned) == 2
    assert kbd.count_running_tasks(board) == (0 if dry_run else 2)


def test_capped_review_leaves_room_for_ready_and_retries_after_completion(board):
    busy = kb.create_task(board, title="busy", assignee="alpha")
    first = kb.claim_task(board, busy)
    review = kb.create_task(board, title="review", assignee="alpha")
    with kb.write_txn(board):
        board.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (review,))
    other = kb.create_task(board, title="ready", assignee="beta")

    def tick():
        return kbd.dispatch_once(
            board, spawn_fn=lambda *a, **kw: None, max_in_progress=2,
            max_in_progress_per_profile_overrides={"alpha": 1},
        )

    assert [row[0] for row in tick().spawned] == [other]
    assert kb.get_task(board, review).status == "review"
    assert kb.complete_task(board, busy, summary="finished", expected_run_id=first.current_run_id)
    assert [row[0] for row in tick().spawned] == [review]


@pytest.mark.parametrize("lane", ["ready", "review"])
@pytest.mark.parametrize("limit, manual_profile", [
    ({"max_in_progress_per_profile_overrides": {"alpha": 1}}, "alpha"),
    ({"max_in_progress_per_profile": 1}, "alpha"),
    ({"max_in_progress": 1}, "beta"),
    ({"max_spawn": 1}, "beta"),
])
def test_manual_claim_between_count_and_dispatch_defers_card(
    board, monkeypatch, lane, limit, manual_profile,
):
    task_id = kb.create_task(board, title="automatic", assignee="alpha", priority=3)
    if lane == "review":
        with kb.write_txn(board):
            board.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (task_id,))
    manual = None
    claim_name = "claim_review_task" if lane == "review" else "claim_task"
    claim = getattr(kb, claim_name)
    manual_claim = kb.claim_task

    def take_slot_then_claim(conn, candidate, **kwargs):
        nonlocal manual
        with kbc.connect_closing() as other:
            manual = kb.create_task(other, title="manual", assignee=manual_profile)
            assert manual_claim(other, manual)
        return claim(conn, candidate, **kwargs)

    def tick():
        return kbd.dispatch_once(board, spawn_fn=lambda *a, **kw: None, **limit)

    with monkeypatch.context() as m:
        m.setattr(kb, claim_name, take_slot_then_claim)
        assert not tick().spawned
    waiting = kb.get_task(board, task_id)
    assert (waiting.status, waiting.claim_lock, waiting.current_run_id) == (lane, None, None)
    assert not kb.list_runs(board, task_id)
    assert not any(e.kind == "claimed" for e in kb.list_events(board, task_id))
    assert manual is not None
    assert kb.complete_task(board, manual, summary="done", expected_run_id=kb.get_task(board, manual).current_run_id)
    assert [row[0] for row in tick().spawned] == [task_id]


def test_two_dispatch_claims_for_different_cards_share_the_last_slot(board):
    ids = [kb.create_task(board, title=str(i), assignee="alpha") for i in range(2)]
    limits = DispatchLimits(board_limit=None, fallback=None, overrides={"alpha": 1})
    barrier = Barrier(2)

    def claim(task_id):
        with kbc.connect_closing() as conn:
            barrier.wait(timeout=10)
            return kb.claim_task(conn, task_id, expect_assignee="alpha", limits=limits) is not None

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(claim, ids)) == 1
    assert sorted(kb.get_task(board, tid).status for tid in ids) == ["ready", "running"]
