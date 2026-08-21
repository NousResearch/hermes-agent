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

import pytest

from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd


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
