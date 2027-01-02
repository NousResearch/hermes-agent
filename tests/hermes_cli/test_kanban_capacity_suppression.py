"""Tests for capacity-hold description in the kanban dispatcher (PR #170244)."""

from __future__ import annotations

from hermes_cli import kanban_db_dispatch as kd


def test_describe_suppression_names_capacity_holds():
    res = kd.DispatchResult(
        skipped_per_profile_capped=[("t1", "bob", 2), ("t2", "bob", 2), ("t3", "amy", 1)],
        spawn_budget_held="max_spawn 1/1",
    )
    out = kd.describe_suppression([res])
    assert "profile_busy:amy=1" in out
    assert "profile_busy:bob=2" in out
    assert "max_spawn 1/1" in out
    # An empty result (and a None tick) stays silent.
    assert kd.describe_suppression([kd.DispatchResult()]) == ""
    assert kd.describe_suppression([None]) == ""


def test_tick_spawn_budget_records_capacity_holds(monkeypatch):
    monkeypatch.setattr(kd, "count_running_tasks", lambda conn: 1)
    monkeypatch.setattr(kd, "count_running_tasks_other_boards", lambda board: 1)

    res = kd.DispatchResult()
    assert kd._tick_spawn_budget(None, res, max_spawn=1, max_in_progress=None, board=None) == (False, None)
    assert res.spawn_budget_held == "max_spawn 1/1"

    res = kd.DispatchResult()
    assert kd._tick_spawn_budget(None, res, max_spawn=None, max_in_progress=2, board=None) == (False, None)
    assert res.spawn_budget_held == "max_in_progress 2/2"

    res = kd.DispatchResult()
    may_spawn, budget = kd._tick_spawn_budget(None, res, max_spawn=5, max_in_progress=5, board=None)
    assert may_spawn is True
    assert budget == 3
    assert res.spawn_budget_held is None
