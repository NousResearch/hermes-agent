"""What the dispatcher calls a stuck queue, and the counts that prove it.

``ready queue non-empty, 0 workers spawned`` used to arrive with exactly one
guess — "check profile health (venv, PATH, credentials)" — which is right for a
broken venv and wrong for a full host: a fleet at its caps is indistinguishable
from a broken one in the log, so the warning sent operators hunting credentials
when nothing was broken. Each class now names its own cause plus the running
counts behind it: per board, and the host total/cap when the host cap is what
bound.

Claim recovery is deliberately untouched here: the below-capacity case still
spawns, which is the same budget code path the reclaim phase feeds.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def _claim_running(board: str, titles, assignee: str = "alice") -> list[str]:
    """Cards in ``running`` on ``board`` — i.e. workers already holding slots."""
    ids: list[str] = []
    with kbc.connect(board=board) as conn:
        for title in titles:
            tid = kb.create_task(conn, title=title, assignee=assignee)
            assert kb.claim_task(conn, tid) is not None
            ids.append(tid)
    return ids


# ---------------------------------------------------------------------------
# Host occupancy saturation: running == kanban.max_in_progress
# ---------------------------------------------------------------------------


def test_host_slots_full_is_occupancy_with_host_and_per_board_counts(
    kanban_home, all_assignees_spawnable,
):
    """The busy-fleet shape: nothing is broken, every slot is just taken."""
    kb.create_board("second")
    _claim_running("default", ("own-1",))
    _claim_running("second", ("far-1", "far-2", "far-3"))

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=4,
            board="default",
        )

    assert not spawns and not res.spawned
    hold = res.capacity_hold
    assert (hold.scope, hold.running, hold.cap) == ("host", 4, 4)
    assert (hold.board_running, hold.other_running) == (1, 3)

    kind, cause, advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_HOST_SATURATED
    # Host-wide capacity, from the log line alone.
    assert "running=4/4" in cause and "kanban.max_in_progress" in cause
    assert "3 on other boards" in cause
    # ...and the per-board split that says which board is hungry.
    assert "default=1" in cause
    # The whole point: saturation must not send the responder to profile health.
    assert "Check profile health" not in advice


def test_this_board_holding_every_slot_reports_its_own_running_count(
    kanban_home, all_assignees_spawnable,
):
    """The relevant per-board count is the busy board's, not a zero."""
    _claim_running("default", ("run-1", "run-2", "run-3", "run-4"))

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="bob")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=4,
            board="default",
        )

    assert not spawns and not res.spawned
    assert res.capacity_hold.board_running == 4 and res.capacity_hold.other_running == 0

    kind, cause, _advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_HOST_SATURATED
    assert "running=4/4" in cause and "default=4" in cause


def test_per_board_counts_come_from_every_board_that_ticked(
    kanban_home, all_assignees_spawnable,
):
    """Two boards, one shared budget: the split must show both holders."""
    kb.create_board("second")
    _claim_running("default", ("own-1", "own-2", "own-3"))
    _claim_running("second", ("far-1",))

    results = []
    for slug in ("default", "second"):
        with kbc.connect(board=slug) as conn:
            kb.create_task(conn, title="wants-to-run", assignee="alice")
            results.append((slug, kbd.dispatch_once(
                conn, spawn_fn=_fake_spawn_factory([]), max_in_progress=4, board=slug,
            )))

    assert all(not res.spawned for _slug, res in results)
    kind, cause, _advice = kbd.describe_stall(results)
    assert kind == kbd.STALL_HOST_SATURATED
    assert "running=4/4" in cause
    assert "default=3" in cause and "second=1" in cause


def test_below_capacity_is_never_reported_as_saturated(
    kanban_home, all_assignees_spawnable,
):
    """A headroom tick spawns and records no hold — no saturation claim."""
    kb.create_board("second")
    _claim_running("second", ("far-1", "far-2", "far-3"))

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=5,
            board="default",
        )

    assert len(spawns) == 1 and len(res.spawned) == 1
    assert res.capacity_hold is None
    kind, cause, _advice = kbd.describe_stall([("default", res)])
    assert kind != kbd.STALL_HOST_SATURATED
    assert "host slots full" not in cause


# ---------------------------------------------------------------------------
# Board / profile occupancy saturation, and a deliberate pause
# ---------------------------------------------------------------------------


def test_board_cap_full_names_its_own_cap_not_the_host(
    kanban_home, all_assignees_spawnable,
):
    _claim_running("default", ("run-1", "run-2"))

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="bob")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_spawn=2,
        )

    assert not spawns and not res.spawned
    assert (res.capacity_hold.scope, res.capacity_hold.running,
            res.capacity_hold.cap) == ("board", 2, 2)

    kind, cause, advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_BOARD_SATURATED
    assert "running=2/2" in cause and "kanban.max_spawn" in cause
    assert "default=2" in cause
    assert "Check profile health" not in advice


def test_a_paused_board_is_not_called_saturated(kanban_home, all_assignees_spawnable):
    """``max_spawn: 0`` with nothing running is a pause, not full slots."""
    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_spawn=0,
        )

    assert not spawns and not res.spawned
    assert res.capacity_hold is not None and res.capacity_hold.cap == 0

    kind, cause, _advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_SPAWNING_PAUSED
    assert "kanban.max_spawn: 0" in cause
    assert "full" not in cause


def test_busy_assignee_reports_the_profile_cap_and_its_count(
    kanban_home, all_assignees_spawnable,
):
    _claim_running("default", ("busy-1", "busy-2"), assignee="alice")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=2,
        )

    assert not spawns and not res.spawned
    assert [t for _tid, t, _n in res.skipped_per_profile_capped] == ["alice"]

    kind, cause, advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_PROFILE_SATURATED
    assert "alice=2" in cause and "kanban.max_in_progress_per_profile" in cause
    assert "Check profile health" not in advice


# ---------------------------------------------------------------------------
# No runnable supply, and a real spawn failure
# ---------------------------------------------------------------------------


def test_only_unroutable_rows_is_no_spawnable_supply(kanban_home, monkeypatch):
    """Ready rows exist, none of them spawnable: routing, not capacity."""
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: name != "orion-cc")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="lane-card", assignee="orion-cc")
        kb.create_task(conn, title="unrouted-card", assignee=None)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert not spawns and not res.spawned
    assert len(res.skipped_nonspawnable) == 1
    assert len(res.skipped_unassigned) == 1

    kind, cause, _advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_NO_SPAWNABLE_SUPPLY
    assert "unassigned=1" in cause and "nonspawnable_lane=1" in cause


def test_a_real_spawn_failure_keeps_the_profile_health_advice():
    """The old advice survives where it belongs: workers that failed to run."""
    res = kbd.DispatchResult(auto_blocked=["t1", "t2"], crashed=["t3"])
    kind, cause, advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_SPAWN_FAILURE
    assert "auto_blocked=2" in cause and "crashed=1" in cause
    assert "Check profile health (venv, PATH, credentials)" in advice


# ---------------------------------------------------------------------------
# Guard deferral, the honest fallback, and classification priority
# ---------------------------------------------------------------------------


def test_a_guard_hold_is_reported_as_a_deferral():
    res = kbd.DispatchResult(respawn_guarded=[("t1", "recent_success")])
    kind, cause, _advice = kbd.describe_stall([("default", res)])
    assert kind == kbd.STALL_DEFERRED
    assert "recent_success=1" in cause


def test_an_unexplained_zero_still_blames_profile_health():
    """Nothing cap-, guard- or routing-shaped: keep the original suspicion."""
    kind, cause, advice = kbd.describe_stall([("default", kbd.DispatchResult())])
    assert kind == kbd.STALL_PROFILE_HEALTH
    assert "Check profile health (venv, PATH, credentials)" in advice
    assert "no cap, guard" in cause


def test_occupancy_outranks_the_other_evidence():
    """A saturated tick also carries guards and failures; capacity is the why."""
    res = kbd.DispatchResult(
        capacity_hold=kbd.CapacityHold(
            scope="host", running=4, cap=4, board_running=4, other_running=0,
        ),
        respawn_guarded=[("t1", "recent_success")],
        auto_blocked=["t2"],
        skipped_unassigned=["t3"],
    )
    kind, cause, _advice = kbd.describe_stall([("tower", res)])
    assert kind == kbd.STALL_HOST_SATURATED
    assert "running=4/4" in cause and "tower=4" in cause


def test_a_failed_board_tick_contributes_no_evidence():
    """``None`` = that board's tick failed; it must not fabricate counts."""
    res = kbd.DispatchResult(
        capacity_hold=kbd.CapacityHold(
            scope="host", running=2, cap=2, board_running=2, other_running=0,
        ),
    )
    kind, cause, _advice = kbd.describe_stall([("tower", res), ("broken", None)])
    assert kind == kbd.STALL_HOST_SATURATED
    assert "tower=2" in cause and "broken" not in cause
