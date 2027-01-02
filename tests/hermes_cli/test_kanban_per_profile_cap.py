"""Regression tests for #21582 — per-profile concurrency cap in dispatcher.

When ``kanban.max_in_progress_per_profile`` is set, no single profile
gets more than N workers running at once even if the global
``max_in_progress`` cap would allow it. Prevents one profile's local
model / API quota / browser pool from being overwhelmed by a fan-out.
"""
from __future__ import annotations

import os
import tempfile

import pytest


@pytest.fixture()
def isolated_kanban_home_with_profiles(monkeypatch):
    """Spin up a fresh HERMES_HOME with kanban DB + alpha/beta profiles."""
    test_home = tempfile.mkdtemp(prefix="kanban_per_profile_cap_test_")
    for prof in ("alpha", "beta", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")  # identity marker: a bare dir is not a profile
    monkeypatch.setenv("HERMES_HOME", test_home)
    from hermes_cli import kanban_db
    yield kanban_db


def _fake_spawn(*args, **kwargs):
    return 12345




def test_cap_2_balances_two_profiles(isolated_kanban_home_with_profiles):
    """With cap=2: 2 alpha + 2 beta dispatched; remaining 3 alpha + 1 beta
    deferred to skipped_per_profile_capped."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(5):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")
        for i in range(3):
            kb.create_task(conn, title=f"b{i}", assignee="beta")
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=True,
            max_in_progress_per_profile=2,
        )
    spawn_assignees = [s[1] for s in res.spawned]
    capped_assignees = [c[1] for c in res.skipped_per_profile_capped]
    assert spawn_assignees.count("alpha") == 2
    assert spawn_assignees.count("beta") == 2
    assert capped_assignees.count("alpha") == 3
    assert capped_assignees.count("beta") == 1




def test_capped_tasks_dispatched_on_subsequent_tick(isolated_kanban_home_with_profiles):
    """A task deferred this tick because its profile was at cap should be
    eligible for dispatch on the next tick (after running tasks complete).
    This verifies the cap is per-tick state, not a permanent block."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        [kb.create_task(conn, title=f"a{i}", assignee="alpha") for i in range(3)]

    # First tick: cap=1, only 1 alpha dispatched
    with kbc.connect_closing() as conn:
        res1 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
    assert len(res1.spawned) == 1
    assert len(res1.skipped_per_profile_capped) == 2

    # Simulate the running task completing — set it back to done so the
    # 'running' count drops
    spawned_id = res1.spawned[0][0]
    with kbc.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'done', claim_lock = NULL WHERE id = ?",
                (spawned_id,),
            )

    # Second tick: 1 more alpha should now dispatch
    with kbc.connect_closing() as conn:
        res2 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
    assert len(res2.spawned) == 1
    assert len(res2.skipped_per_profile_capped) == 1
    assert res2.spawned[0][0] != spawned_id  # different task this time


def test_capped_task_writes_diagnostic_event(isolated_kanban_home_with_profiles):
    """A ready card deferred by the per-profile cap must leave a board event so
    ``kanban show``/``tail`` can say "profile busy" instead of the card silently
    sitting in ready (issue #172347)."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    import json

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(2):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")

    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
    assert len(res.spawned) == 1
    capped_id = res.skipped_per_profile_capped[0][0]

    with kbc.connect_closing() as conn:
        rows = list(conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'skipped_per_profile_capped' ORDER BY id DESC",
            (capped_id,),
        ))
    assert rows, "capped task should record a skipped_per_profile_capped event"
    payload = json.loads(rows[0]["payload"])
    assert payload["assignee"] == "alpha"
    assert payload["running"] == 1
    assert payload["cap"] == 1


def test_capped_event_not_duplicated_on_repeat_ticks(isolated_kanban_home_with_profiles):
    """Repeated ticks at the same cap state must not append the same event over
    and over — one row per state change (mirrors skipped_nonspawnable)."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(2):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")

    for _ in range(3):
        with kbc.connect_closing() as conn:
            kbd.dispatch_once(
                conn, spawn_fn=_fake_spawn, dry_run=False,
                max_in_progress_per_profile=1,
            )

    with kbc.connect_closing() as conn:
        rows = list(conn.execute(
            "SELECT COUNT(*) AS n FROM task_events WHERE kind = 'skipped_per_profile_capped'"
        ))
    assert rows[0]["n"] == 1


def test_capped_event_written_when_host_budget_is_spent(isolated_kanban_home_with_profiles):
    """The #172347 repro: ``max_in_progress`` (host) is already full, so the lane
    loop never runs. A ready card still held back by the per-profile cap must
    keep its board evidence — otherwise the exact reported configuration stays
    silent (``_tick_spawn_budget`` returns may_spawn=False)."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    import json

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(2):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")
        kb.create_task(conn, title="b0", assignee="beta")

    # Tick 1: one alpha + one beta start (host cap 2, per-profile cap 1).
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                max_in_progress=2, max_in_progress_per_profile=1)
    assert len(res.spawned) == 2

    # Drop the tick-1 event so only the host-cap-saturated tick can satisfy the
    # assertion below — tick 1 also runs the lane loop, and the fix is about the
    # path that never reaches it.
    with kbc.connect_closing() as conn:
        conn.execute("DELETE FROM task_events WHERE kind = 'skipped_per_profile_capped'")
        conn.commit()

    # Tick 2: the host budget is spent, so this is the silent path.
    with kbc.connect_closing() as conn:
        res2 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                 max_in_progress=2, max_in_progress_per_profile=1)
    assert res2.spawned == []

    with kbc.connect_closing() as conn:
        rows = list(conn.execute(
            "SELECT task_id, payload FROM task_events "
            "WHERE kind = 'skipped_per_profile_capped' ORDER BY id DESC"
        ))
    assert rows, "host-cap-saturated tick must still record the per-profile verdict"
    payload = json.loads(rows[0]["payload"])
    assert payload["assignee"] == "alpha"
    assert payload["running"] == 1
    assert payload["cap"] == 1


def test_capped_event_written_for_review_lane_when_host_budget_is_spent(
    isolated_kanban_home_with_profiles,
):
    """Review-lane cards share the per-profile cap with ready cards, so the
    host-budget-spent tick must record their verdict too — the lane loop that
    normally writes it never runs on that tick."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    import json

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(2):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")
        review_id = kb.create_task(conn, title="r0", assignee="alpha")
        kb.request_review(conn, review_id, summary="handoff", force=True)
        kb.create_task(conn, title="b0", assignee="beta")

    # Tick 1: one alpha starts (host cap 2, per-profile cap 1); the alpha
    # review card is capped out.
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                max_in_progress=2, max_in_progress_per_profile=1)
    assert len(res.spawned) == 1

    # Tick 2: beta starts — the host budget is now spent (2 running).
    with kbc.connect_closing() as conn:
        res2 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                 max_in_progress=2, max_in_progress_per_profile=1)
    assert len(res2.spawned) == 1

    # Drop the events so only the host-cap-saturated tick can satisfy the
    # assertion below — the fix is about the path that never reaches the lane loop.
    with kbc.connect_closing() as conn:
        conn.execute("DELETE FROM task_events WHERE kind = 'skipped_per_profile_capped'")
        conn.commit()

    # Tick 3: the host budget is spent, so the lane loop never runs.
    with kbc.connect_closing() as conn:
        res3 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                 max_in_progress=2, max_in_progress_per_profile=1)
    assert res3.spawned == []

    with kbc.connect_closing() as conn:
        rows = list(conn.execute(
            "SELECT task_id, payload FROM task_events "
            "WHERE kind = 'skipped_per_profile_capped' AND task_id = ?",
            (review_id,),
        ))
    assert rows, "review card at the per-profile cap must get its verdict too"
    payload = json.loads(rows[0]["payload"])
    assert payload["assignee"] == "alpha"
    assert payload["running"] == 1
    assert payload["cap"] == 1


def test_capped_event_written_when_budget_runs_out_mid_tick(isolated_kanban_home_with_profiles):
    """The tick's budget can run out partway through the lane loops: the first
    spawn consumes it, and every later row is skipped by the ``spawned >=
    spawn_budget`` break instead of ``_dispatch_lane_task``. Those rows must
    still get the per-profile verdict — the same silence the ``may_spawn``
    gate had before #172347 (reviewer: "cover cap evidence when the budget
    runs out partway through a tick")."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    import json

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(2):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")
        kb.create_task(conn, title="b0", assignee="beta")

    # Budget 1: one alpha starts and exhausts the tick; the other alpha is at
    # the per-profile cap and must leave its verdict behind.
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                max_in_progress=1, max_in_progress_per_profile=1)
    assert len(res.spawned) == 1

    with kbc.connect_closing() as conn:
        rows = list(conn.execute(
            "SELECT task_id, payload FROM task_events "
            "WHERE kind = 'skipped_per_profile_capped' ORDER BY id DESC"
        ))
    assert rows, "budget-exhausted tick must still record the per-profile verdict"
    payload = json.loads(rows[0]["payload"])
    assert payload["assignee"] == "alpha"
    assert payload["running"] == 1
    assert payload["cap"] == 1
