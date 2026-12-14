"""Regression tests for #21582 — per-profile concurrency cap in dispatcher.

When ``kanban.max_in_progress_per_profile`` is set, no single profile
gets more than N workers running at once even if the global
``max_in_progress`` cap would allow it. Prevents one profile's local
model / API quota / browser pool from being overwhelmed by a fan-out.
"""
from __future__ import annotations

import os
import tempfile
import time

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


def test_capped_guarded_task_defers_with_exact_bucket(isolated_kanban_home_with_profiles):
    """Regression (card t_98bd77cf, successor of t_0b0c0173, finding K-A1):
    with a per-profile cap configured, a task in respawn-guard cooldown
    (``recent_success``) must NOT be spawned through the reserved
    (cap-reserve) path — that path used to claim+spawn without ever calling
    ``check_respawn_guard``. It defers with the exact ``respawn_guarded``
    bucket and one deduplicated task event; the cap precedence is preserved
    (at cap, the task still buckets ``skipped_per_profile_capped``); and a
    dry-run tick reports the bucket without writing the event."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    def _guarded_event_rows(conn, task_id):
        return conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'respawn_guarded'", (task_id,)).fetchall()

    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        guarded = kb.create_task(conn, title="cooled-down", assignee="alpha")
        fresh = kb.create_task(conn, title="fresh", assignee="alpha")
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs "
                "(task_id, profile, status, outcome, started_at, ended_at) "
                "VALUES (?, 'alpha', 'done', 'completed', ?, ?)",
                (guarded, now - 30, now - 20),
            )

    # 1) dry-run + cap: the guarded task reports into the exact bucket, the
    #    fresh one reports a spawn; the event is NOT written on a dry run.
    with kbc.connect_closing() as conn:
        res0 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=True,
            max_in_progress_per_profile=2,
        )
        assert guarded not in [s[0] for s in res0.spawned]
        assert (guarded, "recent_success") in res0.respawn_guarded
        assert fresh in [s[0] for s in res0.spawned]
        assert _guarded_event_rows(conn, guarded) == []

    # 2) real tick + cap: the guarded task defers through the reserved path
    #    (bucket exact, one deduplicated event), the fresh one spawns.
    with kbc.connect_closing() as conn:
        res1 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
        assert guarded not in [s[0] for s in res1.spawned]
        assert (guarded, "recent_success") in res1.respawn_guarded
        assert fresh in [s[0] for s in res1.spawned]
        assert len(_guarded_event_rows(conn, guarded)) == 1

    # 3) same tick shape again: the dedup holds (no second event row for the
    #    same reason), and the cap precedence is preserved — with the fresh
    #    worker now running, alpha is AT the cap, so the guarded card buckets
    #    skipped_per_profile_capped, not respawn_guarded.
    with kbc.connect_closing() as conn:
        res2 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
        assert guarded not in [s[0] for s in res2.spawned]
        assert (guarded, "recent_success") not in res2.respawn_guarded
        assert any(c[0] == guarded and c[1] == "alpha"
                   for c in res2.skipped_per_profile_capped)
        assert len(_guarded_event_rows(conn, guarded)) == 1


