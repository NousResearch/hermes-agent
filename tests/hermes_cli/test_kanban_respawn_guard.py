"""The respawn guard's ``blocker_auth`` evidence (``hermes_cli.kanban_db_respawn_guard``).

A quota/auth ``tasks.last_failure_error`` stamp left by an older run must not park a card a newer
run superseded (#119070; live write-up shimpeiws/hermes-setup#545), and clearing the stamp stays
the operator's retry. Cooldown order, the ``crashed`` exclusion and the curated pattern live in
``test_kanban_db.py``.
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


def _seed_ended_run(conn, tid, *, outcome, error=None, ended_at=5_000_000):
    """Claim ``tid`` and close its run with ``outcome``/``error``; the caller
    then resets the task row."""
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome=?, status='failed', ended_at=?, error=? WHERE id=?",
        (outcome, ended_at, error, run_id),
    )


def test_respawn_guard_ignores_stale_stamp_after_later_run(kanban_home):
    """A quota/auth ``last_failure_error`` left by an OLDER failure must not
    park the card once a later run ended without that diagnosis.

    The stamp is written only on failures and cleared only on success, an
    unblock, a manual reclaim, ``assign_task`` to another profile or a board transfer, so a run that ends
    ``blocked`` (observation timeout) or ``review_requested`` leaves the stale
    quota string behind.
    Judging the stamp instead of the latest run's own ``error`` parked ready
    cards forever — observed live in shimpeiws/hermes-setup#545 and the same
    wedge as upstream #119070 in the review lane.
    """
    with kbc.connect() as conn:
        stale_stamp = "pid 1 exited rate-limited (quota wall) — requeued"

        # Latest run ended ``blocked`` with no error text: the quota stamp is
        # stale and the card must be allowed to respawn.
        timed_out = kb.create_task(conn, title="timed out", assignee="a")
        _seed_ended_run(conn, timed_out, outcome="blocked")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, timed_out),
        )

        # Same stale stamp on the review lane after a ``review_requested``
        # run — the #119070 wedge.
        handed_off = kb.create_task(conn, title="handed off", assignee="a")
        _seed_ended_run(conn, handed_off, outcome="review_requested")
        conn.execute(
            "UPDATE tasks SET status='review', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, handed_off),
        )

        conn.commit()

        assert kbd.check_respawn_guard(conn, timed_out) is None
        assert kbd.check_respawn_guard(conn, handed_off, lane="review") is None


def test_respawn_guard_cleared_stamp_lets_operator_retry(kanban_home):
    """``unblock_task`` NULLs ``last_failure_error`` — the operator's "retry".

    A card blocked by a quota/auth ``gave_up`` run must respawn after a real
    unblock even though the run's recorded ``error`` still matches the blocker
    pattern: otherwise the cleared stamp buys nothing and the card re-parks on
    the next tick with no CLI escape left.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="auth gave up", assignee="a")
        _seed_ended_run(
            conn, tid, outcome="gave_up", error="provider authentication failed",
        )
        conn.execute(
            "UPDATE tasks SET status='blocked', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "consecutive_failures=2, last_failure_error=? WHERE id=?",
            ("provider authentication failed", tid),
        )
        conn.commit()

        # Guarded while still blocked-fresh: fresh auth evidence, stamp set.
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"

        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


def _seed_pr_comment(conn, tid, *, at: int) -> None:
    """Insert a task_comment carrying a GitHub PR URL at epoch ``at``."""
    import json as _json
    conn.execute(
        "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?,?,?,?)",
        (tid, "worker", "PR: https://github.com/foo/bar/pull/123", at),
    )
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?,?,?,?,?)",
        (tid, None, "commented", _json.dumps({"author": "worker"}), at),
    )


def _seed_event(conn, tid, kind: str, *, at: int, payload: dict | None = None) -> None:
    import json as _json
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?,?,?,?,?)",
        (tid, None, kind, _json.dumps(payload or {}), at),
    )


def test_active_pr_guard_lifts_on_pr_merged(kanban_home):
    """Merge-aware release (t_f36a9daf): a ``pr_merged`` event strictly after the
    newest PR-comment lifts ``active_pr`` immediately — the duplicate-PR risk is
    gone once the PR is merged."""
    import time as _time
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="has pr", assignee="a")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=NULL WHERE id=?", (tid,))
        now = int(_time.time())
        _seed_pr_comment(conn, tid, at=now - 3600)
        conn.commit()
        # Before merge: guarded.
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"
        # PR merged after the comment: guard lifts.
        _seed_event(conn, tid, "pr_merged", at=now - 60, payload={"pr": 123})
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid) is None


def test_active_pr_guard_stays_without_merge(kanban_home):
    """Safety: without a ``pr_merged`` (or handoff) event the ``active_pr``
    guard still holds — the duplicate-PR protection is not weakened."""
    import time as _time
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="has pr no merge", assignee="a")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=NULL WHERE id=?", (tid,))
        now = int(_time.time())
        _seed_pr_comment(conn, tid, at=now - 3600)
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_backoff_cache_skips_recheck_when_nothing_changed(kanban_home):
    """Backoff (t_f36a9daf): a recent ``respawn_guarded`` event with no newer card
    activity reuses the cached reason — the dispatcher stops re-running the full
    guard check every tick."""
    import time as _time
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="backoff", assignee="a")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=NULL WHERE id=?", (tid,))
        now = int(_time.time())
        _seed_pr_comment(conn, tid, at=now - 7200)
        _seed_event(conn, tid, "respawn_guarded", at=now - 60, payload={"reason": "active_pr"})
        conn.commit()
        # Cached: returns active_pr from the backoff cache.
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"
        # A newer comment invalidates the cache → full re-check runs.
        _seed_pr_comment(conn, tid, at=now - 30)
        conn.commit()
        # Still active_pr (PR comment still present, no merge) but via full path.
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_respawn_guarded_event_deduped_on_repeat_ticks(kanban_home, monkeypatch):
    """Event dedupe (t_f36a9daf): ``_dispatch_lane_task`` appends a
    ``respawn_guarded`` event only when the reason changes or the dedupe window
    elapsed — not on every dispatcher tick."""
    import time as _time
    from hermes_cli import kanban_db_respawn_guard as rg
    from hermes_cli import profiles_run_elsewhere as _pre
    monkeypatch.setattr(_pre, "profile_exists_here", lambda name: name == "a")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="dedupe", assignee="a")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=NULL WHERE id=?", (tid,))
        now = int(_time.time())
        _seed_pr_comment(conn, tid, at=now - 7200)
        conn.commit()

        row = conn.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()

        def _count_guarded():
            return conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='respawn_guarded'",
                (tid,)).fetchone()[0]

        # Tick 1: guard fires, event written.
        res = kbd.DispatchResult()
        kbd._dispatch_lane_task(conn, row, "a", res, lane="ready", dry_run=False,
                                ttl_seconds=300, board=None, failure_limit=2,
                                spawn_fn=None, per_profile_cap=None, per_profile_running={})
        assert res.respawn_guarded == [(tid, "active_pr")]
        assert _count_guarded() == 1

        # Tick 2 (same reason, within dedupe window): no new event.
        row = conn.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        res2 = kbd.DispatchResult()
        kbd._dispatch_lane_task(conn, row, "a", res2, lane="ready", dry_run=False,
                                ttl_seconds=300, board=None, failure_limit=2,
                                spawn_fn=None, per_profile_cap=None, per_profile_running={})
        assert res2.respawn_guarded == [(tid, "active_pr")]
        assert _count_guarded() == 1  # deduped

        # Simulate window elapsed: age the last event beyond the dedupe window.
        conn.execute(
            "UPDATE task_events SET created_at=? WHERE task_id=? AND kind='respawn_guarded'",
            (now - rg._RESPAWN_GUARD_EVENT_DEDUPE_SECONDS - 10, tid))
        conn.commit()
        row = conn.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        res3 = kbd.DispatchResult()
        kbd._dispatch_lane_task(conn, row, "a", res3, lane="ready", dry_run=False,
                                ttl_seconds=300, board=None, failure_limit=2,
                                spawn_fn=None, per_profile_cap=None, per_profile_running={})
        assert _count_guarded() == 2  # window elapsed → written again


def test_dod_gate_returned_reclaimed_within_one_tick(kanban_home):
    """Immediate re-promote (t_f36a9daf): a ``running`` card with a
    ``dod_gate_comment`` event and a dead worker is requeued to ``ready`` by
    ``reclaim_dod_gate_returned`` on the same tick — not after the 4h stale
    timeout."""
    import time as _time
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="dod blocked", assignee="a")
        # Simulate a claimed running card with a dead PID.
        kb.claim_task(conn, tid)
        now = int(_time.time())
        conn.execute(
            "UPDATE tasks SET status='running', worker_pid=999999999, "
            "worker_started_at=? WHERE id=?", (now, tid))
        run_id = kb.get_task(conn, tid).current_run_id
        # DoD gate posted a block comment during the run.
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES (?,?,?,?,?)",
            (tid, run_id, "dod_gate_comment", '{"author": "dod_gate"}', now))
        conn.commit()

        reclaimed = kbd.reclaim_dod_gate_returned(conn)
        assert tid in reclaimed
        row = kb.get_task(conn, tid)
        assert row.status == "ready", f"expected ready, got {row.status}"
        assert row.claim_lock is None
        # A dod_gate_returned event was written.
        ev = conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? AND kind='dod_gate_returned'",
            (tid,)).fetchone()
        assert ev is not None


def test_dod_gate_reclaim_skips_live_worker(kanban_home):
    """Safety: a card whose worker PID is still alive is NOT reclaimed — the
    in-run retry path must stay intact."""
    import os as _os
    import time as _time
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="dod blocked live", assignee="a")
        kb.claim_task(conn, tid)
        now = int(_time.time())
        # Use our own PID — definitely alive. Leave worker_started_at NULL so
        # the legacy "existence = alive" path applies (no fingerprint to compare).
        conn.execute(
            "UPDATE tasks SET status='running', worker_pid=?, "
            "worker_started_at=NULL WHERE id=?", (_os.getpid(), tid))
        run_id = kb.get_task(conn, tid).current_run_id
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES (?,?,?,?,?)",
            (tid, run_id, "dod_gate_comment", '{"author": "dod_gate"}', now))
        conn.commit()

        reclaimed = kbd.reclaim_dod_gate_returned(conn)
        assert tid not in reclaimed
        assert kb.get_task(conn, tid).status == "running"
