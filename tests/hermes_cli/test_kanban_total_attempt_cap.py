"""Opt-in total admission budget is independent of failure and cooldown policy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import threading

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_claim_budget_survives_handoff_and_reopen(tmp_path, monkeypatch, lane):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    db = tmp_path / "board.db"
    with kbc.connect(db) as conn:
        with pytest.raises(ValueError):
            kb.create_task(conn, title="invalid", max_attempts=0)
        tid = kb.create_task(conn, title="bounded", assignee="builder", max_attempts=1)
        unlimited = kb.create_task(conn, title="unlimited", assignee="builder")
        if lane == "review":
            conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
            conn.commit()
        claim = kb.claim_review_task if lane == "review" else kb.claim_task
        first = claim(conn, tid, expect_assignee="builder")
        assert (first.max_attempts, first.attempts_used) == (1, 1)
        assert claim(conn, tid, expect_assignee="builder") is None
        assert kb.get_task(conn, tid).attempts_used == 1
        assert kb.claim_task(conn, unlimited) is not None
        conn.execute("UPDATE tasks SET status = ?, claim_lock = NULL, current_run_id = NULL, "
                     "assignee = 'reviewer', consecutive_failures = 0 WHERE id = ?", (lane, tid))
        conn.commit()
    with kbc.connect(db) as reopened:
        assert claim(reopened, tid, expect_assignee="reviewer") is None
        saved = kb.get_task(reopened, tid)
        assert (saved.max_attempts, saved.attempts_used, saved.assignee) == (1, 1, "reviewer")
        assert kb.get_task(reopened, unlimited).max_attempts is None


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_concurrent_claims_and_exhausted_dispatch_do_not_spawn(tmp_path, monkeypatch, all_assignees_spawnable, lane):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db = tmp_path / "board.db"
    with kbc.connect(db) as conn:
        tid = kb.create_task(conn, title="one slot", assignee="worker", max_attempts=1)
        if lane == "review":
            conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
            conn.commit()
    gate = threading.Barrier(2)

    def attempt(_):
        with kbc.connect(db) as conn:
            gate.wait(timeout=5)
            return (kb.claim_review_task if lane == "review" else kb.claim_task)(conn, tid)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sum(item is not None for item in results) == 1
    with kbc.connect(db) as conn:
        assert kb.get_task(conn, tid).attempts_used == 1
        # Operator reclaim is a public reset path: it restores the lane and clears the failure counter.
        assert kb.reclaim_task(conn, tid, reason="handoff")
        assert kb.get_task(conn, tid).status == lane
        conn.execute("UPDATE tasks SET last_failure_error = 'quota exhausted' WHERE id = ?", (tid,))
        conn.commit()
        spawned = []
        dry = kbd.dispatch_once(conn, dry_run=True, spawn_fn=lambda *_: spawned.append(1))
        assert kb.get_task(conn, tid).status == lane  # dry-run never mutates
        actual = kbd.dispatch_once(conn, spawn_fn=lambda *_: spawned.append(1))
        kbd.dispatch_once(conn, spawn_fn=lambda *_: spawned.append(1))
        assert (tid, "total_attempts_exhausted") in dry.respawn_guarded
        assert (tid, "total_attempts_exhausted") in actual.respawn_guarded
        exhausted_events = [e for e in kb.list_events(conn, tid)
                            if e.kind == "respawn_guarded" and (e.payload or {}).get("reason") == "total_attempts_exhausted"]
        if lane == "ready":
            # Parked for a human, not left looking stranded in ready; an unblock cannot renew it.
            parked = kb.get_task(conn, tid)
            assert (parked.status, parked.block_kind) == ("blocked", "needs_input")
            assert exhausted_events == []
            assert kb.unblock_task(conn, tid)
            kbd.dispatch_once(conn, spawn_fn=lambda *_: spawned.append(1))
            assert kb.get_task(conn, tid).status in {"blocked", "triage"}
        else:
            assert kb.get_task(conn, tid).status == "review"
            assert len(exhausted_events) == 1  # one report, not one event per tick
        assert spawned == []
        assert kb.get_task(conn, tid).attempts_used == 1


def test_exhaustion_does_not_cancel_a_concurrently_admitted_final_worker(
    tmp_path, monkeypatch, all_assignees_spawnable,
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db = tmp_path / "board.db"
    with kbc.connect(db) as conn, kbc.connect(db) as other:
        tid = kb.create_task(conn, title="final admission", assignee="worker", max_attempts=1)
        original_guard = kbd.check_respawn_guard
        claims = []

        def admit_before_guard(current, task_id, **kwargs):
            claims.append(kb.claim_task(other, task_id, claimer="final-worker"))
            return original_guard(current, task_id, **kwargs)

        monkeypatch.setattr(kbd, "check_respawn_guard", admit_before_guard)
        spawned = []
        result = kbd.dispatch_once(conn, spawn_fn=lambda *_: spawned.append(1))
        assert (tid, "total_attempts_exhausted") in result.respawn_guarded
        active = kb.get_task(conn, tid)
        assert active is not None and claims[0] is not None
        assert active.status == "running"
        assert active.claim_lock == "final-worker"
        assert active.current_run_id == claims[0].current_run_id
        assert active.attempts_used == 1
        assert kb.list_runs(conn, tid)[-1].ended_at is None
        assert spawned == []


def test_cli_create_and_show_expose_cap_and_reject_zero(tmp_path, monkeypatch, capsys):
    from hermes_cli import kanban as cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    parser = cli.build_parser(argparse.ArgumentParser().add_subparsers(dest="_top"))
    args = parser.parse_args(["create", "bounded", "--max-attempts", "2", "--initial-status", "blocked", "--json"])
    assert cli.kanban_command(args) == 0
    created = json.loads(capsys.readouterr().out)
    assert (created["max_attempts"], created["attempts_used"]) == (2, 0)
    assert cli.kanban_command(parser.parse_args(["show", created["id"], "--json"])) == 0
    shown = json.loads(capsys.readouterr().out)["task"]
    assert (shown["max_attempts"], shown["attempts_used"]) == (2, 0)
    assert cli.kanban_command(parser.parse_args(["create", "invalid", "--max-attempts", "0"])) == 2
    assert "--max-attempts must be >= 1" in capsys.readouterr().err
    with kbc.connect() as conn:
        assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1


def test_existing_database_migrates_uncapped_without_invented_usage(tmp_path, monkeypatch):
    import sqlite3

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    db = tmp_path / "legacy.db"
    with kbc.connect(db) as conn:
        tid = kb.create_task(conn, title="old card", assignee="builder")
    raw = sqlite3.connect(db)
    raw.execute("ALTER TABLE tasks DROP COLUMN max_attempts")
    raw.execute("ALTER TABLE tasks DROP COLUMN attempts_used")
    raw.commit()
    raw.close()
    kb._INITIALIZED_PATHS.discard(str(db.resolve()))
    with kbc.connect(db) as conn:
        old = kb.get_task(conn, tid)
        assert (old.max_attempts, old.attempts_used) == (None, 0)
        assert kb.claim_task(conn, tid).attempts_used == 1
