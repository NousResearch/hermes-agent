"""A worker whose turn ended as ``compression_deferred`` is retried later, never booked as a crash (#179190)."""
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.turn_exit import turn_exit_code

DEFERRED = {"partial": True, "completed": False, "failed": False, "compression_deferred": True}


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def _worker_run(conn, tid, pid, last_output):
    """One claimed run whose worker died with the exit code its turn result maps to."""
    claimer = f"{kb._claimer_id().split(':', 1)[0]}:w{pid}"
    kb.claim_task(conn, tid, claimer=claimer)
    code = turn_exit_code(DEFERRED, kanban_worker=True)
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_result",
                         {"pid": pid, "claim_lock": claimer, "exit_code": code, "last_output": last_output},
                         run_id=kb.get_task(conn, tid).current_run_id)
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
    kbd.detect_crashed_workers(conn)


def test_deferred_worker_is_retried_with_a_widening_wait_and_no_failure(board, monkeypatch):
    # The worker's last words may name a login or quota error; they must not park the card.
    monkeypatch.setattr(kbd, "_worker_final_output", lambda *a, **k: "summary failed: 401 unauthorized, quota exceeded")
    tid = kb.create_task(board, title="long job", assignee="a")
    clock = time.time()
    monkeypatch.setattr(kb.time, "time", lambda: clock)
    for attempt, wait in enumerate((300, 600, 1200)):
        _worker_run(board, tid, 71000 + attempt, "")
        task = kb.get_task(board, tid)
        assert (task.status, task.consecutive_failures) == ("ready", 0)
        clock += wait - 1
        held = kbd.dispatch_once(board, dry_run=True)
        assert dict(held.respawn_guarded).get(tid) == "compression_cooldown" and not held.spawned
        clock += 1
        assert tid in [row[0] for row in kbd.dispatch_once(board, dry_run=True).spawned]


def test_blocking_and_unblocking_retries_a_deferred_card_now(board):
    tid = kb.create_task(board, title="long job", assignee="a")
    _worker_run(board, tid, 71000, "")
    assert kbd.check_respawn_guard(board, tid) == "compression_cooldown"
    kb.block_task(board, tid, reason="retry")
    kb.unblock_task(board, tid)
    assert kbd.check_respawn_guard(board, tid) is None


def test_a_deferred_card_whose_worker_already_opened_a_pr_gets_no_second_worker(board, monkeypatch):
    tid = kb.create_task(board, title="long job", assignee="a")
    kb.add_comment(board, tid, "a", "Opened https://github.com/example/repo/pull/7")
    _worker_run(board, tid, 71000, "")
    ended = time.time()
    monkeypatch.setattr(kb.time, "time", lambda: ended + 301)
    after = kbd.dispatch_once(board, dry_run=True)
    assert dict(after.respawn_guarded).get(tid) == "active_pr" and not after.spawned
