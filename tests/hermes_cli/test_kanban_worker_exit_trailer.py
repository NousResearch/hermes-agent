"""A dead Kanban worker is booked the same way whichever process notices it.

``_recent_worker_exits`` is filled by ``os.waitpid`` and so only knows children of
the process running the sweep; a per-tick ``hermes kanban dispatch`` process finds it
empty. The worker's own exit trailer in its log is the durable witness the sweep reads
instead, and a tripped protocol-violation budget must hold the card until an operator
unblocks it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER, exit_single_query


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _dead_worker_with_log(conn, tid: str, pid: int, rc: int) -> None:
    """Claim ``tid`` for a worker that already exited ``rc`` and wrote its log — never reaped here."""
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute(
        "UPDATE tasks SET worker_pid=?, worker_started_at=NULL, started_at=? WHERE id=?",
        (pid, int(time.time()) - 120, tid),
    )
    conn.commit()
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"the model said something\n\nResume this session with:\n  hermes --resume x\n\n{KANBAN_WORKER_EXIT_TRAILER}{rc}\n")


@pytest.mark.parametrize(
    "rc, event, failure_counted",
    [(0, "protocol_violation", False), (kb.KANBAN_RATE_LIMIT_EXIT_CODE, "rate_limited", False)],
)
def test_fresh_process_sweep_books_the_logged_exit_code(kanban_home, rc, event, failure_counted):
    """Empty reap registry + exit trailer in the log: a clean exit is the protocol violation
    (marker, streak, no unified-budget hit) and a 75 is a rate-limit requeue — not a bare
    ``pid N not alive`` crash that counts a failure."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _dead_worker_with_log(conn, tid, 70001, rc)

        kbd.detect_crashed_workers(conn)

        ev = conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        run = conn.execute(
            "SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()
        task = kb.get_task(conn, tid)
        assert ev["kind"] == event
        assert "not alive" not in (run["error"] or "")
        assert task.status == "ready"
        assert task.consecutive_failures == (1 if failure_counted else 0)
        # The decoded rc lands in the run row so quota (75) vs crash stays tellable after
        # the fact even though the worker_output tail is trimmed (#113611).
        assert kb._json_dict(run["metadata"]).get("exit_code") == rc
        if rc == 0:
            assert kb._json_dict(run["metadata"]).get("protocol_violation") is True
            assert kbd._protocol_violation_streak(conn, tid) == 1
            assert KANBAN_WORKER_EXIT_TRAILER not in (run["error"] or "")
        else:
            assert run["outcome"] == "rate_limited"


def test_violation_budget_trip_holds_until_operator_unblock(kanban_home):
    """The third consecutive clean exit trips the violation budget and ``recompute_ready``
    must not promote the card back the same tick (``consecutive_failures`` is still below
    ``failure_limit``); ``unblock_task`` lifts the hold."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="loop", assignee="a")
        for i in range(kbd._PROTOCOL_VIOLATION_FAILURE_LIMIT):
            _dead_worker_with_log(conn, tid, 71000 + i, 0)
            kbd.detect_crashed_workers(conn)
            kb.recompute_ready(conn, failure_limit=10)
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.consecutive_failures < 10

        kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        kb.recompute_ready(conn, failure_limit=10)
        assert kb.get_task(conn, tid).status == "ready"


def test_plain_budget_trip_still_auto_recovers(kanban_home):
    """A unified-budget trip carries no ``sticky`` marker, so the two recovery paths on main
    survive: raising the dispatcher ``failure_limit`` past the counter promotes the card, and
    ``assign_task`` to a fresh profile (counter reset by design) promotes it too."""
    with kbc.connect() as conn:
        tids = [kb.create_task(conn, title=t, assignee="a") for t in ("raise-limit", "reassign")]
        for tid in tids:
            for i in range(2):
                kbd._record_task_failure(
                    conn, tid, error=f"boom{i}", outcome="crashed", failure_limit=2,
                    release_claim=False, end_run=False,
                )
            assert kb.get_task(conn, tid).status == "blocked"
        assert kb.recompute_ready(conn, failure_limit=2) == 0

        assert kb.recompute_ready(conn, failure_limit=5) == 2
        assert kb.get_task(conn, tids[0]).status == "ready"

        for i in range(2):
            kbd._record_task_failure(
                conn, tids[1], error=f"again{i}", outcome="crashed", failure_limit=2,
                release_claim=False, end_run=False,
            )
        assert kb.get_task(conn, tids[1]).status == "blocked"
        kb.assign_task(conn, tids[1], "other-profile")
        assert kb.recompute_ready(conn, failure_limit=2) == 1
        assert kb.get_task(conn, tids[1]).status == "ready"


def test_exit_single_query_writes_trailer_only_for_kanban_workers(monkeypatch, capsys):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    with pytest.raises(SystemExit) as exc:
        exit_single_query(1)
    assert exc.value.code == 1
    assert KANBAN_WORKER_EXIT_TRAILER not in capsys.readouterr().err

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_1")
    with pytest.raises(SystemExit) as exc:
        exit_single_query(kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    assert exc.value.code == kb.KANBAN_RATE_LIMIT_EXIT_CODE
    assert f"{KANBAN_WORKER_EXIT_TRAILER}{kb.KANBAN_RATE_LIMIT_EXIT_CODE}" in capsys.readouterr().err


def _expire_claim(conn, tid: str) -> None:
    conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?", (int(time.time()) - 3600, tid))
    conn.commit()


def test_expired_claim_of_rate_limited_worker_is_not_a_failure(kanban_home, monkeypatch):
    """A worker that exited 75 and whose claim expired before ``detect_crashed_workers`` ran is
    booked ``rate_limited`` (cooldown, no failure count) instead of ``reclaimed`` (#145820)."""
    classify = kbd._classify_dead_worker_exit

    def classify_with_route(*args, **kwargs):
        dead = classify(*args, **kwargs)
        if dead.rate_limited:
            dead.event_payload["rate_limit_agent_route"] = {"model": "test-model"}
        return dead

    monkeypatch.setattr(kbd, "_classify_dead_worker_exit", classify_with_route)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        for _ in range(3):
            _dead_worker_with_log(conn, tid, 4242, kb.KANBAN_RATE_LIMIT_EXIT_CODE)
            _expire_claim(conn, tid)
            assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None, failure_limit=2) == 1
        row = conn.execute(
            "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,),
        ).fetchone()
        runs = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id = ? ORDER BY id", (tid,),
        ).fetchall()
        assert row["status"] == "ready"
        assert row["consecutive_failures"] == 0
        assert [run["outcome"] for run in runs] == ["rate_limited"] * 3
        assert all(
            kb._json_dict(run["metadata"]).get("exit_code") == kb.KANBAN_RATE_LIMIT_EXIT_CODE
            for run in runs
        )
        assert all(
            kb._json_dict(run["metadata"]).get("rate_limit_agent_route") == {"model": "test-model"}
            for run in runs
        )
        assert "gave_up" not in [e.kind for e in kb.list_events(conn, tid)]
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"


def test_expired_claim_of_crashed_worker_still_counts_a_failure(kanban_home):
    """Only the rate-limit exit is exempt: a dead worker with another exit code keeps the
    #111306 breaker accounting on the expired-claim path."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _dead_worker_with_log(conn, tid, 4243, 1)
        _expire_claim(conn, tid)
        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None, failure_limit=2) == 1
        row = conn.execute("SELECT consecutive_failures FROM tasks WHERE id = ?", (tid,)).fetchone()
        assert row["consecutive_failures"] == 1


def test_expired_claim_reads_the_exit_trailer_from_the_dispatched_board(kanban_home):
    """The trailer lives on the board being dispatched, not on whichever board is current."""
    kb.create_board("named")
    assert kb.get_current_board() == "default"
    with kbc.connect(board="named") as conn:
        tid = kb.create_task(conn, title="t", assignee="a", board="named")
        host = kb._claimer_id().split(":", 1)[0]
        kb.claim_task(conn, tid, claimer=f"{host}:w4244")
        conn.execute("UPDATE tasks SET worker_pid=4244, worker_started_at=NULL WHERE id=?", (tid,))
        conn.commit()
        log = kb.worker_log_path(tid, board="named")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{KANBAN_WORKER_EXIT_TRAILER}{kb.KANBAN_RATE_LIMIT_EXIT_CODE}\n", encoding="utf-8")
        _expire_claim(conn, tid)
        assert kb.release_stale_claims(
            conn, signal_fn=lambda _p, _s: None, failure_limit=2, board="named",
        ) == 1
        row = conn.execute("SELECT consecutive_failures FROM tasks WHERE id = ?", (tid,)).fetchone()
        assert row["consecutive_failures"] == 0


def test_expired_claim_with_a_drifted_host_prefix_still_uses_the_managed_result(kanban_home):
    """A lock minted under another hostname spelling is not host-local, but the run's own
    ``worker_result`` is board-visible, so an exit 75 there is still not a failure."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        lock = "old-name.local:w4245"
        kb.claim_task(conn, tid, claimer=lock)
        conn.execute("UPDATE tasks SET worker_pid=4245, worker_started_at=NULL WHERE id=?", (tid,))
        run_id = conn.execute("SELECT current_run_id FROM tasks WHERE id=?", (tid,)).fetchone()[0]
        payload = json.dumps({"claim_lock": lock, "pid": 4245, "exit_code": kb.KANBAN_RATE_LIMIT_EXIT_CODE})
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, ?, 'worker_result', ?, ?)",
            (tid, run_id, payload, int(time.time())),
        )
        conn.commit()
        _expire_claim(conn, tid)
        assert kb.release_stale_claims(conn, signal_fn=lambda _p, _s: None, failure_limit=2) == 1
        row = conn.execute("SELECT consecutive_failures FROM tasks WHERE id = ?", (tid,)).fetchone()
        assert row["consecutive_failures"] == 0
        assert conn.execute("SELECT outcome FROM task_runs WHERE id=?", (run_id,)).fetchone()[0] == "rate_limited"
