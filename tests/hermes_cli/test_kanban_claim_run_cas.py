"""Regression tests for run-id-fenced Kanban claim and reclaim CAS paths (#174960)."""

from __future__ import annotations

import time
from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _isolated_board(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / ".hermes"
    home.mkdir()
    kanban_home = tmp_path / "kanban-home"
    kanban_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(kanban_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()


def test_heartbeat_claim_enforces_expected_run_id(tmp_path, monkeypatch):
    """heartbeat_claim must not extend a successor's claim when the caller only
    holds the shared claim_lock and a stale expected_run_id."""
    _isolated_board(tmp_path, monkeypatch)

    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="heartbeat CAS", assignee="test-worker")
        att1 = kb.claim_task(conn, tid)
        assert att1 is not None and att1.current_run_id is not None
        assert kb.reclaim_task(conn, tid, reason="retry", signal_fn=lambda *_args: None) is True
        att2 = kb.claim_task(conn, tid)
        assert att2 is not None and att2.current_run_id is not None
        assert att2.claim_lock == att1.claim_lock
        assert att2.claim_expires is not None

        rewound = att2.claim_expires - 60
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?", (rewound, tid))
            conn.execute(
                "UPDATE task_runs SET claim_expires = ? WHERE id = ?",
                (rewound, att2.current_run_id),
            )

        def expires():
            task_exp = conn.execute(
                "SELECT claim_expires FROM tasks WHERE id = ?", (tid,)
            ).fetchone()["claim_expires"]
            run_exp = conn.execute(
                "SELECT claim_expires FROM task_runs WHERE id = ?",
                (att2.current_run_id,),
            ).fetchone()["claim_expires"]
            return task_exp, run_exp

        assert kb.heartbeat_claim(
            conn, tid, claimer=att1.claim_lock, expected_run_id=att1.current_run_id,
        ) is False
        assert expires() == (rewound, rewound)

        assert kb.heartbeat_claim(
            conn, tid, claimer=att2.claim_lock, expected_run_id=att2.current_run_id,
        ) is True
        task_exp, run_exp = expires()
        assert task_exp > rewound and run_exp > rewound
        assert task_exp == run_exp


def test_reclaim_task_does_not_wipe_successor_claimed_during_kill_wait(tmp_path, monkeypatch):
    """A successor claimed under the same lock during the kill wait must survive
    reclaim_task's CAS (current_run_id changed while terminating att1)."""
    _isolated_board(tmp_path, monkeypatch)

    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="reclaim CAS", assignee="test-worker")
        att1 = kb.claim_task(conn, tid)
        assert att1 is not None and att1.current_run_id is not None
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (999999, tid))

        state = {"alive": True}
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: state["alive"])
        claimed: list = []

        def signal_fn(_pid, _sig):
            if claimed:
                return
            assert kb.block_task(
                conn, tid, reason="stuck", expected_run_id=att1.current_run_id,
            ) is True
            assert kb.unblock_task(conn, tid) is True
            att2 = kb.claim_task(conn, tid)
            assert att2 is not None
            claimed.append(att2)
            state["alive"] = False

        assert kb.reclaim_task(conn, tid, reason="operator", signal_fn=signal_fn) is False
        att2 = claimed[0]
        task = kb.get_task(conn, tid)
        assert task.status == "running"
        assert task.current_run_id == att2.current_run_id
        assert task.claim_lock == att2.claim_lock


def test_detect_stale_running_does_not_wipe_or_defer_successor_claimed_during_kill_wait(
    tmp_path, monkeypatch,
):
    """A successor claimed during the termination wait must survive detect_stale_running
    both when att1's worker exits and when it survives the kill."""
    _isolated_board(tmp_path, monkeypatch)

    with kbc.connect_closing() as conn:
        def make_stale_attempt():
            tid = kb.create_task(conn, title="stale CAS", assignee="test-worker")
            att = kb.claim_task(conn, tid)
            assert att is not None and att.current_run_id is not None
            stale_at = int(time.time()) - 7200
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET worker_pid = ?, started_at = ?, last_heartbeat_at = NULL "
                    "WHERE id = ?", (999999, stale_at, tid),
                )
                conn.execute(
                    "UPDATE task_runs SET started_at = ? WHERE id = ?",
                    (stale_at, att.current_run_id),
                )
            return tid, att

        # (a) worker exits during the kill wait: no reclaim of the successor.
        tid_a, att1_a = make_stale_attempt()
        state = {"alive": True}
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: state["alive"])
        claimed_a: list = []

        def signal_a(_pid, _sig):
            if claimed_a:
                return
            assert kb.block_task(
                conn, tid_a, reason="stuck", expected_run_id=att1_a.current_run_id,
            ) is True
            assert kb.unblock_task(conn, tid_a) is True
            att2 = kb.claim_task(conn, tid_a)
            assert att2 is not None
            claimed_a.append(att2)
            state["alive"] = False

        assert kbd.detect_stale_running(
            conn, stale_timeout_seconds=1, signal_fn=signal_a,
        ) == []
        att2_a = claimed_a[0]
        task_a = kb.get_task(conn, tid_a)
        assert task_a.status == "running"
        assert task_a.current_run_id == att2_a.current_run_id
        assert task_a.claim_lock == att2_a.claim_lock

        # (b) worker survives the kill: the defer path must not touch att2.
        tid_b, att1_b = make_stale_attempt()
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
        claimed_b: list = []

        def signal_b(_pid, _sig):
            if claimed_b:
                return
            assert kb.block_task(
                conn, tid_b, reason="stuck", expected_run_id=att1_b.current_run_id,
            ) is True
            assert kb.unblock_task(conn, tid_b) is True
            att2 = kb.claim_task(conn, tid_b)
            assert att2 is not None
            claimed_b.append(att2)

        assert kbd.detect_stale_running(
            conn, stale_timeout_seconds=1, signal_fn=signal_b,
        ) == []
        att2_b = claimed_b[0]
        task_b = kb.get_task(conn, tid_b)
        run_exp = conn.execute(
            "SELECT claim_expires FROM task_runs WHERE id = ?", (att2_b.current_run_id,),
        ).fetchone()["claim_expires"]
        assert task_b.status == "running"
        assert task_b.current_run_id == att2_b.current_run_id
        assert task_b.claim_expires == att2_b.claim_expires
        assert run_exp == att2_b.claim_expires
        deferred = [
            event for event in kb.list_events(conn, tid_b)
            if event.kind == "reclaim_deferred" and event.run_id == att2_b.current_run_id
        ]
        assert deferred == []


def test_release_stale_claims_does_not_defer_successor_claimed_during_kill_wait(
    tmp_path, monkeypatch,
):
    """If an expired claim transitions to a successor under the same claim_lock while
    release_stale_claims is terminating att1, neither defer nor reclaim touches att2."""
    _isolated_board(tmp_path, monkeypatch)

    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="stale ttl CAS", assignee="test-worker")
        att1 = kb.claim_task(conn, tid)
        assert att1 is not None and att1.current_run_id is not None
        stale_hb = int(time.time()) - 7200
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_pid = ?, claim_expires = 1, last_heartbeat_at = ? "
                "WHERE id = ?", (999999, stale_hb, tid),
            )

        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
        claimed: list = []

        def signal_fn(_pid, _sig):
            if claimed:
                return
            assert kb.block_task(
                conn, tid, reason="stuck", expected_run_id=att1.current_run_id,
            ) is True
            assert kb.unblock_task(conn, tid) is True
            att2 = kb.claim_task(conn, tid)
            assert att2 is not None
            claimed.append(att2)

        assert kb.release_stale_claims(conn, signal_fn=signal_fn) == 0
        att2 = claimed[0]
        task = kb.get_task(conn, tid)
        assert task.status == "running"
        assert task.current_run_id == att2.current_run_id
        assert task.claim_expires == att2.claim_expires
        deferred = [
            event for event in kb.list_events(conn, tid)
            if event.kind == "reclaim_deferred" and event.run_id == att2.current_run_id
        ]
        assert deferred == []
