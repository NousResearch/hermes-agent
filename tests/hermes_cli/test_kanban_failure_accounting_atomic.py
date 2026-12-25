"""The reaper and the breaker are ONE decision.

A crashed / timed-out worker used to be released to ``ready`` in one transaction and counted
against the breaker in a second. A notifier (or a second dispatcher) that read between the two saw
"crashed, ready" for a card the breaker was about to block, and promised a retry that never came.
Both accountings now commit with the release, so a card that is ``ready`` afterwards really has a
retry queued, and a tripped one is observed as ``blocked`` + ``gave_up`` directly.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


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


def _other_view(tid: str):
    """What a concurrent reader (notifier / second dispatcher) can see right now."""
    with kbc.connect() as other:
        status = other.execute("SELECT status FROM tasks WHERE id=?", (tid,)).fetchone()[0]
        kinds = [r[0] for r in other.execute("SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,))]
    return status, kinds


def _claimed_dead_worker(conn, tid: str, pid: int, exit_code: int = 1) -> None:
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
    conn.commit()
    kbd._record_worker_exit(pid, exit_code << 8)


@pytest.mark.parametrize("max_retries, final_status, final_kinds", [
    (1, "blocked", ["crashed", "gave_up"]),   # this crash trips the breaker
    (5, "ready", ["crashed"]),                # below the limit: a retry really is queued
])
def test_crash_is_accounted_in_the_reclaim_txn(kanban_home, monkeypatch, max_retries, final_status, final_kinds):
    probes = []
    real_account = kbd._account_crashes

    def probing(conn, details, **kw):
        probes.append(_other_view(details[0][0]))  # called mid-sweep: nothing may be committed yet
        return real_account(conn, details, **kw)

    monkeypatch.setattr(kbd, "_account_crashes", probing)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a", max_retries=max_retries)
        _claimed_dead_worker(conn, tid, 75001)
        kbd.detect_crashed_workers(conn)

    # Mid-sweep a concurrent reader still saw the claim: neither "crashed" nor "ready" was visible.
    assert len(probes) == 1
    assert probes[0][0] == "running" and "crashed" not in probes[0][1] and "gave_up" not in probes[0][1]
    status, kinds = _other_view(tid)
    assert status == final_status
    assert [k for k in kinds if k in ("crashed", "gave_up")] == final_kinds


def test_timeout_is_accounted_in_the_same_txn_and_trips_atomically(kanban_home, monkeypatch):
    probes = []
    real = kbd._record_task_failure

    def probing(conn, task_id, *a, **kw):
        probes.append(_other_view(task_id))
        return real(conn, task_id, *a, **kw)

    monkeypatch.setattr(kbd, "_record_task_failure", probing)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a", max_runtime_seconds=1, max_retries=1)
        kb.claim_task(conn, tid)
        kbd._set_worker_pid(conn, tid, os.getpid())
        started = int(time.time()) - 30
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET started_at=? WHERE id=?", (started, tid))
            conn.execute("UPDATE task_runs SET started_at=? WHERE id=(SELECT current_run_id FROM tasks WHERE id=?)",
                         (started, tid))
        assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)

    assert len(probes) == 1
    assert probes[0][0] == "running" and "timed_out" not in probes[0][1]
    status, kinds = _other_view(tid)
    assert status == "blocked"
    assert [k for k in kinds if k in ("timed_out", "gave_up")] == ["timed_out", "gave_up"]


def test_iteration_budget_event_carries_its_budget_below_the_limit(kanban_home):
    """The below-limit ``timed_out`` event used to drop ``budget_used``/``budget_max`` (only a trip kept
    them), so both notification surfaces could not say it was an iteration budget, not a clock."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a", max_retries=5)
        kb.claim_task(conn, tid)
        assert kbd._record_task_failure(
            conn, tid, error="Iteration budget exhausted (60/60) — task could not complete",
            outcome="timed_out", release_claim=True, end_run=True,
            event_payload_extra={"budget_used": 60, "budget_max": 60},
        ) is False
        ev = next(e for e in kb.list_events(conn, tid) if e.kind == "timed_out")
        assert ev.payload["budget_used"] == 60 and ev.payload["budget_max"] == 60
        assert ev.payload["failures"] == 1 and "limit_seconds" not in ev.payload
