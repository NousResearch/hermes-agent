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


@pytest.mark.parametrize("reason", ["content_policy_blocked", "data_policy_denied", "guardrail_blocked"])
def test_policy_refused_worker_parks_without_crash_or_replay(kanban_home, monkeypatch, reason):
    from hermes_cli.turn_exit import turn_exit_code

    result = {"failed": True, "failure_reason": reason, "failure_retryable": False}
    code = turn_exit_code(result, kanban_worker=True)
    assert code == 79
    assert turn_exit_code(result, kanban_worker=False) == 1
    assert turn_exit_code({**result, "failure_retryable": True}, kanban_worker=True) == 1
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="refused turn", assignee="a", max_retries=5)
        assert kb.claim_task(conn, tid, claimer=f"{host}:w0") is not None
        pid = 71031
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        conn.commit()
        claimed = kb.get_task(conn, tid)
        # The submitting process and bound owner-side interpreter are distinct.
        owner_pid = pid + 100
        kb._append_event(conn, tid, "worker_bound", {"pid": owner_pid, "claim_lock": claimed.claim_lock},
                         run_id=claimed.current_run_id)
        kb._append_event(conn, tid, "worker_result", {
            "pid": owner_pid, "claim_lock": claimed.claim_lock, "exit_code": code
        }, run_id=claimed.current_run_id)
        conn.commit()
        observed = []
        def observer(event, task_id, **fields):
            if event == "on_kanban_worker_exited":
                # A second connection can see the held row, so this event is after commit.
                with kbc.connect() as reader:
                    assert kb.get_task(reader, task_id).status == "blocked"
                observed.append((fields["run_id"], fields["outcome"], fields["retry_status"]))
        monkeypatch.setattr(kb, "_kanban_observer_consumed", lambda event: event == "on_kanban_worker_exited")
        monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", observer)
        assert tid not in kbd.detect_crashed_workers(conn)
        assert observed == [(claimed.current_run_id, "blocked", "blocked")]
        assert not kbd.detect_crashed_workers(conn)
        assert len(observed) == 1
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.consecutive_failures == 0
        assert task.block_kind == "needs_input"
        assert conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='provider_refused'",
                            (tid,)).fetchone()[0] == 1
        assert conn.execute("SELECT outcome FROM task_runs WHERE task_id=?", (tid,)).fetchone()[0] == "blocked"
        kb.recompute_ready(conn)
        assert kb.get_task(conn, tid).status == "blocked"
        assert not kb.claim_task(conn, tid, claimer=f"{host}:w1")


@pytest.mark.parametrize("source", ["trailer", "pid_registry", "wrong_claim"])
def test_old_refusal_trailer_cannot_park_a_new_claim(kanban_home, monkeypatch, source):
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="new claim", assignee="a", max_retries=5)
        assert kb.claim_task(conn, tid, claimer=f"{host}:a") is not None
        old = kb.get_task(conn, tid)
        kb._append_event(conn, tid, "worker_result", {
            "pid": 71821, "claim_lock": old.claim_lock, "exit_code": 79
        }, run_id=old.current_run_id)
        kb._end_run(conn, tid, outcome="crashed")
        conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL WHERE id=?", (tid,))
        conn.commit()
        assert kb.claim_task(conn, tid, claimer=f"{host}:b") is not None
        current = kb.get_task(conn, tid)
        assert current.current_run_id != old.current_run_id
        pid = 71822
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        conn.commit()
        monkeypatch.setattr(kb, "read_worker_log", lambda *a, **kw: f"{KANBAN_WORKER_EXIT_TRAILER}79\n")
        kbd._recent_worker_exits.pop(pid, None)
        if source == "pid_registry":
            kbd._record_worker_exit(pid, 79 << 8)
        if source == "wrong_claim":
            kb._append_event(conn, tid, "worker_result", {
                "pid": pid, "claim_lock": old.claim_lock, "exit_code": 79
            }, run_id=current.current_run_id)
            conn.commit()
        assert tid in kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).status == "ready"
        assert conn.execute("SELECT COUNT(*) FROM task_events WHERE run_id=? AND kind='provider_refused'",
                            (current.current_run_id,)).fetchone()[0] == 0
