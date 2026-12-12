"""Transient SQLite contention must not lose a handed-off occurrence (#135487)."""

import json
import sqlite3
from unittest.mock import Mock

import pytest


def test_worker_retries_real_busy_before_ack_and_runs_once(tmp_path, monkeypatch):
    from cron import executions, scheduler

    db = tmp_path / "executions.db"
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", db)
    record = executions.create_execution("busy-job", source="builtin")
    assert executions.mark_execution_handoff_pending(record["id"])
    real_connect = executions._connect

    def immediate_connection():
        conn = real_connect()
        conn.execute("PRAGMA busy_timeout=0")
        return conn

    monkeypatch.setattr(executions, "_connect", immediate_connection)
    holder = sqlite3.connect(db)
    holder.execute("BEGIN IMMEDIATE")
    payload, ack = tmp_path / "payload.json", tmp_path / "ready.json"
    payload.write_text(json.dumps({
        "job": {"id": "busy-job", "execution_id": record["id"]},
        "profile_home": str(tmp_path / "profile"),
    }), encoding="utf-8")
    real_adopt = executions.adopt_claimed_execution
    busy_errors = []

    def adopt(execution_id):
        try:
            return real_adopt(execution_id)
        except sqlite3.OperationalError as exc:
            busy_errors.append(exc.sqlite_errorcode)
            assert not ack.exists()
            holder.rollback()  # deterministic release only after a real failed UPDATE
            raise

    monkeypatch.setattr(executions, "adopt_claimed_execution", adopt)
    run = Mock(return_value=True)
    monkeypatch.setattr(scheduler, "run_one_job", run)
    try:
        try:
            result = scheduler._run_external_worker_payload(payload, ack)
        except sqlite3.OperationalError:
            result = False
    finally:
        holder.close()
    assert busy_errors == [sqlite3.SQLITE_BUSY]
    assert result is True, "worker abandoned occurrence on recoverable SQLite contention"
    run.assert_called_once()
    assert json.loads(ack.read_text(encoding="utf-8-sig"))["execution_id"] == record["id"]
    assert executions.get_execution(record["id"])["status"] == "running"
    assert real_adopt(record["id"]) is None


@pytest.mark.parametrize("outcome", [None, {"status": "running"}, "busy", "locked", "io", "late"])
def test_retry_preserves_cas_errors_and_budget(outcome, monkeypatch):
    """Only contention is retried, a CAS refusal never is, and the budget is one full handoff
    grace from the worker's first attempt, however late the worker started."""
    from cron import executions, scheduler_adoption

    clock = [10.0]

    def sleep(seconds):
        clock[0] += seconds

    def blocked(error):
        def attempt(_execution_id):
            clock[0] += 5.0  # each attempt waits out the ledger's busy timeout
            raise error
        return attempt

    monkeypatch.setattr(scheduler_adoption.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(scheduler_adoption.time, "sleep", sleep)
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    locked = sqlite3.OperationalError("database table is locked")
    locked.sqlite_errorcode = sqlite3.SQLITE_LOCKED | (1 << 8)
    io = sqlite3.OperationalError("disk I/O error")
    io.sqlite_errorcode = sqlite3.SQLITE_IOERR
    grace = executions.HANDOFF_ADOPTION_GRACE_SECONDS
    if outcome in ("busy", "locked", "io"):
        error = {"busy": busy, "locked": locked, "io": io}[outcome]
        adopt = Mock(side_effect=blocked(error))
    elif outcome == "late":
        # Contention outlasting what is left of the gateway's acknowledgement window still
        # adopts: three busy-timeout waits (~15s+) after a cold start that already used most of it.
        contended = blocked(busy)
        calls = []

        def late(execution_id):
            calls.append(execution_id)
            if len(calls) <= 3:
                contended(execution_id)
            return {"status": "running"}

        adopt = Mock(side_effect=late)
    else:
        adopt = Mock(side_effect=[busy, outcome])
    monkeypatch.setattr(executions, "adopt_claimed_execution", adopt)
    if outcome in ("busy", "locked", "io"):
        with pytest.raises(sqlite3.OperationalError) as caught:
            scheduler_adoption.adopt_with_retry("exec")
        assert caught.value is error
        if outcome == "io":
            assert adopt.call_count == 1
        else:
            assert adopt.call_count > 1
            # The last attempt starts inside the budget; it may then wait one busy timeout.
            assert clock[0] <= 10.0 + grace + 5.0
    elif outcome == "late":
        assert scheduler_adoption.adopt_with_retry("exec") == {"status": "running"}
        assert adopt.call_count == 4
    else:
        assert scheduler_adoption.adopt_with_retry("exec") == outcome
        assert adopt.call_count == 2


def test_exhausted_adoption_past_ack_window_reports_one_failure(tmp_path, monkeypatch):
    """A worker whose adoption retries outlast the ack window and then give up ran nothing:
    the dispatcher must still deliver exactly one failure and close the ledger row as failed."""
    import sys

    from cron import executions, scheduler
    from cron.jobs import claim_job_for_fire, create_job, get_job, use_cron_store
    from gateway.systemd_scope import GatewayChildDispatch

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", home / "cron" / "executions.db")
    monkeypatch.setattr(scheduler, "load_config_readonly", dict)
    monkeypatch.setattr(scheduler, "HANDOFF_ADOPTION_GRACE_SECONDS", 1.0)  # ack window
    delivered = []
    monkeypatch.setattr(scheduler, "_deliver_result", lambda *a, **k: delivered.append(True))
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import sqlite3, sys, time\n"
        "from pathlib import Path\n"
        "import cron.executions as executions\n"
        "import cron.scheduler as scheduler\n"
        "executions.HANDOFF_ADOPTION_GRACE_SECONDS = 2.5  # retry budget outlasts the ack window\n"
        "def busy(_execution_id):\n"
        "    time.sleep(0.5)  # one busy-timeout wait\n"
        "    error = sqlite3.OperationalError('database is locked')\n"
        "    error.sqlite_errorcode = sqlite3.SQLITE_BUSY\n"
        "    raise error\n"
        "executions.adopt_claimed_execution = busy\n"
        "args = sys.argv\n"
        "scheduler._run_external_worker_payload(\n"
        "    Path(args[args.index('--external-worker-file') + 1]),\n"
        "    Path(args[args.index('--ack-file') + 1]))\n",
        encoding="utf-8",
    )

    def dispatch(command, **kwargs):
        flags = command[command.index("--external-worker-file"):]
        return GatewayChildDispatch("degraded", [sys.executable, str(worker), *flags])

    monkeypatch.setattr("gateway.systemd_scope.restart_safe_gateway_child_argv", dispatch)
    with use_cron_store(home):
        job = create_job(prompt="Reply OK", schedule="every 1h", deliver="local")
        claimed = claim_job_for_fire(job["id"], manual=True, return_job=True)
        assert scheduler.run_one_job(claimed)
        row = executions.get_execution(claimed["execution_id"])
        record = get_job(job["id"])
    assert len(delivered) == 1, "an occurrence that never started failed silently"
    assert row["started_at"] is None, "the body must never have run"
    assert row["status"] == "failed", row
    assert "before ownership acknowledgement" in (row["error"] or ""), row
    assert "database is locked" in (record.get("last_error") or ""), record
    assert record.get("fire_claim") is None
