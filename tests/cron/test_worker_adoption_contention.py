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
