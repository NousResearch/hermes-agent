"""Unit tests for MissionSupervisor circuit breaker and status resolution."""
from __future__ import annotations

import json
import sqlite3
import urllib.error
import urllib.request
import pytest
from pathlib import Path
from hermes_cli.mission_supervisor import (
    MissionSupervisor,
    STATUS_QUEUED,
    STATUS_RUNNING,
    STATUS_WAITING_FOR_APPROVAL,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INFRA_BLOCKED,
)
from hermes_cli import mission_ledger


def test_supervisor_circuit_breaker_on_run_not_found(tmp_path, monkeypatch):
    db_path = tmp_path / "kanban.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE mission_meta (
                mission_id TEXT PRIMARY KEY,
                desired_outcome TEXT,
                source TEXT,
                source_ref TEXT,
                owner TEXT,
                approval_class TEXT,
                risk_level TEXT,
                next_action TEXT,
                blocking_reason TEXT,
                workflow_state TEXT,
                pinned TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO mission_meta (mission_id, workflow_state) VALUES ('M1', 'active')"
        )

    alerts = []
    supervisor = MissionSupervisor(
        gateway_base_url="http://127.0.0.1:9999",
        kanban_db_path=db_path,
        alert_sink=lambda a: alerts.append(a),
    )

    class FakeHTTPError(urllib.error.HTTPError):
        def __init__(self):
            super().__init__("http://127.0.0.1", 404, "Not Found", {}, None)

        def read(self):
            return b'{"error": {"code": "run_not_found", "message": "Run not found: run_bad"}}'

    def fake_urlopen(req, timeout=15):
        raise FakeHTTPError()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # First poll triggers circuit breaker
    res1 = supervisor.poll_run("run_bad", mission_id="M1")
    assert res1.status == STATUS_INFRA_BLOCKED
    assert res1.is_invalid_run_id is True
    assert "run_bad" in supervisor.invalid_run_ids
    assert len(alerts) == 1
    assert alerts[0]["status"] == "INFRA_BLOCKED"

    # Verify DB was transitioned
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT workflow_state, blocking_reason FROM mission_meta WHERE mission_id='M1'").fetchone()
        assert row[0] == "INFRA_BLOCKED"
        assert "run_bad returned 404" in row[1]

    # Second poll immediately stopped by circuit breaker without network call or duplicate alert
    res2 = supervisor.poll_run("run_bad", mission_id="M1")
    assert res2.status == STATUS_INFRA_BLOCKED
    assert "Circuit breaker active" in res2.error
    assert len(alerts) == 1  # No duplicate alert


def test_supervisor_checkpoint_failure_triggers_infra_blocked(tmp_path):
    db_path = tmp_path / "kanban.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE mission_meta (mission_id TEXT PRIMARY KEY, workflow_state TEXT, blocking_reason TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO mission_meta (mission_id, workflow_state) VALUES ('M2', 'active')")

    alerts = []
    supervisor = MissionSupervisor(kanban_db_path=db_path, alert_sink=lambda a: alerts.append(a))
    supervisor.report_checkpoint_failure("M2", "Disk full on shadow store")

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT workflow_state, blocking_reason FROM mission_meta WHERE mission_id='M2'").fetchone()
        assert row[0] == "INFRA_BLOCKED"
        assert "Disk full" in row[1]

    assert len(alerts) == 1
    # Duplicate report suppresses duplicate alert
    supervisor.report_checkpoint_failure("M2", "Disk full on shadow store")
    assert len(alerts) == 1


def test_supervisor_ledger_poll_marks_run_not_found_retryable_and_releases_lease(tmp_path, monkeypatch):
    ledger_path = tmp_path / "approvals.db"
    run_id = mission_ledger.create_mission(
        owner_profile="saint",
        idempotency_key="supervisor-test-1",
        run_id="run_bad",
        path=ledger_path,
    )
    mission_ledger.transition(run_id, "DISPATCHED", path=ledger_path)

    class FakeHTTPError(urllib.error.HTTPError):
        def __init__(self):
            super().__init__("http://127.0.0.1", 404, "Not Found", {}, None)

        def read(self):
            return b'{"error": {"code": "run_not_found", "message": "missing"}}'

    def fake_urlopen(req, timeout=15):
        raise FakeHTTPError()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    supervisor = MissionSupervisor(
        gateway_base_url="http://127.0.0.1:9999",
        kanban_db_path=tmp_path / "kanban.db",
        mission_ledger_path=ledger_path,
        alert_sink=lambda _: None,
    )

    result = supervisor.poll_ledger_run("run_bad", lease_owner="supervisor:test")

    assert result.status == STATUS_INFRA_BLOCKED
    saved = mission_ledger.get_mission("run_bad", path=ledger_path)
    assert saved["state"] == "FAILED_RETRYABLE"
    assert saved["error_code"] == "run_not_found"
    assert saved["lease_token"] is None


def test_supervisor_reclaims_only_expired_nonterminal_leases(tmp_path):
    ledger_path = tmp_path / "approvals.db"
    run_id = mission_ledger.create_mission(
        owner_profile="saint",
        idempotency_key="supervisor-reclaim-1",
        run_id="run_expired",
        path=ledger_path,
    )
    mission_ledger.transition(run_id, "DISPATCHED", path=ledger_path)
    token = mission_ledger.acquire_lease(run_id, "old-owner", ttl_seconds=60, path=ledger_path)
    with sqlite3.connect(ledger_path) as conn:
        conn.execute(
            "UPDATE missions SET lease_expires_at = 0 WHERE run_id = ?",
            (run_id,),
        )
    assert token

    supervisor = MissionSupervisor(
        kanban_db_path=tmp_path / "kanban.db",
        mission_ledger_path=ledger_path,
        alert_sink=lambda _: None,
    )
    recovered = supervisor.reclaim_expired_mission_leases(owner="new-owner")

    assert [row["run_id"] for row in recovered] == [run_id]
    saved = mission_ledger.get_mission(run_id, path=ledger_path)
    assert saved["lease_owner"] == "new-owner"
