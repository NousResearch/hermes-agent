"""Contract tests for the Kanban-to-mission-ledger dispatch seam."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from types import SimpleNamespace

from hermes_cli import kanban_mission_ledger as bridge
from hermes_cli import mission_ledger


def _task():
    return SimpleNamespace(
        id="t_bridge",
        title="bounded dispatch",
        assignee="saint",
        current_run_id=7,
        workspace_kind="scratch",
        model_override=None,
        provider_override=None,
    )


def test_dispatch_ack_and_completion_are_durable(tmp_path, monkeypatch):
    db_path = tmp_path / "approvals.db"
    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(db_path))
    task = _task()

    run_id = bridge.create_before_spawn(task, "default")
    assert bridge.mark_dispatched(run_id)
    leased = mission_ledger.get_mission(run_id, path=db_path)
    assert leased["lease_owner"] == f"kanban-dispatch:{run_id}"
    assert leased["lease_token"]
    assert bridge.acknowledge_worker("default", task.id, task.current_run_id)
    assert bridge.heartbeat_worker("default", task.id, task.current_run_id)
    assert bridge.mark_completed("default", task.id, task.current_run_id, "done")

    mission = mission_ledger.get_mission(run_id, path=db_path)
    assert mission["state"] == "DELIVERED"
    assert mission["evidence_path"].startswith("kanban://")
    assert mission["lease_owner"] is None
    assert mission["lease_token"] is None
    states = [
        row["state"]
        for row in mission_ledger.history(run_id, path=db_path)
        if row["event_type"] in {"created", "transition"}
    ]
    assert states == [
        "CREATED", "DISPATCHED", "ACKED", "RUNNING", "EFFECT", "EVIDENCED", "VERIFIED", "DELIVERED",
    ]


def test_failed_spawn_does_not_ack_or_deliver(tmp_path, monkeypatch):
    db_path = tmp_path / "approvals.db"
    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(db_path))
    task = _task()

    run_id = bridge.create_before_spawn(task, "default")
    assert bridge.mark_dispatched(run_id)
    assert bridge.mark_spawn_failed(run_id, "worker refused")
    assert not bridge.acknowledge_worker("default", task.id, task.current_run_id)
    failed = mission_ledger.get_mission(run_id, path=db_path)
    assert failed["state"] == "FAILED_RETRYABLE"
    assert failed["lease_owner"] is None
    assert failed["lease_token"] is None
    assert not bridge.mark_completed("default", task.id, task.current_run_id, "late result")
    assert mission_ledger.get_mission(run_id, path=db_path)["state"] == "FAILED_RETRYABLE"


def test_gateway_approval_is_durable_without_storing_command_text(tmp_path, monkeypatch):
    db_path = tmp_path / "approvals.db"
    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(db_path))
    task = _task()

    run_id = bridge.create_before_spawn(task, "default")
    bridge.mark_dispatched(run_id)
    assert bridge.acknowledge_worker("default", task.id, task.current_run_id)

    approval_id = bridge.record_gateway_approval(
        "default",
        task.id,
        task.current_run_id,
        {
            "request_id": "request-1",
            "command": "echo super-secret-token",
            "pattern_key": "terminal.exec",
            "pattern_keys": ["terminal.exec"],
        },
        principal="operator",
    )
    assert approval_id
    assert mission_ledger.get_mission(run_id, path=db_path)["state"] == "AWAITING_APPROVAL"
    assert mission_ledger.get_approval(approval_id, path=db_path)["status"] == "PENDING"

    with closing(sqlite3.connect(db_path)) as conn, conn:
        rows = conn.execute("SELECT action, request_hash, payload_hash, source FROM mission_approvals").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "terminal.exec"
    assert rows[0][3] == "gateway"
    assert all("super-secret-token" not in str(row) for row in rows)

    assert bridge.settle_gateway_approval(approval_id, "once", resolved=True, principal="operator")
    assert mission_ledger.get_approval(approval_id, path=db_path)["status"] == "APPROVED"
    assert mission_ledger.get_mission(run_id, path=db_path)["state"] == "RUNNING"
