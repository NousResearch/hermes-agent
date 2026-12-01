"""CANARY-1104 Test E: Restart recovery and run persistence across isolated process boundaries."""
import os
import time
import pytest
from types import SimpleNamespace
from gateway.platforms.api_server_run_idempotency import RunIdempotencyStore
from gateway.platforms import api_server_runs


def test_run_persistence_and_restart_recovery(tmp_path):
    db_file = tmp_path / "idempotency.db"
    store1 = RunIdempotencyStore(db_path=db_file)

    scope = "test-scope-1"
    run_id = "run_canary_restart_test_1"
    initial_status = {
        "object": "hermes.run",
        "run_id": run_id,
        "status": "running",
        "created_at": time.time(),
        "updated_at": time.time(),
    }

    # 1. Accepted run persists durable record before ID return
    store1.reserve(
        scope,
        "key-1",
        "fingerprint-1",
        run_id,
        initial_status,
        owner_pid=9999999,  # Deliberately non-existent dead PID to simulate restarted gateway
        owner_started=1,
    )
    store1.close()

    # 2. Simulate fresh gateway instance after restart
    store2 = RunIdempotencyStore(db_path=db_file)
    rec = store2.status_for_run(scope, run_id)
    assert rec is not None
    assert rec["status"]["run_id"] == run_id

    # 3. Simulate adapter loading durable status with dead owner
    adapter = SimpleNamespace(
        gateway_runner=None,
        _run_statuses={},
        _run_idempotency_ids=set(),
        _run_owners={},
        _run_idempotency_store=store2,
        _run_idempotency_scope=lambda req: scope,
        _stopping_run_ids=set(),
    )
    request = SimpleNamespace(headers={}, match_info={"run_id": run_id})

    status = api_server_runs._durable_run_status(adapter, request, run_id)
    assert status is not None
    # Requirement: recover or explicitly fail orphaned tasks after process restart
    assert status["status"] == "interrupted"
    assert "restarted" in status["error"]
    assert status["last_event"] == "run.interrupted"

    # 4. Status survives in store as interrupted
    rec2 = store2.status_for_run(scope, run_id)
    assert rec2["status"]["status"] == "interrupted"
    store2.close()
