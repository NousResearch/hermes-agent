"""Regression tests for corrupt status_json handling in RunIdempotencyStore (#174203)."""

import hashlib
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms import api_server_run_idempotency as idempotency
from gateway.platforms.api_server_run_idempotency import RunIdempotencyStore
from tests.gateway.test_api_server_runs import (
    _create_runs_app,
    _make_adapter,
    _use_idempotency_db,
)


def _insert_corrupt_row(
    store: RunIdempotencyStore,
    *,
    scope: str = "s1",
    key: str = "k1",
    fingerprint: str = "fp1",
    run_id: str = "run_corrupt",
    status_json: str = "{bad",
    owner_pid: int = 123,
    owner_started: int = 456,
    now: float | None = None,
) -> None:
    ts = time.time() if now is None else now
    store._conn.execute(
        "INSERT INTO run_idempotency("
        "scope,idempotency_key,fingerprint,run_id,status_json,"
        "owner_pid,owner_started,created_at,updated_at"
        ") VALUES(?,?,?,?,?,?,?,?,?)",
        (scope, key, fingerprint, run_id, status_json, owner_pid, owner_started, ts, ts),
    )
    store._conn.commit()


@pytest.mark.parametrize(
    "bad_json",
    ["{bad", "[]", "null", '"str"', '{"status": []}', '{"status": {"a": 1}}'],
)
def test_corrupt_status_json_does_not_raise_and_preserves_idempotency(tmp_path, bad_json):
    store = RunIdempotencyStore(str(tmp_path / "idem.db"))
    try:
        _insert_corrupt_row(store, status_json=bad_json)

        outcome, record = store.lookup("s1", "k1", "fp1")
        assert outcome == "reused"
        assert record["run_id"] == "run_corrupt"
        assert record["status"] == {"run_id": "run_corrupt", "status": "unknown"}

        conflict_outcome, conflict_record = store.lookup("s1", "k1", "different-fp")
        assert conflict_outcome == "conflict"
        assert conflict_record["run_id"] == "run_corrupt"

        reserve_outcome, reserve_record = store.reserve(
            "s1", "k1", "fp1", "run_duplicate", {"status": "queued"}
        )
        assert reserve_outcome == "reused"
        assert reserve_record["run_id"] == "run_corrupt"
        assert reserve_record["status"] == {"run_id": "run_corrupt", "status": "unknown"}

        found_outcome, found_record = store.find_or_close("s1", "k1")
        assert found_outcome == "found"
        assert found_record["run_id"] == "run_corrupt"
        assert found_record["status"] == {"run_id": "run_corrupt", "status": "unknown"}

        status_record = store.status_for_run("s1", "run_corrupt")
        assert status_record is not None
        assert status_record["status"] == {"run_id": "run_corrupt", "status": "unknown"}
        assert status_record["owner_pid"] == 123
    finally:
        store.close()


@pytest.mark.parametrize("bad_json", ["{bad", "[]", '{"status": []}', '{"status": {"a": 1}}'])
def test_stale_corrupt_status_json_row_is_pruned_after_retention(
    tmp_path, monkeypatch, bad_json
):
    now = [100.0]
    monkeypatch.setattr(idempotency.time, "time", lambda: now[0])
    store = RunIdempotencyStore(str(tmp_path / "idem.db"))
    try:
        _insert_corrupt_row(store, status_json=bad_json, now=now[0])
        now[0] += RunIdempotencyStore.RETENTION_SECONDS + 1
        outcome, record = store.lookup("s1", "k1", "fp1")
        assert outcome == "missing"
        assert record is None
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_json", ["{bad", '{"status": []}', '{"status": {"a": 1}}'])
async def test_corrupt_status_json_http_poll_recovers_dead_owner(tmp_path, bad_json):
    path = tmp_path / "idem.db"
    scope = hashlib.sha256(b"default\0unauthenticated-test-listener").hexdigest()
    store = RunIdempotencyStore(str(path))
    try:
        _insert_corrupt_row(
            store,
            scope=scope,
            key="corrupt-key",
            fingerprint="fp",
            run_id="run_corrupt_http",
            status_json=bad_json,
            owner_pid=999_999_999,
            owner_started=1,
        )
    finally:
        store.close()

    restarted = _make_adapter()
    _use_idempotency_db(restarted, path)
    app = _create_runs_app(restarted)
    try:
        async with TestClient(TestServer(app)) as cli:
            response = await cli.get("/v1/runs/run_corrupt_http")
            body = await response.json()
        assert response.status == 200
        assert body["run_id"] == "run_corrupt_http"
        assert body["status"] == "interrupted"
        assert body["last_event"] == "run.interrupted"
    finally:
        restarted._run_idempotency_store.close()
