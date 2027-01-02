"""HTTP run owners can acknowledge an exact unknown API admission after restart."""
import asyncio
import json
from contextlib import suppress
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.session import SessionStore
from gateway.session_authority import admission_row, initialize_session_authority
from gateway.session_api import restore_api_session


_OWNER = ContextVar("test_api_unknown_owner", default="owner")
_API_KEYS = {"owner": "checkpoint-two-api-key", "other": "other-valid-api-key"}
_AUTH_HEADERS = {"Authorization": f"Bearer {_API_KEYS['owner']}", "X-Test-Owner": "owner"}
_OTHER_AUTH_HEADERS = {
    "Authorization": f"Bearer {_API_KEYS['other']}", "X-Test-Owner": "other"
}


def _runs_client(adapter):
    @web.middleware
    async def select_owner(request, handler):
        token = _OWNER.set(request.headers.get("X-Test-Owner", "owner"))
        try:
            return await handler(request)
        finally:
            _OWNER.reset(token)

    adapter._expected_api_key = lambda: _API_KEYS[_OWNER.get()]
    app = web.Application(middlewares=[select_owner])
    for method, path, handler in adapter._http_route_table():
        if path.startswith("/v1/runs"):
            app.router.add_route(method, path, handler)
    return TestClient(TestServer(app))


def _adapter(runner, db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter._session_db = db
    return adapter


async def _restarted_api_runs(tmp_path, monkeypatch, *, idempotent=True):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    executed = []

    async def answer(event):
        from gateway.session_results import execution_result

        executed.append(event.text)
        result = {"final_response": "ACK_" + event.text, "messages": []}
        execution_result.get()["result"] = result
        return result["final_response"]

    from persistence_assembly import open_persistence, profile_scope
    runner = SimpleNamespace(
        session_store=store,
        _draining=False,
        _handle_message=answer,
        persistence=open_persistence(profile_scope(home=tmp_path)),
    )
    db = runner.persistence
    first = await initialize_session_authority(
        runner, profile_id="default", instance_id="api-owner-1"
    )
    adapter = _adapter(runner, db)
    runner._adapter_for_source = lambda source: adapter

    # Exercise the public admission handler so run ownership and the canonical
    # principal/request-id binding are the same ones the resolution route sees.
    first._schedule = lambda ref: None
    client = _runs_client(adapter)
    await client.start_server()
    tasks = []
    try:
        admitted = []
        inputs = (("run-a", "HEAD"), ("run-b", "FOLLOWER")) if idempotent else (
            ("run-a", "SAME BODY"), ("run-b", "SAME BODY"))
        for run_id, text in inputs:
            headers = dict(_AUTH_HEADERS)
            if idempotent:
                headers["Idempotency-Key"] = run_id
            response = await client.post(
                "/v1/runs",
                json={"input": text, "session_id": "api-session"},
                headers=headers,
            )
            assert response.status == 202, await response.text()
            admitted.append(await response.json())
        assert admitted[0]["run_id"] != admitted[1]["run_id"]
        tasks = list(adapter._active_run_tasks.values())
        await asyncio.sleep(0)

        rows = [admission_row(row) for row in db.admissions.list(session_id="api-session")]
        head = db.admissions.claim(epoch=first.epoch, session_id="api-session")
        assert head.admission_id == rows[0]["admission_id"]

        restarted = await initialize_session_authority(
            runner, profile_id="default", instance_id="api-owner-2"
        )
        restore_api_session(restarted, "api-session")
        rows = [admission_row(row) for row in db.admissions.list(session_id="api-session")]
        assert [row["status"] for row in rows] == ["unknown", "queued"]
        await client.close()

        # A process restart constructs a new API adapter.  Keeping the original
        # adapter here would preserve _run_owners and conceal the recovery gap.
        fresh = _adapter(runner, db)
        runner._adapter_for_source = lambda source: fresh
        client = _runs_client(fresh)
        await client.start_server()
        return client, (adapter, fresh), store, restarted, rows[0], rows[1], executed, tasks
    except Exception:
        await client.close()
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        runner.persistence.close()
        store.close_all_db_handles()
        raise


async def _close_fixture(client, adapters, store, tasks):
    for task in tasks:
        task.cancel()
    for task in tasks:
        with suppress(asyncio.CancelledError):
            await task
    await client.close()
    for adapter in adapters:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
    adapters[-1].gateway_runner.persistence.close()
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_http_resolve_unknown_releases_follower_once_without_replaying_head(
    tmp_path, monkeypatch
):
    client, adapters, store, owner, unknown, follower, executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch)
    )
    try:
        body = {
            "admission_id": unknown["admission_id"],
            "execution_generation": unknown["generation"],
        }
        path = "/v1/runs/" + unknown["request_id"] + "/resolve-unknown"
        unauthenticated = await client.post(path, json=body)
        assert unauthenticated.status == 401
        assert (await unauthenticated.json())["error"]["code"] == "gateway_auth_failed"

        capabilities = json.loads((await adapters[-1]._handle_capabilities(
            SimpleNamespace(headers=_AUTH_HEADERS, remote="127.0.0.1"))).text)
        assert capabilities["features"]["run_unknown_resolution"] is True
        assert capabilities["endpoints"]["run_unknown_resolution"]["path"] == "/v1/runs/{run_id}/resolve-unknown"

        response = await client.post(path, json=body, headers=_AUTH_HEADERS)
        assert response.status == 200, await response.text()
        result = await response.json()
        assert result["run_id"] == unknown["request_id"]
        assert result["admission_id"] == unknown["admission_id"]
        assert result["status"] == "terminal" and result["outcome"] == "interrupted"

        await owner.sessions["api-session"].task
        assert executed == ["FOLLOWER"]
        statuses = {
            row.admission_id: (row.status, row.outcome)
            for row in owner.persistence.admissions.list(session_id="api-session", pending_only=False)
        }
        assert statuses[unknown["admission_id"]] == ("terminal", "interrupted")
        assert statuses[follower["admission_id"]] == ("terminal", "completed")

        # A lost-ack retry of the exact resolution replays its committed receipt; nothing runs twice.
        again = await client.post(path, json=body, headers=_AUTH_HEADERS)
        assert again.status == 200, await again.text()
        assert await again.json() == result
        await owner.sessions["api-session"].task
        assert executed == ["FOLLOWER"]
        stale = await client.post(path, json=body | {"execution_generation": unknown["generation"] + 1},
                                  headers=_AUTH_HEADERS)
        assert stale.status == 409 and (await stale.json())["error"]["code"] == "stale_generation"
    finally:
        await _close_fixture(client, adapters, store, tasks)


@pytest.mark.asyncio
async def test_http_resolve_unknown_refuses_stale_or_foreign_admission(
    tmp_path, monkeypatch
):
    client, adapters, store, owner, unknown, follower, executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch)
    )
    try:
        run_path = "/v1/runs/" + unknown["request_id"] + "/resolve-unknown"
        stop = await client.post(
            "/v1/runs/" + unknown["request_id"] + "/stop",
            headers=_AUTH_HEADERS,
        )
        assert stop.status == 409
        assert (await stop.json())["error"]["code"] == "unknown_execution"
        attempts = (
            ({
                "admission_id": unknown["admission_id"],
                "execution_generation": unknown["generation"] + 1,
            }, "stale_generation"),
            ({
                "admission_id": follower["admission_id"],
                "execution_generation": unknown["generation"],
            }, "not_found"),
            ({
                "admission_id": unknown["admission_id"],
                "execution_generation": False,
            }, "stale_generation"),
            ({
                "admission_id": unknown["admission_id"],
                "execution_generation": unknown["generation"],
                "extra": True,
            }, "invalid_params"),
            ([unknown["admission_id"], unknown["generation"]], "invalid_params"),
        )
        for body, code in attempts:
            response = await client.post(run_path, json=body, headers=_AUTH_HEADERS)
            assert response.status == (400 if code == "invalid_params" else 409)
            assert (await response.json())["error"]["code"] == code

        # A refused resolution must not release the FIFO: let any drain it scheduled run to the end
        # (the restored drain parks on the unknown head) before reading what it left behind.
        drain = owner.sessions["api-session"].task
        if drain is not None:
            await asyncio.wait_for(drain, 10)
        rows = {
            row.admission_id: row.status
            for row in owner.persistence.admissions.list(session_id="api-session")
        }
        assert rows == {
            unknown["admission_id"]: "unknown",
            follower["admission_id"]: "queued",
        }
        assert executed == []
    finally:
        await _close_fixture(client, adapters, store, tasks)


@pytest.mark.asyncio
async def test_fresh_adapter_recovers_non_idempotent_owner_but_refuses_other_credential(
    tmp_path, monkeypatch
):
    client, adapters, store, _owner, unknown, _follower, _executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch, idempotent=False)
    )
    try:
        path = "/v1/runs/" + unknown["request_id"] + "/resolve-unknown"
        body = {
            "admission_id": unknown["admission_id"],
            "execution_generation": unknown["generation"],
        }

        foreign = await client.post(path, json=body, headers=_OTHER_AUTH_HEADERS)
        assert foreign.status == 404
        assert (await foreign.json())["error"]["code"] == "run_not_found"

        response = await client.post(path, json=body, headers=_AUTH_HEADERS)
        assert response.status == 200, await response.text()
        assert (await response.json())["outcome"] == "interrupted"
    finally:
        await _close_fixture(client, adapters, store, tasks)


@pytest.mark.asyncio
async def test_http_poll_reports_unknown_head_as_non_terminal_until_resolved(
    tmp_path, monkeypatch
):
    """The documented discovery path: a client polls GET /v1/runs/{id}, learns the head is
    unknown (not finished), reads admission_id/execution_generation from that body and
    resolves it. ``interrupted`` is in TERMINAL_STATUSES and documented as terminal, so a
    poller cannot tell a paused head from a finished run if the projection reuses it."""
    from gateway.platforms.api_server_run_idempotency import TERMINAL_STATUSES

    client, adapters, store, owner, unknown, _follower, executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch)
    )
    try:
        path = "/v1/runs/" + unknown["request_id"]
        polled = await client.get(path, headers=_AUTH_HEADERS)
        assert polled.status == 200, await polled.text()
        body = await polled.json()
        print("POLL_BEFORE_RESOLVE", json.dumps({k: body.get(k) for k in (
            "status", "admission_id", "execution_generation")}, sort_keys=True))
        assert body["status"] not in TERMINAL_STATUSES, body
        assert body["status"] == "unknown", body
        assert body["admission_id"] == unknown["admission_id"]
        assert body["execution_generation"] == unknown["generation"]

        resolved = await client.post(path + "/resolve-unknown", headers=_AUTH_HEADERS, json={
            "admission_id": body["admission_id"],
            "execution_generation": body["execution_generation"],
        })
        assert resolved.status == 200, await resolved.text()
        await owner.sessions["api-session"].task
        assert executed == ["FOLLOWER"]

        after = await (await client.get(path, headers=_AUTH_HEADERS)).json()
        print("POLL_AFTER_RESOLVE", json.dumps({"status": after.get("status")}))
        assert after["status"] in TERMINAL_STATUSES, after
    finally:
        await _close_fixture(client, adapters, store, tasks)


def _assert_storage_unavailable(response, body):
    assert response.status == 503, body
    assert response.content_type == "application/json", response.content_type
    assert body["error"]["code"] == "storage_unavailable", body
    assert response.headers.get("Retry-After") == "1", response.headers


@pytest.mark.asyncio
async def test_http_resolve_unknown_store_contention_returns_503_and_retries(
    tmp_path, monkeypatch
):
    from persistence import StoreContention

    client, adapters, store, owner, unknown, _follower, executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch)
    )
    try:
        path = "/v1/runs/" + unknown["request_id"] + "/resolve-unknown"
        body = {
            "admission_id": unknown["admission_id"],
            "execution_generation": unknown["generation"],
        }
        real_resolve = owner.resolve_unknown

        async def fail_once(*args, **kwargs):
            owner.resolve_unknown = real_resolve
            raise StoreContention("database is locked")

        owner.resolve_unknown = fail_once
        refused = await client.post(path, json=body, headers=_AUTH_HEADERS)
        _assert_storage_unavailable(refused, await refused.json())

        retried = await client.post(path, json=body, headers=_AUTH_HEADERS)
        assert retried.status == 200, await retried.text()
        assert (await retried.json())["outcome"] == "interrupted"
        await owner.sessions["api-session"].task
        assert executed == ["FOLLOWER"]
    finally:
        await _close_fixture(client, adapters, store, tasks)


@pytest.mark.asyncio
async def test_http_resolve_unknown_locked_db_matches_run_creation_503(
    tmp_path, monkeypatch
):
    import sqlite3

    from tests.fixtures.storage_holder import raw_holder

    client, adapters, store, owner, unknown, _follower, _executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch)
    )
    monkeypatch.setattr(raw_holder(owner.persistence), "_WRITE_PATIENCE_S", 0.2)
    holder = sqlite3.connect(tmp_path / "state.db", isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        path = "/v1/runs/" + unknown["request_id"] + "/resolve-unknown"
        body = {
            "admission_id": unknown["admission_id"],
            "execution_generation": unknown["generation"],
        }
        resolve_resp = await client.post(path, json=body, headers=_AUTH_HEADERS)
        create_resp = await client.post(
            "/v1/runs",
            json={"input": "LOCKED", "session_id": "api-session"},
            headers={**_AUTH_HEADERS, "Idempotency-Key": "locked-compare"},
        )
        _assert_storage_unavailable(resolve_resp, await resolve_resp.json())
        _assert_storage_unavailable(create_resp, await create_resp.json())

        holder.execute("ROLLBACK")
        retried = await client.post(path, json=body, headers=_AUTH_HEADERS)
        assert retried.status == 200, await retried.text()
        assert (await retried.json())["outcome"] == "interrupted"
    finally:
        holder.close()
        await _close_fixture(client, adapters, store, tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    ["contention", "sqlite"],
    ids=["StoreContention", "OperationalError"],
)
async def test_run_controls_map_store_failures_to_503_storage_unavailable(
    tmp_path, monkeypatch, exc
):
    import sqlite3

    from persistence import StoreContention

    error = (
        StoreContention("database is locked")
        if exc == "contention"
        else sqlite3.OperationalError("database is locked")
    )
    client, adapters, store, _owner, unknown, _follower, _executed, tasks = (
        await _restarted_api_runs(tmp_path, monkeypatch)
    )
    try:
        base = "/v1/runs/" + unknown["request_id"]

        async def _boom(*_args, **_kwargs):
            raise error

        def _sync_boom(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(
            "gateway.platforms.api_server_runs.cancel_queued_run", _boom
        )
        cancel_resp = await client.post(base + "/cancel", headers=_AUTH_HEADERS)
        _assert_storage_unavailable(cancel_resp, await cancel_resp.json())

        monkeypatch.setattr(
            "gateway.platforms.api_server_authority_runs.stop_run", _boom
        )
        stop_resp = await client.post(base + "/stop", headers=_AUTH_HEADERS)
        _assert_storage_unavailable(stop_resp, await stop_resp.json())

        monkeypatch.setattr(
            "gateway.platforms.api_server_authority_runs.respond_run", _boom
        )
        approval_resp = await client.post(
            base + "/approval",
            json={
                "request_id": "req-1",
                "execution_generation": unknown["generation"],
                "choice": "once",
            },
            headers=_AUTH_HEADERS,
        )
        _assert_storage_unavailable(approval_resp, await approval_resp.json())

        clarify_resp = await client.post(
            base + "/clarify",
            json={
                "request_id": "req-2",
                "execution_generation": unknown["generation"],
                "answer": "yes",
            },
            headers=_AUTH_HEADERS,
        )
        _assert_storage_unavailable(clarify_resp, await clarify_resp.json())

        monkeypatch.setattr(adapters[-1], "_durable_run_status", _sync_boom)
        get_resp = await client.get(base, headers=_AUTH_HEADERS)
        _assert_storage_unavailable(get_resp, await get_resp.json())
    finally:
        await _close_fixture(client, adapters, store, tasks)
