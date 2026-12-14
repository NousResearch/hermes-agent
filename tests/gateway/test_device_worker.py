"""The gateway's authenticated device transport owns a tool channel across HTTP requests."""

from __future__ import annotations

import json
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from starlette.testclient import TestClient

from agent import secret_scope
from agent.runtime_scope import bind_profile_scope
from agent.subagents.cluster import transport
from agent.subagents.cluster.client import Link
from agent.subagents.cluster.policy import Peer, capabilities, membership, project_revision
from agent.subagents.cluster.store import grants
from gateway.cluster import routes
from hermes_cli import web_server
from hermes_cli.web_routers import device_worker
from tests.agent.subagents.test_subagent_worktree import _git, _make_repo
from tests.waiting import async_wait_until
from tui_gateway import launch_profile_policy


_BASE = "/api/delegation/devices/worker/"


def _app():
    app = FastAPI()
    devices = APIRouter()
    devices.include_router(device_worker.router)
    app.include_router(devices)
    return app


@asynccontextmanager
async def _listener():
    app = _app()
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        yield client


def _signed(peer, method, path, payload=None):
    body = b"" if payload is None else json.dumps(payload).encode()
    stamp = str(int(time.time()))
    return {"content": body, "headers": {
        "X-Hermes-Origin": "east", "X-Hermes-Time": stamp,
        "X-Hermes-Signature": peer.sign("east", "west", method, path, stamp, body),
    }}


@pytest.mark.asyncio
async def test_worker_requires_gateway_owner_and_an_explicit_profile():
    signed = _signed(Peer("east", "", True, "auto", secrets.token_bytes(32)), "POST", "capacity", {})
    async with _listener() as client:
        url = _BASE + "capacity"
        assert (await client.post(url + "?profile=default", **signed)).status_code == 401
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        for query in ("", "?profile=", "?profile=default&profile=other"):
            assert (await client.post(url + query, **signed)).status_code == 400


@pytest.fixture
def receiver(tmp_path, monkeypatch, request):
    root, repo = tmp_path / "receiver", _make_repo(tmp_path)
    home = root if getattr(request, "param", "lab") == "default" else root / "profiles" / "lab"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    revision = project_revision(repo)
    assert revision
    with bind_profile_scope(home):
        with grants(create=True) as db:
            db.execute("""INSERT INTO requests
                (id,direction,status,name,peer,project,root,revision,terminal,connection_id,fingerprint,material)
                VALUES ('link','incoming','linked','west','east','example',?,?,0,'','',?)""",
                (str(repo), revision, secrets.token_bytes(32)))
        cluster = membership(incoming=True)
        assert cluster is not None and membership() is None
    return home, repo, cluster.peers["east"], capabilities(cluster, "example", revision)


@pytest.mark.parametrize("receiver", ["default"], indirect=True)
def test_saved_link_reaches_default_profile_without_api_server(receiver, monkeypatch):
    _, _, peer, data = receiver
    link = Link("east", replace(peer, name="west", accept=False))
    job = "jobs/" + secrets.token_hex(16)
    credentials = {web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN}
    monkeypatch.setattr(transport, "_target", lambda *_: ("http://127.0.0.1", credentials))

    def forward(request: httpx.Request) -> httpx.Response:
        response = gateway.request(request.method, str(request.url), content=request.content,
                                   headers=dict(request.headers), follow_redirects=False)
        return httpx.Response(response.status_code, headers=dict(response.headers), content=response.content)

    with TestClient(_app()) as gateway, httpx.Client(transport=httpx.MockTransport(forward)) as client:
        assert link.request(client, "capacity", data)["slots"] == 1
        assert link.request(client, job + "/stop", {}) == {"status": "cancelled"}
        assert link.request(client, job, data)["status"] == "refused"
        credentials.clear()
        with pytest.raises(ValueError, match="offline"):
            link.request(client, "capacity", data)


async def _request(client, peer, path, data=None, *, expected=200):
    method = "GET" if data is None else "POST"
    signed = _signed(peer, method, path, data)
    response = await client.request(method, _BASE + path + "?profile=lab", **signed)
    assert response.status_code == expected, response.text
    signature = signed["headers"]["X-Hermes-Signature"]
    assert response.headers["X-Hermes-Signature"] == peer.sign("west", "east", "reply", path, signature, response.content)
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


@pytest.mark.asyncio
async def test_worker_cannot_reserve_a_job_outside_the_listener_lifetime(receiver):
    home, _, peer, data = receiver
    app = _app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        job = "jobs/" + secrets.token_hex(16)
        response = await client.post(_BASE + job + "?profile=lab", **_signed(peer, "POST", job, data))
        assert response.status_code == 503
        assert not (home / "runs_idempotency.db").exists()


@pytest.mark.asyncio
async def test_saved_worker_owns_checkout_and_durable_receipts_across_gateway_lifetimes(receiver):
    home, repo, peer, data = receiver
    job = "jobs/" + secrets.token_hex(16)
    other = "jobs/" + secrets.token_hex(16)
    async with _listener() as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        assert (await _request(client, peer, "capacity", data))["slots"] == 1
        assert (await _request(client, peer, job, data, expected=202))["status"] == "running"

        async def cwd():
            return (await _request(client, peer, job)).get("cwd")

        checkout = await async_wait_until(cwd, timeout=10)
        assert isinstance(checkout, str) and checkout.startswith(str(home / "cluster-worktrees"))
        assert (await _request(client, peer, other, data, expected=429))["status"] == "refused"
        assert (await _request(client, peer, job + "/heartbeat", {"tick": 1}))["status"] == "running"
        call = {"seq": 1, "name": "write_file", "args": {"path": "note", "content": "worker"}}
        reply = await _request(client, peer, job + "/call", call)
        assert reply["status"] == "ok" and await _request(client, peer, job + "/call", call) == reply
        assert (await _request(client, peer, job + "/finish", {}, expected=202))["status"] == "closing"

        async def finished():
            receipt = await _request(client, peer, job)
            return receipt if receipt["status"] == "completed" else None

        done = await async_wait_until(finished, timeout=10)
        assert isinstance(done, dict)
        assert _git(["show", done["workspace"]["archive"] + ":note"], repo).stdout == "worker"
        assert (await _request(client, peer, other, data, expected=202))["status"] == "running"
    assert (home / "runs_idempotency.db").is_file()
    assert not (home.parent.parent / "runs_idempotency.db").exists()
    async with _listener() as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        assert await _request(client, peer, job, data) == done
        assert (await _request(client, peer, other))["status"] == "cancelled"


@pytest.mark.asyncio
async def test_only_signed_canonical_operations_reach_the_profile_store(receiver):
    home, _, peer, data = receiver
    job = "jobs/" + secrets.token_hex(16)
    async with _listener() as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        url = _BASE + "capacity?profile=lab"
        signed = _signed(peer, "POST", "capacity", data)
        assert (await client.post(url, content=signed["content"])).status_code == 404
        assert (await client.post(url, content=signed["content"], headers={"X-Hermes-Origin": "east"})).status_code == 403
        assert (await client.post(url, headers=signed["headers"], content=b"{}")).status_code == 403
        assert (await client.post(_BASE + "capacity?profile=default", **signed)).status_code == 404
        assert (await client.post(url, content=b"x" * 262145)).status_code == 400
        for method, path in (("GET", "capacity"), ("GET", job + "/stop"), ("POST", "jobs/invalid"),
                             ("POST", job + "/call/extra"), ("POST", job + "/unknown"), ("DELETE", job)):
            request = _signed(peer, method, path, {} if method == "POST" else None)
            response = await client.request(method, _BASE + path + "?profile=lab", **request)
            assert response.status_code in (404, 405)
            assert "X-Hermes-Signature" not in response.headers
        encoded = _BASE + job.replace("/", "%2F") + "/stop?profile=lab"
        assert (await client.post(encoded, **_signed(peer, "POST", job + "/stop", {}))).status_code == 404
        assert not (home / "runs_idempotency.db").exists()


@pytest.mark.asyncio
async def test_link_revoked_during_git_probe_cannot_open_a_worker(receiver, monkeypatch):
    home, _, peer, data = receiver
    job = "jobs/" + secrets.token_hex(16)

    def revoke(root):
        revision = project_revision(root)
        with grants() as db:
            db.execute("UPDATE requests SET direction='outgoing'")
        return revision

    monkeypatch.setattr(routes, "project_revision", revoke)
    async with _listener() as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        response = await client.post(_BASE + job + "?profile=lab", **_signed(peer, "POST", job, data))
        assert response.status_code == 404 and "X-Hermes-Signature" not in response.headers
        with bind_profile_scope(home), grants() as db:
            db.execute("UPDATE requests SET direction='incoming'")
        assert await _request(client, peer, job, expected=404) == {"status": "unknown"}


@pytest.mark.asyncio
async def test_saved_and_manual_transports_never_accept_the_other_grant(receiver):
    home, repo, peer, data = receiver
    signed = _signed(peer, "POST", "capacity", data)
    manual = routes.ClusterRoutes(adapter=object())
    with bind_profile_scope(home), pytest.raises(routes.Rejected) as rejected:
        await manual.dispatch("POST", "capacity", signed["headers"], signed["content"])
    assert rejected.value.status == 404
    with bind_profile_scope(home), grants() as db:
        db.execute("DELETE FROM requests")
        db.execute("""INSERT INTO grants (peer,name,project,root,terminal,url,linked,material)
                   VALUES ('east','west','example',?,0,'',1,?)""", (str(repo), peer.key))
    async with _listener() as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        response = await client.post(_BASE + "capacity?profile=lab", **signed)
        assert response.status_code == 404 and "X-Hermes-Signature" not in response.headers
        assert not (home / "runs_idempotency.db").exists()