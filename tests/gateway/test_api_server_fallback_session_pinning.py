"""A fallback serves one API turn without changing the session model (#178431)."""

import json
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestClient, TestServer

from gateway.run_turn_prepare import GatewayTurnPrepareMixin
from gateway.session_api_turn import api_execution, prepare_api_runtime
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import Error, FakeLLMServer
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon
from tests.gateway.test_api_server import _create_app, _make_routing_adapter
from tests.loopback_ports import listen_port


@pytest.fixture(scope="module")
def backup_llm():
    # Keep endpoints alive for the lifetime of the shared provider clients.
    with FakeLLMServer() as server:
        yield server


@pytest.fixture(scope="module")
def route_llm():
    with FakeLLMServer() as server:
        yield server


@pytest.fixture
def fallback_home(hermes_home, fake_llm, backup_llm, monkeypatch):
    # The gateway caches its launch home, but each case gets a fresh profile.
    monkeypatch.setattr("gateway.run._hermes_home", hermes_home.path)
    backup_llm.reset()
    hermes_home.write_config({
        "agent": {"offline_wait_minutes": 0, "auto_recovery_cycles": 0},
        "auxiliary": {"title_generation": {"enabled": False}},
        "model": {"provider": "custom", "default": "deepseek-flash",
                  "base_url": fake_llm.base_url},
        "fallback_providers": [{"provider": "custom", "model": "backup-chat",
                                "base_url": backup_llm.base_url, "api_key": "sk-local-backup"}],
    })
    return hermes_home


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_login", [False, True], ids=["mid-turn-402", "before-agent"])
async def test_standalone_chat_retries_the_primary_after_a_fallback(fake_llm, backup_llm, fallback_home, missing_login):
    """Exercise real HTTP, resolution, accounting and resumption without a gateway runner."""
    if missing_login:
        fallback_home.write_config({"model": {"provider": "deepseek"}})
    else:
        fake_llm.push(Error(402, "insufficient balance"))
    adapter = _make_routing_adapter({})
    async with _session_client(adapter) as client:
        created = await client.post("/api/sessions", json={"id": "recover"})
        assert created.status == 201
        url = "/api/sessions/recover/chat"
        first = await client.post(url, json={"message": "first"})
        assert first.status == 200
        row = await adapter._ensure_store().aio.sessions.get("recover")
        assert row.model == "backup-chat"
        assert any(request["body"].get("model") == "backup-chat" for request in backup_llm.requests)
        if missing_login:
            fallback_home.write_env({"DEEPSEEK_API_KEY": "sk-local-primary"}, export=True)
        else:
            # An unpinned session follows a profile edit made during recovery.
            fallback_home.write_config({"model": {"default": "new-primary"}})
        before = len(fake_llm.main_requests())
        second = await client.post(url, json={"message": "second"})
        assert second.status == 200
        assert len(fake_llm.main_requests()) > before
        assert fake_llm.main_requests()[-1]["model"] == ("deepseek-flash" if missing_login else "new-primary")
        assert row.model_config["gateway_runtime"]["fallback_active"] is True


@asynccontextmanager
async def _session_client(adapter):
    app = _create_app(adapter)
    app.router.add_post("/api/sessions", adapter._handle_create_session)
    app.router.add_post("/api/sessions/{session_id}/fork", adapter._handle_fork_session)
    try:
        async with TestClient(TestServer(app)) as client:
            yield client
    finally:
        adapter._close_cached_session_dbs()


@asynccontextmanager
async def _gateway_client(home, user, primary):
    root = Path(__file__).resolve().parents[2]
    port, key = listen_port(), secrets.token_hex(32)
    home.write_config({"gateway": {"multiplex_profiles": False, "platforms": {
        "api_server": {"enabled": True, "host": "127.0.0.1", "port": port}}}, "terminal": {"cwd": str(home)}})
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=primary.base_url,
               API_SERVER_KEY=key, API_SERVER_PORT=str(port), API_SERVER_ENABLED="true")
    with daemon(root, home.path, env, barrier=False):
        async with ClientSession(f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {key}"}) as client:
            yield client


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway", [False, True], ids=["standalone", "gateway"])
async def test_chat_body_model_survives_later_fallback_and_fork(fake_llm, backup_llm, fallback_home, tmp_path, gateway):
    server = _gateway_client(fallback_home, tmp_path, fake_llm) if gateway else _session_client(_make_routing_adapter({}))
    async with server as client:
        url = "/api/sessions/parent/chat"
        assert (await client.post("/api/sessions", json={"id": "parent", "title": "Test"})).status == 201
        first = await client.post(url, json={"message": "first", "model": "chosen-model"})
        assert first.status == 200
        assert (await client.post(url, json={"message": "second"})).status == 200
        assert [r["model"] for r in fake_llm.main_requests()] == ["chosen-model"] * 2
        fake_llm.push(Error(402, "insufficient balance"))
        assert (await client.post(url, json={"message": "third"})).status == 200
        assert [r["model"] for r in backup_llm.main_requests()] == ["backup-chat"]
        if not gateway:
            assert (await client.post(url, json={"message": "fourth"})).status == 200
            assert [r["model"] for r in fake_llm.main_requests()] == ["chosen-model"] * 4
        # A fresh child has no live agent holding the parent's 402 cooldown.
        assert (await client.post("/api/sessions/parent/fork", json={"id": "child"})).status == 201
        before = len(fake_llm.main_requests())
        assert (await client.post("/api/sessions/child/chat", json={"message": "continue"})).status == 200
        assert [r["model"] for r in fake_llm.main_requests()[before:]] == ["chosen-model"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["fresh-parent", "parent-402", "stream-body-402"])
async def test_fork_keeps_route_alias_after_first_accounted_turn(
    fake_llm, route_llm, backup_llm, fallback_home, scenario,
):
    route_llm.reset()
    route = {"model": "route-model", "base_url": route_llm.base_url, "api_key": "sk-local-route"}
    adapter = _make_routing_adapter({"fast-alias": route})
    async with _session_client(adapter) as client:
        stream = scenario == "stream-body-402"
        create = await client.post("/api/sessions", json={"id": "parent", "model": None if stream else "fast-alias"})
        assert create.status == 201
        sessions = adapter._ensure_store().aio.sessions
        if scenario != "fresh-parent":
            route_llm.push(Error(402, "insufficient balance"))
            path = "/api/sessions/parent/chat" + ("/stream" if stream else "")
            body = {"message": "start", "model": "fast-alias"} if stream else {"message": "start"}
            async with client.post(path, json=body) as response:
                assert response.status == 200
                await response.read()
            assert (await sessions.get("parent")).model == "backup-chat"
        fork = await client.post("/api/sessions/parent/fork", json={"id": "child"})
        assert fork.status == 201
        child = await sessions.get("child")
        assert child.model == "fast-alias"
        assert child.model_config["_branched_from"] == "parent"
        assert not {"gateway_runtime", "_context_route", "_usage_anchor"}.intersection(child.model_config)
        saved = json.dumps(child.model_config)
        assert route["api_key"] not in saved and route["base_url"] not in saved

        route_llm.reset()
        backup_llm.reset()
        for turn in (1, 2):
            chat = await client.post("/api/sessions/child/chat", json={"message": f"turn {turn}"})
            assert chat.status == 200
            assert [r["model"] for r in route_llm.main_requests()] == ["route-model"] * turn
            assert not fake_llm.main_requests()
            assert not backup_llm.main_requests()
            child = await sessions.get("child")
            assert child.model == "route-model"
            lock = child.model_config["browser_model_lock"]
            assert lock["model"] == "fast-alias"
            assert lock["route_source"] == "model_routes"
            assert lock["confirmed"] is False


PRIMARY = {"model": "deepseek-v4.1-flash", "provider": "custom", "requested_provider": "opencode-go",
           "base_url": "https://opencode.ai/zen/go/v1", "api_mode": "chat_completions"}
ROUTE = {"model": "route/model", "provider": "openrouter", "api_key": "sk-local-route"}


@pytest.fixture
def api_adapter(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    adapter = _make_routing_adapter({"fast-alias": ROUTE})
    adapter._home_stores[str(get_hermes_home())] = db
    try:
        yield adapter, db
    finally:
        db.close()


def _request(session_id="parent", **body):
    return SimpleNamespace(match_info={"session_id": session_id}, headers={}, json=AsyncMock(return_value=body))


async def _after_fallback(adapter, db, *, model=None, slash_model=None):
    response = await adapter._handle_create_session(_request(id="parent", model=model))
    assert response.status == 201
    if slash_model:
        db.sessions.update_model("parent", slash_model, provider="anthropic")
    agent = SimpleNamespace(model="deepseek-flash", provider="deepseek", _fallback_activated=True,
                            _provider_fallback_active=True, _primary_runtime=PRIMARY)
    GatewayTurnPrepareMixin._sync_session_model_from_agent(SimpleNamespace(persistence=db), "parent", agent)
    row = db.sessions.get("parent")
    assert row.model == "deepseek-flash"
    assert row.model_config["gateway_runtime"]["fallback_active"] is True
    return await _next_turn(adapter)


async def _next_turn(adapter):
    ctx, error = await adapter._prepare_session_chat(_request(message="continue"))
    assert error is None
    return ctx["run_kwargs"]


@pytest.mark.asyncio
async def test_gateway_chat_and_fork_return_to_the_configured_primary(api_adapter):
    adapter, db = api_adapter
    settings = await _after_fallback(adapter, db)
    token = api_execution.set({"adapter": adapter, "settings": settings})
    try:
        primary = dict(PRIMARY)
        model, runtime = prepare_api_runtime(primary.pop("model"), primary)
    finally:
        api_execution.reset(token)
    assert model == PRIMARY["model"]
    assert runtime["base_url"] == PRIMARY["base_url"]
    response = await adapter._handle_fork_session(_request(id="child"))
    assert response.status == 201
    child = db.sessions.get("child")
    assert child.model is None
    assert "browser_model_lock" not in child.model_config


@pytest.mark.asyncio
async def test_fork_preserves_confirmed_lock_when_alias_is_unavailable(api_adapter):
    adapter, _ = api_adapter
    created = await adapter._handle_create_session(_request(id="parent", model="fast-alias", require_model_lock=True))
    assert created.status == 201
    adapter._model_routes.clear()
    assert (await adapter._handle_fork_session(_request(id="child"))).status == 201
    ctx, error = await adapter._prepare_session_chat(_request("child", message="continue"))
    assert ctx is None
    assert error.status == 409
    assert json.loads(error.text)["error"]["code"] == "model_lock_unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", [{"model": "my-model"}, {"slash_model": "my-model"}])
async def test_fallback_keeps_an_explicit_session_pick(api_adapter, choice):
    adapter, db = api_adapter
    settings = await _after_fallback(adapter, db, **choice)
    assert settings["session_model"] == "my-model"
    assert (await adapter._handle_fork_session(_request(id="child"))).status == 201
    assert db.sessions.get("child").model_config["browser_model_lock"]["model"] == "my-model"


@pytest.mark.asyncio
async def test_alias_survives_both_fallback_and_recovery(api_adapter):
    adapter, db = api_adapter
    settings = await _after_fallback(adapter, db, model="fast-alias")
    assert settings["route"] == ROUTE
    # After a successful turn the runtime holds the resolved model. Admission still needs
    # the original alias to look up the route's credential without serializing it.
    healthy = SimpleNamespace(model=ROUTE["model"], provider=ROUTE["provider"])
    GatewayTurnPrepareMixin._sync_session_model_from_agent(SimpleNamespace(persistence=db), "parent", healthy)
    settings = await _next_turn(adapter)
    assert settings["route"] == ROUTE
    assert settings["requested_model"] == "fast-alias"
    assert settings["session_model"] is None


def test_legacy_fallback_without_a_stamped_model_ignores_the_billing_column():
    session = {"model": "backup", "model_config": {"gateway_runtime": {"provider": "custom", "fallback_active": True}}}
    assert _make_routing_adapter({})._stored_session_model(session) is None
