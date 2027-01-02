"""``turn_started_at`` on the API server's session routes: which sessions have a turn running, whoever started it."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from persistence_assembly import close_stores_under, open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    yield adapter
    adapter._close_cached_session_dbs()
    adapter._response_store.close()
    adapter._run_idempotency_store.close()
    close_stores_under(tmp_path)


def _client(adapter):
    app = web.Application()
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_get("/api/sessions/{session_id}", adapter._handle_get_session)
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    app.router.add_post("/v1/runs", adapter._handle_runs)
    return TestClient(TestServer(app))


async def _clock(client, session_id):
    """The session's clock, which both routes must agree on."""
    listed = (await (await client.get("/api/sessions")).json())["data"]
    one = (await (await client.get(f"/api/sessions/{session_id}")).json())["session"]
    [row] = [row for row in listed if row["id"] == session_id]
    assert row["turn_started_at"] == one["turn_started_at"]
    return one["turn_started_at"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route, body", [
    ("/api/sessions/busy/chat", {"message": "hi"}), ("/v1/runs", {"input": "hi", "session_id": "busy"})])
async def test_a_turn_the_gateway_owns_is_timed_until_it_settles(adapter, tmp_path, monkeypatch, route, body):
    """The session authority runs these turns: the adapter itself never holds an agent for them."""
    from gateway import run
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    started, release = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        started.set()
        await release.wait()
        return "done"

    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    monkeypatch.setattr("gateway.session_finite.execute_finite_admission", execute)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, _draining=False,
                             adapters={Platform.API_SERVER: adapter}, _adapter_for_source=lambda source: adapter,
                             _evict_cached_agent=lambda route: None)
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    adapter.gateway_runner = runner
    for session_id in ("busy", "idle"):
        seed_session(authority.persistence, session_id, "api_server")

    async with _client(adapter) as client:
        assert await _clock(client, "busy") is None
        before = time.time()
        turn = asyncio.ensure_future(client.post(route, json=body))
        try:
            await asyncio.wait_for(started.wait(), 10)
            assert before - 1 <= await _clock(client, "busy") <= time.time()
            assert await _clock(client, "idle") is None
        finally:
            release.set()
        assert (await turn).status in (200, 202)
        for _ in range(100):
            if await _clock(client, "busy") is None:
                break
            await asyncio.sleep(0.05)
        assert await _clock(client, "busy") is None


@pytest.mark.asyncio
async def test_the_same_id_in_another_profile_stays_idle(adapter, tmp_path, monkeypatch):
    """Session ids are caller-chosen, so two profiles can hold the same one."""
    now = time.time()
    homes = [tmp_path / name for name in ("alpha", "beta")]
    for home in homes:
        home.mkdir()
        adapter._home_stores[str(home)] = store = open_persistence(profile_scope(home=home))
        seed_session(store, "main", "api_server")
    adapter._home_stores[str(homes[0])].sessions.touch_activity("main", now, description="tool", turn_started_at=now - 5)

    async with _client(adapter) as client:
        seen = []
        for home in homes:
            monkeypatch.setenv("HERMES_HOME", str(home))
            seen.append(await _clock(client, "main"))
    assert seen == [now - 5, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("age, running", [(0, True), (9000, False)])
async def test_a_turn_killed_without_cleanup_is_not_reported_running(adapter, tmp_path, age, running):
    from tests.fixtures.storage_holder import raw_holder

    seen_at = time.time() - age
    adapter._home_stores[str(tmp_path)] = store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, "s", "api_server")
    store.sessions.touch_activity("s", seen_at, description="tool", turn_started_at=seen_at - 5)
    raw_holder(store)._execute_write(lambda conn: conn.execute("UPDATE sessions SET started_at = ?", (seen_at - 5,)) and None)

    async with _client(adapter) as client:
        assert await _clock(client, "s") == (seen_at - 5 if running else None)
