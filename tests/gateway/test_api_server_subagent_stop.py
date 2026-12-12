"""API-server clients list a session's live ``delegate_task`` children and stop one of them.

Ownership is the Desktop ``subagent.list`` rule: the session's conversation lineage in this
profile's store. A guessed child id cannot reach another conversation's or profile's child.
"""
from __future__ import annotations

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.subagents import registry
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope, store_home_key
from tests.fixtures.storage_seed import seed_session

KEY = "fixture-api-key-0123456789"
AUTH = {"Authorization": f"Bearer {KEY}"}


class Child:
    """A live child agent: its own stored session, the profile store it writes, an interrupt counter."""

    def __init__(self, store, session_id):
        self._session_db, self.session_id, self.interrupts = store, session_id, 0

    def hard_interrupt(self, message=None, **kwargs):
        self.interrupts += 1


@pytest.fixture
def store(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path / "owned-profile"))
    api_store(db)
    seed_session(db, "owned", "api_server")
    seed_session(db, "foreign", "api_server")
    seed_session(db, "telegram-chat", "telegram")
    yield db
    db.close()


@pytest.fixture
def other_profile(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path / "other-profile"))
    yield db
    db.close()


@pytest.fixture
def children(store):
    """``add(subagent_id, owner, store=...)`` registers a live child; every one is dropped afterwards."""
    ids = []

    def add(subagent_id, owner="owned", child_store=None):
        child_store = child_store or store
        child = Child(child_store, f"{subagent_id}-session")
        registry._register_subagent({
            "subagent_id": subagent_id, "goal": f"goal of {subagent_id}", "agent": child, "status": "running",
            "owner_agent_session_id": owner, "owner_profile_home": store_home_key(child_store)})
        ids.append(subagent_id)
        return child
    yield add
    for sid in ids:
        registry._unregister_subagent(sid)
        registry._recent_subagents.pop(sid, None)


async def _client(store, key=KEY):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key} if key else {}))
    adapter._home_stores[str(get_hermes_home())] = store
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if "subagents" in path or path == "/v1/capabilities":
            app.router.add_route(method, path, handler)
    return TestClient(TestServer(app))


@pytest.mark.asyncio
async def test_list_shows_only_this_sessions_children_in_this_profile(store, other_profile, children):
    children("api-list-mine")
    children("api-list-sibling", owner="foreign")
    children("api-list-other-profile", child_store=other_profile)
    async with await _client(store) as client:
        response = await client.get("/api/sessions/owned/subagents", headers=AUTH)
        assert response.status == 200
        payload = await response.json()
    assert [row["subagent_id"] for row in payload["data"]] == ["api-list-mine"]
    row = payload["data"][0]
    assert row["child_session_id"] == "api-list-mine-session"
    assert not {"agent", "owner_profile_home", "owner_agent_session_id"} & set(row)


@pytest.mark.asyncio
async def test_stop_interrupts_only_that_child_once(store, children):
    child, sibling = children("api-stop-child"), children("api-stop-sibling")
    url = "/api/sessions/owned/subagents/api-stop-child/stop"
    async with await _client(store) as client:
        first = await client.post(url, headers=AUTH)
        assert first.status == 202
        assert (await first.json())["status"] == "stopping"
        again = await client.post(url, headers=AUTH)
        assert again.status == 202
    assert child.interrupts == 1
    assert sibling.interrupts == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case, expected", [
    ("foreign_session", 404), ("other_profile", 404), ("unknown", 404), ("non_api_session", 404),
    ("finished", 409), ("no_key", 401), ("wrong_key", 401), ("keyless_listener", 403)])
async def test_stop_refuses_what_this_session_does_not_own(store, other_profile, children, case, expected):
    child = children("api-denied-child", child_store=other_profile if case == "other_profile" else None)
    if case == "finished":
        registry._unregister_subagent("api-denied-child")
    session = {"foreign_session": "foreign", "non_api_session": "telegram-chat"}.get(case, "owned")
    target = "no-such-child" if case == "unknown" else "api-denied-child"
    headers = {"no_key": {}, "wrong_key": {"Authorization": "Bearer not-the-key-0123456789"}}.get(case, AUTH)
    async with await _client(store, key="" if case == "keyless_listener" else KEY) as client:
        response = await client.post(f"/api/sessions/{session}/subagents/{target}/stop", headers=headers)
        assert response.status == expected
    assert child.interrupts == 0


@pytest.mark.asyncio
async def test_list_requires_the_api_key(store, children):
    children("api-list-auth")
    async with await _client(store) as client:
        assert (await client.get("/api/sessions/owned/subagents")).status == 401


def test_a_registered_child_stays_owned_after_it_finishes(store, children):
    """The real registration path records the profile the 409 check compares after the child is gone."""
    from agent.subagents.child_run import _register_child
    from gateway.platforms.api_server_subagents import stop_owned_subagent

    child = Child(store, "registered-child-session")
    child._subagent_id = "api-registered-child"
    parent = type("Parent", (), {"session_id": "owned", "_session_db": store})()
    try:
        _register_child(child, parent, "fixture goal", owner_session_id=None, owner_transport=None,
                        owner_session_record=None)
        assert stop_owned_subagent("foreign", store, "api-registered-child") is None
        assert stop_owned_subagent("owned", store, "api-registered-child") == "stopping"
        registry._unregister_subagent("api-registered-child")
        assert stop_owned_subagent("owned", store, "api-registered-child") == "finished"
        assert stop_owned_subagent("foreign", store, "api-registered-child") is None
        assert child.interrupts == 1
    finally:
        registry._unregister_subagent("api-registered-child")
        registry._recent_subagents.pop("api-registered-child", None)


@pytest.mark.asyncio
async def test_capabilities_advertise_list_and_stop(store):
    async with await _client(store) as client:
        response = await client.get("/v1/capabilities", headers=AUTH)
        payload = await response.json()
    assert payload["features"]["session_subagents"] is True
    assert payload["features"]["session_subagent_stop"] is True
    advertised = {(e["method"], e["path"]) for e in payload["endpoints"].values()}
    assert ("GET", "/api/sessions/{session_id}/subagents") in advertised
    assert ("POST", "/api/sessions/{session_id}/subagents/{subagent_id}/stop") in advertised
