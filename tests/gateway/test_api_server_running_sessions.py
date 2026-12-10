"""``running`` on the API server's session resources."""

from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import api_server_running_sessions as running_sessions
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def session_db(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = session_db
    return adapter


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_get("/api/sessions/{session_id}", adapter._handle_get_session)
    return app


def _agent(session_id):
    return SimpleNamespace(session_id=session_id)


def test_ids_come_from_both_agent_registries():
    turn, run = _agent("in-run-agent"), _agent("in-v1-runs")
    adapter = SimpleNamespace(
        _shutdown_interruptible_agents={id(turn): turn},
        _active_run_agents={"run_1": run},
    )
    assert running_sessions.running_session_ids(adapter) == {"in-run-agent", "in-v1-runs"}


def test_an_agent_without_a_usable_session_id_is_skipped():
    agents = [_agent(None), _agent(""), _agent(7), object()]
    adapter = SimpleNamespace(
        _shutdown_interruptible_agents={id(a): a for a in agents},
        _active_run_agents={},
    )
    assert running_sessions.running_session_ids(adapter) == set()


def test_an_adapter_without_the_registries_reports_nothing():
    assert running_sessions.running_session_ids(SimpleNamespace()) == set()
    assert running_sessions.flag(SimpleNamespace(), {"id": "s"}) == {"id": "s", "running": False}


def test_the_flag_follows_a_mid_turn_session_rotation():
    agent = _agent("before-compression")
    adapter = SimpleNamespace(
        _shutdown_interruptible_agents={id(agent): agent}, _active_run_agents={})
    agent.session_id = "after-compression"
    flagged = running_sessions.flag_all(
        adapter, [{"id": "before-compression"}, {"id": "after-compression"}])
    assert [s["running"] for s in flagged] == [False, True]


@pytest.mark.asyncio
async def test_session_resources_say_which_session_has_a_turn_in_flight(adapter, session_db):
    seed_session(session_db, "idle-session", "api_server")
    seed_session(session_db, "busy-session", "api_server")
    agent = _agent("busy-session")

    async with TestClient(TestServer(_app(adapter))) as cli:
        listed = (await (await cli.get("/api/sessions")).json())["data"]
        assert {s["id"]: s["running"] for s in listed} == {
            "idle-session": False, "busy-session": False}

        # What _run_agent() does for the length of a turn.
        adapter._shutdown_interruptible_agents[id(agent)] = agent
        listed = (await (await cli.get("/api/sessions")).json())["data"]
        assert {s["id"]: s["running"] for s in listed} == {
            "idle-session": False, "busy-session": True}
        one = (await (await cli.get("/api/sessions/busy-session")).json())["session"]
        assert one["running"] is True
        other = (await (await cli.get("/api/sessions/idle-session")).json())["session"]
        assert other["running"] is False

        adapter._shutdown_interruptible_agents.pop(id(agent))
        one = (await (await cli.get("/api/sessions/busy-session")).json())["session"]
        assert one["running"] is False


@pytest.mark.asyncio
async def test_a_v1_run_marks_its_session_running(adapter, session_db):
    seed_session(session_db, "run-session", "api_server")
    adapter._active_run_agents["run_abc"] = _agent("run-session")
    try:
        async with TestClient(TestServer(_app(adapter))) as cli:
            one = (await (await cli.get("/api/sessions/run-session")).json())["session"]
            assert one["running"] is True
    finally:
        adapter._active_run_agents.pop("run_abc", None)


@pytest.mark.asyncio
async def test_run_agent_marks_the_session_for_the_length_of_the_turn(adapter, monkeypatch):
    """The real ``_run_agent()`` registration, with only the agent faked."""
    seen = {}

    class FakeAgent:
        session_prompt_tokens = 0
        session_completion_tokens = 0
        session_total_tokens = 0

        def __init__(self, session_id: str):
            self.session_id = session_id

        def run_conversation(self, user_message, conversation_history, task_id):
            seen["during"] = running_sessions.running_session_ids(adapter)
            self.session_id = "turn-session-rotated"
            seen["rotated"] = running_sessions.running_session_ids(adapter)
            return {"final_response": "ok"}

    monkeypatch.setattr(
        adapter, "_create_agent", lambda **kwargs: FakeAgent(kwargs["session_id"]))
    assert running_sessions.running_session_ids(adapter) == set()

    await adapter._run_agent(
        user_message="hello", conversation_history=[], session_id="turn-session",
        gateway_session_key="turn-key")

    assert seen == {"during": {"turn-session"}, "rotated": {"turn-session-rotated"}}
    assert running_sessions.running_session_ids(adapter) == set()
