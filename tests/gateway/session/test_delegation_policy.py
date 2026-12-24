"""A messaging conversation can opt out of new children without disabling other conversations."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.i18n import t
from agent.subagent_lifecycle import SubagentLaunchBlocked, SubagentLifecycleService
from agent.subagents import config, registry, spawn
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.session import AsyncSessionStore, SessionSource, SessionStore, bind_delegation_policy, build_session_key
from gateway.slash_commands_status import GatewayStatusCommandsMixin


class Surface(GatewayStatusCommandsMixin):
    def __init__(self, store):
        self.config = store.config
        self.async_session_store = AsyncSessionStore(store)

    def _session_key_for_source(self, source):
        return build_session_key(source, group_sessions_per_user=self.config.group_sessions_per_user,
                                 thread_sessions_per_user=self.config.thread_sessions_per_user)


@pytest.fixture
def store(tmp_path):
    sessions = SessionStore(tmp_path / "sessions", GatewayConfig())
    try:
        yield sessions
    finally:
        sessions.close_all_db_handles()


@pytest.mark.asyncio
async def test_toggle_survives_reopen_and_only_gates_its_own_session(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", user_id="1")
    other = replace(source, chat_id="2", user_id="2")
    surface = Surface(store)
    command = surface._handle_agents_command
    assert await command(MessageEvent(text="/agents off", source=source)) == t("gateway.agents.mode_off")
    await command(MessageEvent(text="/tasks auto", source=source))
    key = surface._session_key_for_source(source)
    sid = store.peek_session_id(key)
    store.close_all_db_handles()

    reopened = SessionStore(tmp_path / "sessions", store.config)
    try:
        parent = SimpleNamespace(session_id=sid)
        bind_delegation_policy(parent, reopened, source, key, sid)
        routes = Mock(return_value=([], "routing reached"))
        monkeypatch.setattr(spawn, "_routes_for", routes)
        for background in (False, True):
            reply = spawn.delegate_task(tasks=[{"goal": "one"}, {"goal": "two"}],
                                        parent_agent=parent, background=background)
            assert json.loads(reply)["reason"] == "session_off"
        assert json.loads(spawn.delegate_task(action="list", parent_agent=parent))["action"] == "list"
        routes.assert_not_called()

        second = SimpleNamespace(session_id=reopened.get_or_create_session(other).session_id)
        bind_delegation_policy(second, reopened, other, surface._session_key_for_source(other), second.session_id)
        assert "routing reached" in spawn.delegate_task(goal="another conversation", parent_agent=second)
        await Surface(reopened)._handle_agents_command(MessageEvent(text="/agents auto", source=source))
        assert "routing reached" in spawn.delegate_task(goal="same live parent", parent_agent=parent)
        monkeypatch.setattr(registry, "_spawn_paused", True)
        assert json.loads(spawn.delegate_task(goal="paused", parent_agent=parent))["reason"] == "operator_paused"
    finally:
        reopened.close_all_db_handles()


@pytest.mark.asyncio
async def test_internal_bot_and_shared_commands_cannot_change_policy(store):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", user_id="1")
    command = Surface(store)._handle_agents_command
    cases = [MessageEvent(text="/agents off", source=source, internal=True)]
    cases.extend(MessageEvent(text="/agents off", source=replace(source, **fields)) for fields in (
        {"is_bot": True}, {"user_id": None}, {"shared_session": True}, {"platform": Platform.API_SERVER},
        {"platform": Platform.LOCAL}, {"chat_type": "group", "thread_id": "2"},
    ))
    store.config.thread_sessions_per_user = False
    for event in cases:
        assert await command(event) == t("gateway.agents.personal_only")
    assert store.peek_session_id(build_session_key(source)) is None


def test_reset_drops_opt_out_and_refuses_old_parent(store):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", user_id="1")
    sid = store.get_or_create_session(source).session_id
    key = Surface(store)._session_key_for_source(source)
    assert store.set_delegation_mode(key, sid, "off")
    new_sid = store.get_or_create_session(source, force_new=True).session_id
    assert new_sid != sid
    assert not store.set_delegation_mode(key, sid, "off")
    assert store.delegation_spawn_denial(key, sid) == "session_changed"
    assert store.delegation_spawn_denial(key, new_sid) is None


def test_lifecycle_refuses_before_credentials(monkeypatch):
    parent = SimpleNamespace(session_id="s1", _delegation_policy=lambda: "session_off")
    creds = Mock(side_effect=AssertionError("no credentials needed for refused launches"))
    monkeypatch.setattr(config, "_resolve_delegation_credentials", creds)
    with pytest.raises(SubagentLaunchBlocked) as blocked:
        SubagentLifecycleService(lambda: parent).launch({"goal": "lifecycle launch"})
    assert blocked.value.refusal["reason"] == "session_off"
    creds.assert_not_called()


def test_off_arriving_during_routing_blocks_before_resources(monkeypatch):
    parent = SimpleNamespace(session_id="s1")

    def route(*_args):
        parent._delegation_policy = lambda: "session_off"
        return [SimpleNamespace(error=None, creds={})], None

    monkeypatch.setattr(spawn, "_routes_for", route)
    budget = Mock(side_effect=AssertionError("must not spend a spawn slot"))
    monkeypatch.setattr(spawn, "_oneshot_spawn_budget", budget)
    reply = spawn.delegate_task(goal="potential child", parent_agent=parent, background=True)
    assert json.loads(reply)["reason"] == "session_off"
    budget.assert_not_called()
