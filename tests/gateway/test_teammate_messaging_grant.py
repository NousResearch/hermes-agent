"""``agent.bot_mode_messaging_dms``: the gateway grants teammate messaging to a one-to-one messaging
session when it creates it, and the grant stays fixed for that session's life (#168594, #94018)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent.conversation_loop import _restore_or_build_system_prompt
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore, build_session_key
from hermes_constants import get_hermes_home
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from tools.message_agent_tool import MESSAGE_AGENT_TOOL_NAME, ensure_message_agent_tool, message_agent_tool

DM = {"platform": Platform.TELEGRAM, "chat_id": "c1", "user_id": "u1", "chat_type": "dm"}


def _write_config(home, opt_in):
    (home / "config.yaml").write_text(json.dumps({"agent": {"bot_mode_messaging_dms": opt_in}}), encoding="utf-8")


@pytest.fixture
def home():
    home = get_hermes_home()
    peer = home / "profiles" / "peer"
    peer.mkdir(parents=True, exist_ok=True)
    (peer / "config.yaml").write_text("{}", encoding="utf-8")
    (peer / "profile.yaml").write_text("ui_meta: {hermes-bots: {title: Reviewer}}\n", encoding="utf-8")
    _write_config(home, True)
    return home


@pytest.fixture
def store(home, tmp_path):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    yield store
    store.close_all_db_handles()


@contextmanager
def _agent(store, session_id, chat_type="dm"):
    from run_agent import AIAgent

    db = store.persistence
    agent = AIAgent(session_db=db, persistence=db, session_id=session_id, model="test-model", platform="telegram",
                    chat_type=chat_type, provider="custom", base_url="http://localhost:1/v1", api_key="unused",
                    quiet_mode=True, enabled_toolsets=[], skip_memory=True)
    try:
        _restore_or_build_system_prompt(agent, None, [])
        ensure_message_agent_tool(agent)
        yield agent
    finally:
        agent.close()


def _surface(store, session_id, **kwargs):
    """(has the tool, has the roster) for one turn of *session_id*; the two must always agree."""
    with _agent(store, session_id, **kwargs) as agent:
        return MESSAGE_AGENT_TOOL_NAME in agent.valid_tool_names, "@peer" in agent._cached_system_prompt


def test_opted_in_dm_gets_the_surface_and_keeps_it_across_new_and_compression(store):
    source = SessionSource(**DM)
    first = store.get_or_create_session(source).session_id
    assert _surface(store, first) == (True, True)
    # Title-independent: the generated title every messaging chat gets does not revoke it.
    store.persistence.sessions.set_title(first, "Weekend plans")
    assert _surface(store, first) == (True, True)

    after_new = store.reset_session(build_session_key(source)).session_id
    assert after_new != first
    assert _surface(store, after_new) == (True, True)

    lineage, sessions = store.persistence.lineage, store.persistence.sessions
    lineage.publish_compression_child(after_new, CompressionChild("compressed", source="telegram", model_config={}),
                                      [NewMessage("user", "summary")], require_compression_lease=False)
    assert _surface(store, "compressed") == (True, True)
    # A branch is another conversation: it starts without the grant.
    sessions.create(NewSession("branch", "telegram", parent_session_id="compressed",
                               lineage_kind=SessionLineageKind.BRANCH, model_config={}))
    assert _surface(store, "branch") == (False, False)


@pytest.mark.parametrize("opt_in", [False, "yes", None])
def test_default_and_malformed_values_grant_nothing(store, home, opt_in):
    _write_config(home, opt_in)
    assert _surface(store, store.get_or_create_session(SessionSource(**DM)).session_id) == (False, False)


@pytest.mark.parametrize("fields", [
    {"chat_type": "group"}, {"chat_type": "channel"}, {"chat_type": "thread"}, {"shared_session": True},
    {"platform": Platform.LOCAL}, {"platform": Platform.API_SERVER}, {"platform": Platform.WEBHOOK, "chat_type": "webhook"},
])
def test_only_one_to_one_messaging_chats_are_granted(home, fields):
    from gateway.session_recovery import _grants_teammate_messaging

    owner = SimpleNamespace(scope=SimpleNamespace(profile_dir=home))
    assert _grants_teammate_messaging(SessionSource(**DM), owner)
    assert not _grants_teammate_messaging(SessionSource(**{**DM, **fields}), owner)


def test_the_grant_follows_the_profile_that_serves_the_chat(home):
    """One gateway serves many profiles: the launch profile's opt-in says nothing about another's."""
    from gateway.session_recovery import _grants_teammate_messaging

    peer = SimpleNamespace(scope=SimpleNamespace(profile_dir=home / "profiles" / "peer"))
    assert not _grants_teammate_messaging(SessionSource(**DM), peer)


def test_flipping_the_setting_never_changes_a_running_session(store, home):
    source = SessionSource(**DM)
    granted = store.get_or_create_session(source).session_id
    _write_config(home, False)
    assert _surface(store, granted) == (True, True)
    plain = store.reset_session(build_session_key(source)).session_id
    assert _surface(store, plain) == (False, False)
    _write_config(home, True)
    assert _surface(store, plain) == (False, False)


def test_granted_session_resumed_in_a_group_is_refused_at_injection_and_dispatch(store):
    sid = store.get_or_create_session(SessionSource(**DM)).session_id
    with _agent(store, sid, chat_type="group") as agent:
        assert MESSAGE_AGENT_TOOL_NAME not in agent.valid_tool_names
        assert "do not retry" in json.loads(message_agent_tool("peer", "hi", agent=agent))["error"]


def test_agent_settings_still_land_on_a_row_the_gateway_seeded(store):
    """The agent's own upsert follows the gateway's; the grant must not make it drop the agent's config."""
    source = SessionSource(**DM)
    first = store.get_or_create_session(source).session_id
    second = store.reset_session(build_session_key(source)).session_id
    sessions = store.persistence.sessions
    for sid in (first, second):
        sessions.create(NewSession(sid, "telegram", model_config={"max_iterations": 7}))
        assert sessions.get(sid).model_config["max_iterations"] == 7
        assert _surface(store, sid) == (True, True)
    assert sessions.get(second).reset_from == first
