"""A steer the gateway fans out to a busy agent's subagents reaches every live child, and one that fails is
logged with that child's own subagent id: the delegation id is shared by every child of one batch, so it
cannot name which child refused.

The parent and its children are real ``AIAgent`` instances, the children built (and attached to the parent) by
delegation's own ``_build_child_agent``. The one stand-in is the failure itself: a
real child's ``steer`` does not raise, so the refusing child's is replaced on that instance.
"""

from __future__ import annotations

import logging

import pytest

from gateway.run_busy import GatewayBusySessionMixin
from tests.fakes.fake_llm_provider import FakeLLMServer, Text


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def test_failed_subagent_steer_logs_the_childs_subagent_id(caplog, db):
    from agent.subagents.spawn import _build_child_agent
    from run_agent import AIAgent

    with FakeLLMServer([Text("ok")]) as srv:
        parent = AIAgent(base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                         quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                         session_id="parent", persistence=db)
        parent.run_conversation("start")  # a child's transcript row names the parent's session
        refusing, accepting = (_build_child_agent(i, "look", None, ["todo"], None, 3, 2, parent) for i in (0, 1))
    assert parent._active_children == [refusing, accepting]

    def _refuse(_text):
        raise RuntimeError("child closed")

    refusing.steer = _refuse

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert GatewayBusySessionMixin._steer_active_subagents(parent, "look here") == 1

    (record,) = [r for r in caplog.records if r.getMessage().startswith("Steer into subagent")]
    assert record.args[0] == refusing._subagent_id != accepting._subagent_id
