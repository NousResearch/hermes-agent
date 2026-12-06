"""A delegated child reports the messaging user of the turn that spawned it.

Plugins that scope permissions or attribution to the messaging user (per-user OAuth, trace userId)
read ``sender_id`` from ``pre_llm_call``. A child is built with ``platform="subagent"`` and no gateway
identity, so it used to report ``sender_id=""`` and those plugins lost the user on delegation.
The child now inherits the sender for hooks only; it still has no gateway identity of its own.
"""

import os
from pathlib import Path
from unittest.mock import patch


def _delegate_and_record(*, platform, user_id=None, inherited_sender=None):
    """Run one delegation against the fake provider; return the parent, child and hook calls recorded."""
    from hermes_cli import lifecycle
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
    from agent.subagents import spawn

    calls, children = [], []
    real_invoke = lifecycle.invoke_hook

    def recording_invoke(name, **kwargs):
        if name in ("pre_llm_call", "subagent_start"):
            calls.append((name, kwargs))
        return real_invoke(name, **kwargs)

    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer([]) as srv, patch.object(lifecycle, "invoke_hook", recording_invoke):
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        srv.push(Text("done"))
        db = open_persistence(profile_scope(home=home))
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True,
                         platform=platform, user_id=user_id)
        if inherited_sender is not None:
            parent._inherited_sender_id = inherited_sender
        parent._ensure_db_session()
        real_build = spawn._build_child_agent

        def keep_child(*args, **kwargs):
            child = real_build(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(spawn, "_build_child_agent", keep_child):
            spawn.delegate_task(goal="read the board", parent_agent=parent)
        parent.close()
    return calls, children


def _child_hooks(calls):
    start = [kw for name, kw in calls if name == "subagent_start"]
    child_llm = [kw for name, kw in calls if name == "pre_llm_call" and kw.get("platform") == "subagent"]
    assert len(start) == 1 and len(child_llm) == 1
    return start[0], child_llm[0]


def test_child_inherits_the_sender_of_the_spawning_turn():
    calls, children = _delegate_and_record(platform="feishu", user_id="ou_alice")
    start, child_llm = _child_hooks(calls)

    assert start["sender_id"] == "ou_alice"
    assert child_llm["sender_id"] == "ou_alice"
    assert child_llm["parent_session_id"] == "parent"
    # Attribution only: the child gets no gateway identity, so routing and session rows are untouched.
    (child,) = children
    assert getattr(child, "_user_id", None) is None
    assert child.platform == "subagent"


def test_nested_child_inherits_the_sender_its_parent_inherited():
    # A subagent delegating again: the parent has no _user_id of its own, only the inherited sender.
    calls, _ = _delegate_and_record(platform="subagent", inherited_sender="ou_alice")
    start, child_llm = _child_hooks(calls)

    assert start["sender_id"] == "ou_alice"
    assert child_llm["sender_id"] == "ou_alice"


def test_child_of_a_senderless_turn_reports_no_sender():
    calls, _ = _delegate_and_record(platform="cli")
    start, child_llm = _child_hooks(calls)

    assert start["sender_id"] == ""
    assert child_llm["sender_id"] == ""
