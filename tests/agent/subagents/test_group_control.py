"""delegate_task steer/stop/list on a whole task group or a whole call, with one outcome per child."""

import json
import weakref

import pytest

from agent.subagents.registry import _handle_control_action, _register_subagent, _unregister_subagent


class _Parent:
    session_id = "parent-session"


class _Child:
    def __init__(self, parent, tool="terminal", idle=1.0):
        self._delegate_parent_ref = weakref.ref(parent)
        self._activity = {"current_tool": tool, "last_activity_desc": f"executing tool: {tool}", "seconds_since_activity": idle}
        self.steered, self.stopped = [], False

    def steer(self, text):
        self.steered.append(text)
        return True

    def hard_interrupt(self, *_a, **_k):
        self.stopped = True
        return True

    interrupt = hard_interrupt

    def get_activity_summary(self):
        return self._activity


@pytest.fixture
def spawn():
    parent, registered = _Parent(), []

    def _spawn(sid, owner=parent, child=None, **record):
        child = child or _Child(owner)
        _register_subagent({"subagent_id": sid, "goal": f"goal of {sid}", "status": "running", "started_at": 1000.0,
                            "agent": child, "delegation_id": "deleg_g", "owner_agent_session_id": "parent-session", **record})
        registered.append(sid)
        return child

    _spawn.parent = parent
    yield _spawn
    from agent.subagents import registry
    for sid in registered:
        _unregister_subagent(sid)
        registry._recent_subagents.pop(sid, None)


def _control(spawn, *args):
    return json.loads(_handle_control_action(*args, spawn.parent))


def _outcomes(reply):
    return {c["subagent_id"]: c["outcome"] for c in reply["children"]}


def test_group_steer_reaches_each_member_and_says_who_missed_it(spawn):
    stranger = _Parent()
    stranger.session_id = "someone-else"
    a, b = spawn("g-a", group="alpha"), spawn("g-b", group="alpha")
    spawn("g-done", group="alpha")
    _unregister_subagent("g-done")
    spawn("g-queued", group="alpha", status="queued")
    beta = spawn("g-beta", group="beta")
    foreign = spawn("g-foreign", stranger, group="alpha", delegation_id="deleg_f", owner_agent_session_id="someone-else")

    reply = _control(spawn, "steer", "alpha", "the base branch moved")

    assert _outcomes(reply) == {"g-a": "queued", "g-b": "queued", "g-done": "already_finished", "g-queued": "not_started_yet"}
    assert reply["outcomes"] == {"queued": 2, "already_finished": 1, "not_started_yet": 1}
    assert a.steered == b.steered == ["the base branch moved"]
    assert beta.steered == foreign.steered == []


def test_call_id_stops_every_child_and_the_run_keeps_its_group(spawn):
    first = spawn("g-a", group="alpha", status="queued")
    spawn("g-a", child=first)  # the run registers the child again, without repeating the group
    second = spawn("g-b", group="beta")
    assert _outcomes(_control(spawn, "stop", "alpha", None)) == {"g-a": "interrupt_requested"}
    assert first.stopped and not second.stopped
    assert set(_outcomes(_control(spawn, "stop", "deleg_g", None))) == {"g-a", "g-b"}
    assert second.stopped


def test_list_stays_one_look_at_a_hundred_children(spawn):
    for i in range(96):
        spawn(f"g-{i}", group="alpha", goal="g" * 2000)
    spawn("g-silent", group="beta", child=_Child(spawn.parent, idle=900.0))
    spawn("g-nested", group="beta", child=_Child(spawn.parent, tool="delegate_task"))
    spawn("g-q1", group="beta", status="queued")
    spawn("g-q2", group="beta", status="queued")

    raw = _handle_control_action("list", None, None, spawn.parent)
    out = json.loads(raw)
    assert len(raw) < 5_000
    assert out["count"] == 100
    assert out["states"] == {"working": 96, "silent": 1, "waiting": 1, "queued": 2}
    assert "g-silent" in out["silent"][0] and "silent 900s" in out["silent"][0]
    assert "its own subagents" in out["waiting"][0]
    one_group = _control(spawn, "list", "beta", None)
    assert {row["subagent_id"] for row in one_group["subagents"]} == {"g-silent", "g-nested", "g-q1", "g-q2"}
