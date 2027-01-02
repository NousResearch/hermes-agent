from __future__ import annotations

import json

from tools import automation_tools as at
from tools.registry import registry


def _payload(result: str) -> dict:
    return json.loads(result)


def test_automation_tools_are_registered_in_core_toolset():
    for name in ("goal_manage", "loop_manage", "heartbeat_manage"):
        entry = registry.get_entry(name)
        assert entry is not None
        assert entry.toolset == "automation"
    assert "goal_manage" in registry.core_tool_names
    assert "loop_manage" in registry.core_tool_names
    assert "heartbeat_manage" in registry.core_tool_names


def test_automation_tools_require_a_session():
    for handler in (at.goal_manage, at.loop_manage, at.heartbeat_manage):
        payload = _payload(handler({"action": "status"}))
        assert payload["ok"] is False
        assert "session" in payload["error"].lower()


def test_goal_manage_status_set_and_clear(monkeypatch):
    calls = []

    class State:
        def to_json(self):
            return {"goal": "ship it", "status": "active"}

    class Manager:
        def __init__(self, session_id, **kwargs):
            calls.append(("init", session_id))
            self.session_id = session_id
            self.state = State()

        def refresh(self):
            calls.append(("refresh",))

        def status_line(self):
            return "⊙ Goal (active): ship it"

        def set(self, goal, max_turns=None):
            calls.append(("set", goal, max_turns))
            return State()

        def pause(self, reason="user-paused"):
            calls.append(("pause", reason))
            return State()

        def resume(self, **kwargs):
            calls.append(("resume",))
            return State()

        def clear(self):
            calls.append(("clear",))

    monkeypatch.setattr("hermes_cli.goals.GoalManager", Manager)
    status = _payload(at.goal_manage({"action": "status"}, session_id="s1"))
    assert status["ok"] is True
    assert status["state"]["goal"] == "ship it"
    started = _payload(at.goal_manage({"action": "set", "goal": "ship it", "max_turns": 5}, session_id="s1"))
    assert started["ok"] is True
    cleared = _payload(at.goal_manage({"action": "clear"}, session_id="s1"))
    assert cleared["ok"] is True
    assert ("set", "ship it", 5) in calls
    assert ("clear",) in calls


def test_loop_manage_set_parses_interval(monkeypatch):
    seen = {}

    class State:
        def to_json(self):
            return {"prompt": "check", "status": "active"}

    class Manager:
        def __init__(self, session_id):
            self.state = State()

        def status_line(self):
            return "↻ Loop (active): check"

        def set(self, prompt, **kwargs):
            seen.update(prompt=prompt, **kwargs)
            return State()

    monkeypatch.setattr("hermes_cli.loops.LoopManager", Manager)
    result = _payload(at.loop_manage({"action": "set", "prompt": "check", "interval": "10m", "times": 2}, session_id="s2"))
    assert result["ok"] is True
    assert seen["prompt"] == "check"
    assert seen["interval_seconds"] == 600
    assert seen["times"] == 2


def test_heartbeat_manage_requires_prompt_and_interval(monkeypatch):
    class Manager:
        def __init__(self, session_id):
            self.state = None

        def status_line(self):
            return "No heartbeat."

    monkeypatch.setattr("hermes_cli.heartbeat.HeartbeatManager", Manager)
    missing = _payload(at.heartbeat_manage({"action": "set", "prompt": "ping"}, session_id="s3"))
    assert missing["ok"] is False
