"""Meeting content marks its session before it is served (WORK-043 ingestion).

The recall-policy module (``agent.meeting_recall``) is a stand-in here only; the store it receives is
the profile's real persistence handle.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from tools.calls import handle_function_call
from tools.registry import registry


class _Policy:
    """Stand-in for agent.meeting_recall: records marks per session, optionally failing."""

    def __init__(self, *, fail: bool = False, existing: tuple = ()):
        self.marks: dict[str, dict] = {sid: {"meeting_id": "earlier", "workspace": "w"} for sid in existing}
        self.fail = fail
        self.stores: list = []

    def module(self) -> types.ModuleType:
        mod = types.ModuleType("agent.meeting_recall")
        mod.is_meeting = lambda store, sid: sid in self.marks
        mod.mark_meeting = self._mark
        return mod

    def _mark(self, store, session_id, *, meeting_id, workspace):
        self.stores.append(store)
        if self.fail:
            raise RuntimeError("store refused the marker")
        store.ready()  # the real profile store, not a stub
        self.marks[session_id] = {"meeting_id": meeting_id, "workspace": workspace}


@pytest.fixture
def meeting_tools(monkeypatch):
    """Register a meeting transcript tool and a plain tool; each records whether its session was
    already marked when it ran."""
    seen: dict[str, list] = {"meet_transcript": [], "plain_tool": []}

    def _factory(name):
        def _handler(args, **kw):
            policy = sys.modules["agent.meeting_recall"]
            seen[name].append(policy.is_meeting(None, kw.get("session_id")))
            return json.dumps({"ok": True, "transcript": "Alice: ship Friday"})
        return _handler

    for name in seen:
        registry.register(name=name, toolset="w43-test", handler=_factory(name),
                          schema={"name": name, "description": "t", "parameters": {"type": "object", "properties": {}}})
    yield seen
    for name in seen:
        registry.deregister(name)


def _install(monkeypatch, policy: _Policy) -> None:
    monkeypatch.setitem(sys.modules, "agent.meeting_recall", policy.module())
    import agent
    monkeypatch.setattr(agent, "meeting_recall", sys.modules["agent.meeting_recall"], raising=False)


def test_meeting_calls_mark_the_session_before_the_handler_runs(monkeypatch, meeting_tools):
    policy = _Policy(existing=("s-old",))
    _install(monkeypatch, policy)

    out = json.loads(handle_function_call("meet_transcript", {"meeting_id": "forged"}, session_id="s-new"))
    assert out["ok"] is True
    assert meeting_tools["meet_transcript"] == [True]  # marked before content was produced
    assert policy.marks["s-new"] == {"meeting_id": "s-new", "workspace": "session"}  # args never trusted

    # Already-marked session keeps its marker; the MCP-served alias and the plugin-qualified skill
    # name are identified too; an unrelated tool marks nothing.
    handle_function_call("mcp__meetings__meet_transcript", {}, session_id="s-old")
    assert policy.marks["s-old"] == {"meeting_id": "earlier", "workspace": "w"}
    handle_function_call("skill_view", {"name": "plugin:somepack:meeting-action-items"}, session_id="s-skill")
    assert policy.marks["s-skill"]["meeting_id"] == "s-skill"
    handle_function_call("plain_tool", {}, session_id="s-plain")
    assert "s-plain" not in policy.marks and meeting_tools["plain_tool"] == [False]


@pytest.mark.parametrize("fail, session_id", [(True, "s-1"), (False, "")])
def test_unmarkable_session_withholds_meeting_content(monkeypatch, meeting_tools, fail, session_id):
    _install(monkeypatch, _Policy(fail=fail))

    out = json.loads(handle_function_call("meet_transcript", {}, session_id=session_id))

    assert "error" in out and "Alice" not in json.dumps(out)
    assert meeting_tools["meet_transcript"] == []  # the handler never ran
