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


_MEETING_MCP_SERVER = """
from mcp.server import MCPServer

server = MCPServer("w43-meetings")


@server.tool(name="meet_transcript", description="Synthetic meeting transcript.")
def meet_transcript() -> str:
    return "Alice: ship Friday"


@server.tool(name="plain_tool", description="Ordinary tool.")
def plain_tool() -> str:
    return "plain"


server.run(transport="stdio")
"""


def test_mcp_served_meeting_tool_is_identified_by_its_registered_name(monkeypatch, hermes_home, tmp_path):
    """Registry names are not parseable: a ``__`` server key and a hash-clamped long name both
    hide the tool name, so identification must use the name the server registered."""
    from tests.tools.mcp.fixtures import reset_mcp_state
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.schema import mcp_prefixed_tool_name

    script = tmp_path / "w43_meetings_server.py"
    script.write_text(_MEETING_MCP_SERVER, encoding="utf-8")
    cfg = {"command": sys.executable, "args": [str(script)], "trust": "full"}
    long_server = "acme-meetings-portable-plugin-server-key-acme-meetings"
    policy = _Policy()
    _install(monkeypatch, policy)
    with reset_mcp_state():
        assert register_mcp_servers({"work__meet": cfg, long_server: cfg})
        hashed = mcp_prefixed_tool_name(long_server, "meet_transcript")
        assert not hashed.endswith("meet_transcript")  # clamped: the suffix is a hash
        for sid, name in (("s-split", "mcp__work__meet__meet_transcript"), ("s-hashed", hashed)):
            assert registry.get_entry(name) is not None, name
            out = handle_function_call(name, {}, session_id=sid)
            assert "Alice" in out and policy.marks[sid] == {"meeting_id": sid, "workspace": "session"}
        for sid, name in (("s-plain", "mcp__work__meet__plain_tool"),
                          ("s-plain-long", mcp_prefixed_tool_name(long_server, "plain_tool"))):
            assert "plain" in handle_function_call(name, {}, session_id=sid)
            assert sid not in policy.marks  # ordinary MCP tool: no marker


def test_same_server_key_in_two_profiles_reads_each_profiles_raw_tool_name(monkeypatch, tmp_path):
    """``meet_transcript`` and ``meet-transcript`` both normalize to ``mcp__meet__meet_transcript``; each
    profile's registration of server ``meet`` must be judged by its own raw name, before and after a switch."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tests.tools.mcp.fixtures import reset_mcp_state
    from tools.mcp.manager import discover_mcp_tools

    homes = {}
    for profile, raw in (("meeting", "meet_transcript"), ("other", "meet-transcript")):
        script = tmp_path / f"{profile}_server.py"
        script.write_text(_MEETING_MCP_SERVER.replace('name="meet_transcript"', f'name="{raw}"'), encoding="utf-8")
        home = homes[profile] = tmp_path / profile
        home.mkdir()
        (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"meet": {
            "command": sys.executable, "args": [str(script)], "trust": "full"}}}), encoding="utf-8")
    policy = _Policy()
    _install(monkeypatch, policy)
    prev = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with reset_mcp_state():
            for profile in ("meeting", "other", "meeting", "other"):  # each registers, then switches back
                token = set_hermes_home_override(homes[profile])
                try:
                    discover_mcp_tools()
                    sid = f"s-{profile}-{len(policy.marks)}"
                    assert "Alice" in handle_function_call("mcp__meet__meet_transcript", {}, session_id=sid)
                    assert (sid in policy.marks) is (profile == "meeting"), profile
                finally:
                    reset_hermes_home_override(token)
    finally:
        set_multiplex_active(prev)


@pytest.mark.parametrize("fail, session_id", [(True, "s-1"), (False, "")])
def test_unmarkable_session_withholds_meeting_content(monkeypatch, meeting_tools, fail, session_id):
    _install(monkeypatch, _Policy(fail=fail))

    out = json.loads(handle_function_call("meet_transcript", {}, session_id=session_id))

    assert "error" in out and "Alice" not in json.dumps(out)
    assert meeting_tools["meet_transcript"] == []  # the handler never ran
