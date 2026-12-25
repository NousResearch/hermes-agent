"""A multi-agent room turn runs a gated call only after a person approves that exact call, once.

Calls go through the real ``tool_policy_block`` / ``handle_function_call`` with a real config.yaml in
the sandboxed HERMES_HOME; only the human's answer is a callback.
"""

import json
import os
from pathlib import Path

import pytest

from approval import gate as approval
from agent.session_source import session_source_for
from approval.tool_policy import tool_policy_block
from gateway.hosted_room_execution_policy import (
    POLICY_VERSION, RoomExecutionPolicy, _policy_digest, bind_room_execution_policy, reset_room_execution_policy)
from gateway.session_context import reset_session_vars, session_is_messaging_surface, set_session_vars
from tools import calls
from tools.registry import registry

_MCP = "mcp__zz_room__probe"

_GATED = [
    ("kanban_create", {"title": "t"}),
    ("kanban_unblock", {"task_id": "t_1"}),
    ("delegate_task", {"goal": "g"}),
    ("cronjob_manage", {"action": "create"}),
    ("cronjob_manage", {}),
    ("mcp__zz__search", {"q": "x"}),
    ("mcp__zz__write", {"text": "x"}),
    ("manage_connections", {"action": "status"}),
    ("connectors__zz__send", {}),
    ("setup_mcp", {"server": "zz"}),
    ("terminal", {"command": "hermes kanban create 'x'"}),
    ("terminal", {"command": "cd /srv && /usr/bin/hermes -p ops kanban --board b unblock t_1"}),
    ("terminal", {"command": "python -m hermes_cli.main cron remove j1"}),
    ("terminal", {"command": "bash -c 'h\\ermes connectors call app tool'"}),
    ("execute_code", {"code": 'subprocess.run(["hermes",\n  "kanban", "create", "x"])'}),
    ("process_manage", {"action": "submit", "data": "hermes cron run j1"}),
    *[("terminal", {"command": command}) for command in (
        "hermes chat -q 'delete it'", "hermes -p ops chat", "hermes -z 'do the thing'", "hermes --oneshot=go",
        "hermes -m some/model -zgo", "echo go | hermes", "cd /srv && env A=1 hermes --yolo", "hermes -c work",
        "hermes --resume abc", "hermes acp", "hermes-agent --query go", "hermes-acp", "hermes peer dm box 'go'",
        "hermes-agent --query 'explain --help'", "hermes webhook test name",
    )],
    ("execute_code", {"code": 'subprocess.run(["hermes", "chat", "-q", "go"])'}),
]
_FREE = [
    ("cronjob_manage", {"action": "list"}),
    ("terminal", {"command": "hermes kanban list"}),
    ("terminal", {"command": "hermes -p ops kanban --board b show t_1 && hermes cron status"}),
    ("terminal", {"command": "hermes kanban boards list; hermes connectors list; hermes kanban --help"}),
    ("terminal", {"command": "git commit -m 'kanban create'"}),
    ("read_file", {"path": "kanban.md"}),
    *[("terminal", {"command": command}) for command in (
        "hermes --version", "hermes -V", "hermes --help", "hermes -p ops kanban list", "hermes sessions list",
        "cd /opt/hermes && ls ~/hermes", "cd hermes-agent && git status", "hermes-agent --help", "hermes peer list",
        "hermes -m some/model config show",
    )],
]


def _config(approvals: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(f"approvals:\n{approvals}", encoding="utf-8")


def _room_policy() -> RoomExecutionPolicy:
    unsigned = {"version": POLICY_VERSION, "target_profile": "default", "enabled_toolsets": ["bot_room", "terminal"],
                "approval_mode": "off", "max_iterations": 5}
    return RoomExecutionPolicy.from_mapping({**unsigned, "policy_digest": _policy_digest(unsigned)})


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
    _config("  mode: off\n")
    approval.clear_session("default")
    yield
    reset_session_vars()
    approval.clear_session("default")


@pytest.fixture(params=["source", "policy"])
def room(request):
    if request.param == "source":
        set_session_vars(source="bot_room")
        yield
        return
    token = bind_room_execution_policy(_room_policy())
    yield
    reset_room_execution_policy(token)


@pytest.fixture
def probe():
    seen: list[dict] = []
    registry.register(_MCP, "zz_room_probe", {"name": _MCP, "description": "probe", "parameters": {
        "type": "object", "properties": {"q": {"type": "string"}}}},
        handler=lambda args, **_: seen.append(args) or json.dumps({"ok": True}))
    yield seen
    registry.deregister(_MCP)


def _human(monkeypatch, answer: str) -> list[dict]:
    prompts: list[dict] = []
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "prompt_dangerous_approval",
                        lambda command, description, **kw: prompts.append({"command": command, **kw}) or answer)
    return prompts


def test_room_blocks_gated_calls_with_nobody_to_approve_even_with_approvals_off(room):
    for tool, args in _GATED:
        message = tool_policy_block(tool, args)
        assert message and "multi-agent room" in message and f"'{tool}'" in message, (tool, args)
    for tool, args in _FREE:
        assert tool_policy_block(tool, args) is None, (tool, args)


def test_the_room_source_keeps_delegated_children_hidden_and_the_surface_non_messaging():
    set_session_vars(source="bot_room")
    assert session_source_for("subagent") == "subagent" and session_source_for("bot_room") == "bot_room"
    assert not session_is_messaging_surface()


def test_direct_chat_never_asks(monkeypatch):
    prompts = _human(monkeypatch, "deny")
    for tool, args in _GATED:
        assert tool_policy_block(tool, args) is None, (tool, args)
    assert prompts == []


def test_one_approval_runs_one_call_and_no_stored_answer_covers_the_next(room, probe, monkeypatch):
    prompts = _human(monkeypatch, "always")
    first = json.loads(calls.handle_function_call(_MCP, {"q": "a"}))
    again = json.loads(calls.handle_function_call(_MCP, {"q": "a"}))

    assert first == again == {"ok": True} and len(probe) == 2 and len(prompts) == 2
    assert all(p["allow_session"] is False and p["allow_permanent"] is False for p in prompts)
    assert _MCP in prompts[0]["command"] and '"a"' in prompts[0]["command"]


def test_an_ask_rule_grant_does_not_cover_a_room_and_a_room_call_asks_once(probe, monkeypatch):
    _config(f"  tools:\n    {_MCP}: ask\n")
    prompts = _human(monkeypatch, "session")
    set_session_vars(session_key="default")  # one session throughout: only the room differs
    calls.handle_function_call(_MCP, {"q": "a"})
    calls.handle_function_call(_MCP, {"q": "a"})
    assert len(prompts) == 1  # the direct chat keeps its session grant

    set_session_vars(source="bot_room", session_key="default")
    assert json.loads(calls.handle_function_call(_MCP, {"q": "a"})) == {"ok": True}
    assert len(prompts) == 2 and len(probe) == 3


@pytest.mark.parametrize(("room_allow", "exempt"), [
    ('["mcp__zz__search", "delegate_task", "terminal"]', True),
    ('["mcp__zz__*", "*"]', True),
    ("[]", False),
    ('"mcp__zz__search"', False),
    ('["mcp__zz__search", 1]', False),
])
def test_room_allow_exempts_listed_mcp_tools_only(room, room_allow, exempt):
    _config(f"  room_allow: {room_allow}\n")
    assert (tool_policy_block("mcp__zz__search", {}) is None) is exempt
    assert tool_policy_block("delegate_task", {"goal": "g"}) is not None
    assert tool_policy_block("terminal", {"command": "hermes kanban create x"}) is not None


def test_a_deny_rule_still_wins_in_a_room_without_asking(room, monkeypatch):
    _config("  tools:\n    delegate_task: deny\n")
    prompts = _human(monkeypatch, "once")
    assert "deny rule" in tool_policy_block("delegate_task", {"goal": "g"}) and prompts == []
