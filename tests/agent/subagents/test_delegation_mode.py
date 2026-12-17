"""/delegation explicit: the model's unrequested delegate_task calls are refused at dispatch."""
import json
from types import SimpleNamespace

import pytest

from agent.subagents import delegation_mode
from run_agent import AIAgent


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr("agent.subagents.spawn.delegate_task", lambda **kw: calls.append(kw) or '{"ok": true}')
    monkeypatch.setattr(delegation_mode, "_modes", {})
    return calls


def _dispatch(user_text, args, key="chat-a"):
    agent = SimpleNamespace(_gateway_session_key=key, _delegate_depth=0, _delegation_request_text=user_text)
    return AIAgent._dispatch_delegate_task(agent, args)


def test_explicit_mode_refuses_unrequested_spawn_but_keeps_requested_and_control(spawned):
    goal = {"goal": "audit the repo"}
    assert _dispatch("fix the bug", goal) == '{"ok": true}'  # default auto: unchanged
    delegation_mode.handle_command("chat-a", "explicit")

    refused = json.loads(_dispatch("fix the bug", goal))
    assert "explicit-only" in refused["error"] and len(spawned) == 1  # no subagent started
    assert _dispatch("fix the bug", {"action": "list"}) == '{"ok": true}'  # control still works
    assert _dispatch("please use subagents for this", goal) == '{"ok": true}'
    assert _dispatch("fix the bug", goal, key="chat-b") == '{"ok": true}'  # other chats unaffected
    assert len(spawned) == 4

    delegation_mode.handle_command("chat-a", "auto")
    assert _dispatch("fix the bug", goal) == '{"ok": true}'


def test_slash_handler_reports_and_validates_mode(spawned):
    assert "auto (default)" in delegation_mode.handle_command("k", "")
    assert "explicit" in delegation_mode.handle_command("k", "explicit")
    assert delegation_mode.get_mode("k") == "explicit"
    assert delegation_mode.handle_command("k", "sometimes").startswith("Usage:")
    assert delegation_mode.get_mode("k") == "explicit"
