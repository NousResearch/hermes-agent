"""Protected-instruction approval fails closed at once, without asking anyone, where nobody can answer.

``hermes chat -q`` (how kanban spawns every worker), cron and unattended platforms can have the CLI approval
callback registered on the agent thread. The gate used to ask it, block for the full approvals timeout, then
report "timed out" — which reads as a human ignoring a prompt nobody saw. The interactive approve/deny paths
are covered in builtin/files/test_guards.py; the real CLI modal in tests/hermes_cli/test_cli_approval_ui.py.
"""

import json

import pytest


@pytest.fixture(autouse=True)
def _gate_on(monkeypatch):
    from tools.builtin.files import guards
    from tools.terminal_tool import set_approval_callback
    monkeypatch.setattr(guards, "_protected_instruction_config", lambda: (True, []))
    for name in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    set_approval_callback(None)
    yield
    set_approval_callback(None)


@pytest.mark.parametrize("env", [
    {"HERMES_SINGLE_QUERY_SESSION": "1"},
    {"HERMES_CRON_SESSION": "1"},
    {"HERMES_SESSION_PLATFORM": "webhook"},
], ids=["single_query", "cron", "webhook"])
def test_registered_callback_is_never_asked_without_a_user(tmp_path, monkeypatch, env):
    from tools.terminal_tool import set_approval_callback
    from tools.builtin.files.tool import write_file_tool

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    asked = []
    set_approval_callback(lambda command, description, **kw: asked.append(command) or "once")
    target = tmp_path / "SOUL.md"
    res = json.loads(write_file_tool(str(target), "content"))

    assert asked == []
    assert "no interactive user or gateway is present" in res["error"]
    assert "timed out" not in res["error"]
    assert not target.exists()


@pytest.mark.parametrize("mode", ["approve", "deny"])
def test_single_query_mode_never_auto_approves_this_gate(tmp_path, monkeypatch, mode):
    """``approvals.single_query_mode`` governs the dangerous-command gate only: a protected-instruction write
    always needs a live human."""
    from approval import context as approval_context
    from tools.builtin.files.tool import write_file_tool
    from tools.terminal_tool import set_approval_callback

    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: mode)
    asked = []
    set_approval_callback(lambda command, description, **kw: asked.append(command) or "once")
    target = tmp_path / "SOUL.md"
    res = json.loads(write_file_tool(str(target), "content"))

    assert asked == []
    assert "BLOCKED" in res["error"]
    assert not target.exists()


def test_finite_gateway_turn_with_notify_cb_blocks_instead_of_queueing(tmp_path, monkeypatch):
    """A finite/-q turn with a gateway notify callback must return BLOCKED text,
    never queue a prompt (queueing detaches the run with exit 3, "Input required")."""
    from approval import gate
    from approval import gateway_wait as gw
    from approval.context import get_current_session_key
    from tools.builtin.files.tool import write_file_tool

    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    notified = []
    monkeypatch.setattr(gw, "_await_gateway_decision",
                        lambda *a, **k: notified.append(a) or {"resolved": True, "choice": "once"})
    key = get_current_session_key()
    gate.register_gateway_notify(key, lambda *a, **k: notified.append(a))
    try:
        target = tmp_path / "AGENTS.md"
        res = json.loads(write_file_tool(str(target), "content"))
    finally:
        gate.unregister_gateway_notify(key)

    assert notified == []
    assert "BLOCKED" in res["error"] and "Do NOT retry" in res["error"]
    assert not target.exists()


def test_no_user_can_answer_raising_still_blocks(tmp_path, monkeypatch):
    """If the no-user probe itself raises, the write must still be BLOCKED (never approved)."""
    from approval import context as approval_context
    from tools.builtin.files.tool import write_file_tool
    from tools.terminal_tool import set_approval_callback

    def boom():
        raise RuntimeError("probe failed")

    monkeypatch.setattr(approval_context, "_no_user_can_answer", boom)
    asked = []
    set_approval_callback(lambda command, description, **kw: asked.append(command) or "once")
    target = tmp_path / "SOUL.md"
    res = json.loads(write_file_tool(str(target), "content"))

    assert "BLOCKED" in res["error"]
    assert not target.exists()
