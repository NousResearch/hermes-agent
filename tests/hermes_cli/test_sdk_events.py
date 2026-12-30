"""Close reasons, steer drains, approval tool names and clarify questions reach SDK subscribers."""

import json

import pytest

from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results
from agent.interrupt_control import InterruptControlMixin
from agent.turn_iteration_prep import _deliver_pending_steer_at_tool_tail
from approval import gate
from hermes_cli import lifecycle, plugins
from tools.calls import handle_function_call
from tools.clarify_tool import clarify_tool
from tui_gateway import server

_OBSERVER = """
import json
from hermes_sdk import Plugin
from hermes_sdk.hooks import RequestApproval, approval, input, session, tool, turn
plugin = Plugin()
log = []

@plugin.on(session.close)
def closed(ctx, event):
    log.append(["close", event.session_id, event.reason])

@plugin.on(turn.steer_drained)
def steered(ctx, event):
    log.append(["steer", event.session_id, event.turn_id, event.platform, event.stage, event.text])

@plugin.on(tool.before_call)
def ask(ctx, event):
    if event.tool_name == "guarded":
        return RequestApproval("Run guarded?")

@plugin.on(approval.requested)
def asked(ctx, event):
    log.append(["approval", event.tool_name, event.tool_call_id])

@plugin.on(input.requested)
def waiting(ctx, event):
    if event.kind == "clarify":
        log.append(["clarify", event.questions])

@plugin.tool
def guarded():
    return "ran"

@plugin.tool
def read_log():
    return json.dumps(log)
"""

_SECRET = "sk-proj-" + "synthetic-test-only-" * 4


class _Agent(InterruptControlMixin):
    session_id = "chat"
    platform = "cli"
    _current_turn_id = "turn-7"


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_native_moments_reach_typed_subscribers(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    folder = tmp_path / "plugins" / "observer"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: observer\nversion: 1.0.0\ndescription: Events\n")
    (folder / "__init__.py").write_text(_OBSERVER)
    (tmp_path / "config.yaml").write_text(
        f"approvals:\n  mode: manual\nplugins:\n  enabled: [observer]\n  isolation: {mode}\n")
    plugins.discover_plugins(force=True)
    assert not plugins.get_plugin_manager().failed_loads()
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", lambda *a, **k: "once")
    finalize = vars(server)["_finalize_session"]
    try:
        finalize({"session_key": "tui-exit"}, end_reason="tui_shutdown")
        finalize({"session_key": "tui-idle"}, end_reason="idle_timeout")
        lifecycle.finalize_session(session_id="cli-new", platform="cli", reason="session_boundary")
        lifecycle.finalize_session(session_id="tui-resumed", platform="tui", reason="superseded_by_resume")

        agent = _Agent()
        agent.steer("use staging")
        tail = [{"role": "tool", "content": "done", "tool_call_id": "c1"}]
        apply_pending_steer_to_tool_results(agent, tail, 1)
        agent.steer("skip tests")
        _deliver_pending_steer_at_tool_tail(agent, [{"role": "tool", "content": "done", "tool_call_id": "c2"}])

        assert handle_function_call("guarded", {}, session_id="chat", tool_call_id="call-1") == "ran"
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        handle_function_call("terminal", {"command": f"rm -rf '{scratch.as_posix()}'"}, session_id="chat", tool_call_id="call-2")
        assert not scratch.exists()
        reply = clarify_tool(
            [{"question": f"Deploy with {_SECRET}?", "choices": ["yes", f"no, rotate {_SECRET}"]}],
            callback=lambda shown: {"answers": {"q0": "yes"}, "outcome": "answered"},
        )
        assert json.loads(reply)["responses"][0]["user_response"] == "yes"

        log = json.loads(handle_function_call("read_log", {}, session_id="chat"))
    finally:
        plugins.get_plugin_manager().unload()

    assert log[:4] == [
        ["close", "tui-exit", "shutdown"],
        ["close", "tui-idle", "expired"],
        ["close", "cli-new", "new_session"],
        ["close", "tui-resumed", "closed"],
    ]
    assert log[4:8] == [
        ["steer", "chat", "turn-7", "cli", "after_tools", "use staging"],
        ["steer", "chat", "turn-7", "cli", "before_request", "skip tests"],
        ["approval", "guarded", "call-1"],
        ["approval", "terminal", "call-2"],
    ]
    (kind, questions), = log[8:]
    assert kind == "clarify" and _SECRET not in json.dumps(questions)
    assert [(q["id"], q["multi_select"], len(q["choices"])) for q in questions] == [("q0", False, 2)]
    assert questions[0]["choices"][0] == "yes" and questions[0]["question"].startswith("Deploy with sk-")
