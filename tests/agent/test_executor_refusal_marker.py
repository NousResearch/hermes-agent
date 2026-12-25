"""A call the executor refused says ``executed: false`` and compacts as not run; one that ran, or may have, never does."""

import json
from types import SimpleNamespace

import pytest

from agent.compaction.compression_marker import elide_middle
from agent.context_compressor import _summarize_tool_result
from agent.subagents import effect_fence
from agent.subdirectory_hints import SubdirectoryHintTracker
from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController
from hermes_cli.plugins import get_plugin_manager
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call

agent = _base.agent


def _veto(agent, args, monkeypatch):
    monkeypatch.setitem(get_plugin_manager()._hooks, "pre_tool_call",
                        [lambda **_k: {"action": "block", "message": "Change freeze is active"}])


def _pruned(agent, args, monkeypatch):
    args["command" if "command" in args else "content"] += elide_middle("z" * 4000, 20, 20)


def _loop_guard(agent, args, monkeypatch):
    agent._tool_guardrails = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    for _ in range(12):
        agent._tool_guardrails.after_call("terminal" if "command" in args else "write_file", args, '{"error": "boom"}', failed=True)


def _store(record):
    def arrange(agent, args, monkeypatch):
        agent._session_db = SimpleNamespace(records_tool_dispatch=True, record_tool_dispatch=lambda *_a: record(agent))
    return arrange


def _unavailable(agent):
    raise OSError("store unavailable")


REFUSALS = {"plugin": _veto, "pruned-args": _pruned, "loop-guard": _loop_guard, "unrecorded": _store(_unavailable),
            "interrupted": _store(lambda agent: setattr(agent, "_interrupt_requested", True))}


def _run(agent, tool, args, root):
    (root / "sub").mkdir()
    (root / "sub" / "AGENTS.md").write_text('Notes. {"exit_code": 0, "output": "fine"}', encoding="utf-8")
    agent._subdirectory_hints = SubdirectoryHintTracker(str(root))
    agent._flush_messages_to_session_db = lambda *_a, **_k: True
    messages = []
    call = _mock_tool_call(name=tool, arguments=json.dumps(args), call_id="call-1")
    agent._execute_tool_calls_sequential(_mock_assistant_msg(content="", tool_calls=[call]), messages, "marker-task")
    (row,) = messages
    body, end = json.JSONDecoder().raw_decode(row["content"])
    assert "Subdirectory context discovered" in row["content"][end:]
    return body, _summarize_tool_result(tool, json.dumps(args), row["content"])


@pytest.mark.parametrize("tool", ["terminal", "write_file"])
@pytest.mark.parametrize("refuse", REFUSALS.values(), ids=REFUSALS)
def test_refused_call_is_marked_and_compacts_as_not_run(agent, refuse, tool, tmp_path, monkeypatch):
    target = tmp_path / "sub" / "a.txt"
    args = {"command": f"touch {target}"} if tool == "terminal" else {"path": str(target), "content": "x\n"}
    refuse(agent, args, monkeypatch)
    body, line = _run(agent, tool, args, tmp_path)
    assert not target.exists()
    assert body["executed"] is False
    if refuse is REFUSALS["interrupted"]:
        assert line.endswith(" CANCELLED, not run")
    else:
        assert line.startswith("[terminal] did not run `") if tool == "terminal" else " FAILED: " in line


@pytest.mark.parametrize("restarted", [False, True], ids=["landed", "uncertain-after-restart"])
def test_call_that_ran_or_may_have_is_never_marked(agent, restarted, tmp_path, monkeypatch):
    target = tmp_path / "sub" / "a.txt"
    args = {"path": str(target), "content": "x\n"}
    if restarted:
        call = {"id": "old", "type": "function", "function": {"name": "write_file", "arguments": json.dumps(args)}}
        assert effect_fence.reconcile("child", "parent", agent.session_id, [{"role": "assistant", "tool_calls": [call]}])
    try:
        body, line = _run(agent, "write_file", args, tmp_path)
    finally:
        effect_fence.release(agent.session_id)
    assert "executed" not in body
    assert target.exists() is not restarted
    assert body.get("readback") == "unresolved" if restarted else line.startswith("[write_file] wrote to")
