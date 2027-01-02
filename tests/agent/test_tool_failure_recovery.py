"""An echoed failed-turn boundary after tools must not end a turn as a successful answer."""
import json
import os
from pathlib import Path

import pytest

from agent.tool_guardrails import recovery_blocker
from run_agent import AIAgent
from session_rules.turns import PARTIAL_FAILED_TURN_NOTICE as NOTICE
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home


def _agent(server, shown):
    write_hermes_home(Path(os.environ["HERMES_HOME"]), server.base_url)
    agent = AIAgent(base_url=server.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["file"])
    agent.stream_delta_callback = shown.append
    return agent


def _read(path):
    return ToolCall("read_file", {"path": str(path)})


def test_echo_recovers_with_changed_read_without_publishing_the_echo(tmp_path):
    original, corrected = tmp_path / "missing", tmp_path / "receipt"
    corrected.write_text("receipt 42")
    answer = "The receipt number is 42."
    shown = []
    with FakeLLMServer([_read(original), Text(NOTICE, chunk_chars=3), _read(corrected), Text(answer)]) as server:
        agent = _agent(server, shown)
        result = agent.run_conversation("Find the receipt number.")
        requests = server.main_requests()
    assert result["final_response"] == answer
    assert "".join(filter(None, shown)).strip() == answer
    assert len(requests) == 4
    assert requests[1]["messages"][:-1] == requests[2]["messages"][:-1]
    assert requests[2]["messages"][-1]["role"] == "tool"
    assert "read-only" in requests[2]["messages"][-1]["content"]
    assert requests[1]["messages"][-1] == requests[3]["messages"][len(requests[1]["messages"]) - 1]
    assert NOTICE not in str(result["messages"])
    assert "read-only calls" not in str(result["messages"])
    assert "receipt 42" in requests[3]["messages"][-1]["content"]
    assert [row["role"] for row in result["messages"]][-5:] == ["assistant", "tool", "assistant", "tool", "assistant"]


@pytest.mark.parametrize("followup", ["echo", "repeat", "write", "mixed", "limit", "bridge", "shell", "code"])
def test_recovery_stops_without_replaying_effects(tmp_path, followup):
    missing, target = tmp_path / "missing", tmp_path / "never-written"
    write = ("write_file", {"path": str(target), "content": "unexpected"})
    attempts = {
        "echo": [Text(NOTICE)],
        "repeat": [_read(missing)],
        "write": [ToolCall(*write)],
        "bridge": [ToolCall("tool_call", {"calls": [{"name": write[0], "arguments": write[1]}]})],
        "shell": [ToolCall("terminal", {"command": "echo unsafe"})],
        "code": [ToolCall("execute_code", {"code": "print(123)"})],
        "mixed": [ToolCall("read_file", {"path": str(tmp_path / "another")}, parallel=[write])],
        "limit": [_read(tmp_path / str(n)) for n in range(3)],
    }[followup]
    shown = []
    with FakeLLMServer([_read(missing), Text(NOTICE), *attempts]) as server:
        agent = _agent(server, shown)
        result = agent.run_conversation("Check the receipt.")
        assert len(server.main_requests()) == 2 + len(attempts)
    assert not target.exists()
    assert result["failed"] and not result["completed"] and not result["failure_retryable"]
    assert result["turn_exit_reason"] == "tool_failure_recovery_stopped"
    assert NOTICE not in str(result["messages"])
    assert NOTICE not in "".join(filter(None, shown))
    assert sum(m["role"] == "tool" for m in result["messages"]) == (3 if followup == "limit" else 1)

@pytest.mark.parametrize("receipt", [
    {"policy_stop": True}, {"declined": True}, {"status": "pending_approval"},
    {"error": "BLOCKED: private"}, {"status_code": 403}, {"status_code": 429},
    {"status": "timeout"}, {"status": "interrupted"}, {"tool_in_flight": "submit"},
    {"effect_disposition": "partial"}, {"effect_disposition": "unknown"},
])
def test_any_unsettled_or_refused_sibling_stops_recovery(receipt):
    rows = [{"role": "tool", "content": json.dumps(receipt)}, {"role": "tool", "content": '{"ok": true}'}]
    notice = recovery_blocker(rows)
    assert notice and "private" not in notice
    assert recovery_blocker([*rows, {"role": "user"}, {"role": "tool", "content": '{"error":"missing"}'}]) is None
    assert recovery_blocker([{"role": "tool", "content": "no receipt", "effect_disposition": "unknown"}])


@pytest.mark.parametrize("kind", ["quoted", "explained", "disabled", "no-tools"])
def test_real_answers_and_opt_out_are_preserved(tmp_path, kind):
    answer = NOTICE + " is the message you saw." if kind == "explained" else NOTICE
    request = "Repeat this exactly: " + NOTICE if kind == "quoted" else "Check the receipt."
    steps = [] if kind == "no-tools" else [_read(tmp_path / "missing")]
    shown = []
    with FakeLLMServer([*steps, Text(answer, chunk_chars=5)]) as server:
        agent = _agent(server, shown)
        agent._stall_guards = kind != "disabled"
        result = agent.run_conversation(request)
        assert len(server.main_requests()) == len(steps) + 1
    assert result["final_response"] == answer
    assert "".join(filter(None, shown)).strip() == answer


def test_denied_result_never_prompts_a_workaround(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.calls.handle_function_call", lambda *a, **kw: json.dumps(
        {"error": "BLOCKED: private details", "policy_stop": True}))
    shown = []
    with FakeLLMServer([_read(tmp_path / "blocked"), Text(NOTICE)]) as server:
        agent = _agent(server, shown)
        result = agent.run_conversation("Check the receipt.")
        assert len(server.main_requests()) == 2
    assert result["failed"] and not result["failure_retryable"]
    assert "approval" in result["final_response"]
    assert "private details" not in result["final_response"]


def test_recovery_does_not_repeat_a_completed_write_or_limit_the_next_turn(tmp_path):
    receipt = tmp_path / "receipt"
    other = tmp_path / "other"
    create = ToolCall("write_file", {"path": str(receipt), "content": "first"})
    replace = ToolCall("write_file", {"path": str(receipt), "content": "second"})
    next_turn = ToolCall("write_file", {"path": str(other), "content": "new"})
    with FakeLLMServer([create, Text(NOTICE), replace, next_turn, Text("Saved.")]) as server:
        agent = _agent(server, [])
        first = agent.run_conversation("Save a receipt.")
        assert first["failed"] and receipt.read_text().strip() == "first"
        second = agent.run_conversation("Now save another file.", conversation_history=first["messages"])
    assert second["completed"] and other.read_text().strip() == "new"
