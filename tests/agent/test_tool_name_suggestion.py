"""A tool name that is only *close* to an offered tool is suggested, never executed.

``repair_tool_call`` still restores spelling variants of the same name (case, separators,
CamelCase, ``_tool`` suffixes; ``test_repair_tool_call_name.py``). A merely similar name (a typo,
a sibling, an inverse operation) takes the ordinary unknown-tool path: the model gets the error
with a "Did you mean" hint and issues the call itself, and the rest of its batch still runs.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import repair_tool_call
from agent.conversation_loop import _invalid_tool_name_error_content
from agent.turn_tool_validation import validate_tool_calls
from tools.registry import registry


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    import hermes_cli.observability.shared_metrics_model as metrics

    monkeypatch.setattr(metrics, "record_tool_call_quality", lambda *a, **k: None)


def _tool_call(call_id, name, arguments="{}"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _agent(valid):
    agent = SimpleNamespace(
        valid_tool_names=set(valid), log_prefix="", _invalid_tool_retries=0, _invalid_json_retries=0,
        _uniquify_tool_call_ids=lambda calls, taken=(): None,
        _vprint=lambda *a, **k: None, _buffer_vprint=lambda *a, **k: None, _flush_status_buffer=lambda: None,
        _build_assistant_message=lambda message, finish_reason: {"role": "assistant", "content": ""},
        _persist_session=lambda *a: None, _cleanup_task_resources=lambda *a: None,
    )
    agent._repair_tool_call = lambda name: repair_tool_call(agent, name)  # the real repair step
    return agent


def _validate(agent, tool_calls, messages):
    return validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=tool_calls), "tool_calls",
        messages=messages, conversation_history=[], api_call_count=1, effective_task_id="t1",
    )


@pytest.mark.parametrize("offered, emitted, expected", [
    # Not a Hermes tool at all: the hint names the one close available tool.
    ({"probe"}, "probes", "does not exist. Did you mean `probe`?"),
    ({"web_search", "search_files"}, "search_web", "does not exist. Did you mean `web_search`?"),
    # Two names equally close: no hint, since naming either would be an arbitrary pick.
    ({"probe_a", "probe_b"}, "probe", "does not exist. Available tools:"),
    # A real Hermes tool this session does not offer: never steered to the sibling (an inverse,
    # another medium, a shell) that a 0.7 similarity guess used to run.
    ({"kanban_unblock"}, "kanban_block", "does not exist in this session. Available tools:"),
    ({"video_generate"}, "image_generate", "does not exist in this session. Available tools:"),
    ({"terminal"}, "read_terminal", "does not exist in this session. Available tools:"),
])
def test_a_near_miss_name_is_never_run_as_another_tool(monkeypatch, offered, emitted, expected):
    registered = offered | {"read_file", "kanban_block", "image_generate", "read_terminal"}
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: sorted(registered))
    agent, messages = _agent(offered | {"read_file"}), []
    good, near = _tool_call("c1", "read_file", '{"path": "a"}'), _tool_call("c2", emitted)

    verdict = _validate(agent, [good, near], messages)
    content = _invalid_tool_name_error_content(near.function.name, agent.valid_tool_names)

    assert verdict.action == "ok" and verdict.mixed_invalid_batch is True  # the valid call still runs
    assert (good.function.name, near.function.name) == ("read_file", emitted)  # never rewritten
    assert f"Tool '{emitted}' {expected}" in content
    assert content.count("Did you mean") == ("Did you mean" in expected)


def test_a_withheld_tool_is_reported_missing_not_steered_to_a_sibling(monkeypatch):
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: ["kanban_link", "kanban_list"])
    agent, messages = _agent({"kanban_link"}), []
    call = _tool_call("c1", "kanban_list")

    verdict = _validate(agent, [call], messages)

    assert verdict.action == "continue" and call.function.name == "kanban_list"
    assert "Tool 'kanban_list' does not exist in this session." in messages[-1]["content"]
    assert "Did you mean" not in messages[-1]["content"]
