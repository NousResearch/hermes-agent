"""Malformed JSON in one call of a batch is judged by that call's id, never by its tool name.

Two ``read_file`` calls share a name; only one carries broken arguments. The broken call gets
its own error result, the well-formed read still runs exactly once, and a batch holding a
side-effecting sibling (a write) is retried whole so the write is never run from a response
the model must re-issue.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _StreamingCall
from agent.turn_tool_validation import validate_tool_calls
from tests.agent import test_empty_tool_name_loop_dampening as loop_harness

# Real AIAgent against an in-process OpenAI-compatible endpoint, isolated HERMES_HOME.
agent_env = loop_harness.agent_env
_batch_tc_resp, _text_resp = loop_harness._batch_tc_resp, loop_harness._text_resp


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    import hermes_cli.observability.shared_metrics_model as metrics

    monkeypatch.setattr(metrics, "record_tool_call_quality", lambda *a, **k: None)


def _call(call_id, name, arguments):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _agent(retries=0):
    return SimpleNamespace(
        valid_tool_names={"read_file", "write_file"}, log_prefix="", _invalid_tool_retries=0,
        _invalid_json_retries=retries, _malformed_args_recoveries=0,
        _uniquify_tool_call_ids=lambda calls, taken=(): None,
        _repair_tool_call=lambda name: None,
        _vprint=lambda *a, **k: None, _buffer_vprint=lambda *a, **k: None, _flush_status_buffer=lambda: None,
        _build_assistant_message=lambda message, finish_reason: {"role": "assistant", "content": ""},
        _persist_session=lambda *a: None, _cleanup_task_resources=lambda *a: None,
    )


def _validate(agent, calls, messages, finish_reason="tool_calls"):
    return validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=calls), finish_reason,
        messages=messages, conversation_history=[], api_call_count=1, effective_task_id="t1",
    )


def test_malformed_read_is_isolated_by_id_and_its_sibling_read_runs_once(agent_env, tmp_path, monkeypatch):
    agent, handler = agent_env
    monkeypatch.setenv("HOME", str(tmp_path))  # the file backend's install facts stay off the real home
    # A complete (non-streamed) answer: a dropped stream's broken args are fenced as truncation upstream.
    agent._disable_streaming = agent._disable_streaming_seed = True
    target = tmp_path / "a.txt"
    target.write_text("sibling-read-ok\n")
    handler.response_queue.append(_batch_tc_resp([
        ("read_file", json.dumps({"path": str(target)})),
        ("read_file", '{"path": b.txt}'),
    ]))
    handler.response_queue.append(_text_resp("done"))

    result = agent.run_conversation("read both", conversation_history=[], task_id="t")

    # One provider round for the tools (no whole-answer retry), then the final answer;
    # results keep emitted order and each id gets its own outcome.
    assert sum(1 for r in handler.captured_requests if "messages" in r) == 2
    results = {m["tool_call_id"]: m["content"] for m in result["messages"] if m.get("role") == "tool"}
    assert list(results) == ["call_0", "call_1"]
    assert "sibling-read-ok" in results["call_0"]
    assert "tool was not executed" in results["call_1"] and "sibling-read-ok" not in results["call_1"]


def test_read_only_batch_cut_at_the_output_cap_is_not_dispatched():
    good = _call("call_good", "read_file", '{"path": "a.txt"}')
    bad = _call("call_bad", "read_file", '{"path": b.txt}')

    # Same read-only batch, but the provider reported a length cutoff: nothing runs from it.
    assert _validate(_agent(), [good, bad], [], finish_reason="length").action == "continue"

    # A finished stream hands a whole-but-broken call on unchanged instead of stamping the
    # answer a length cutoff; a call cut mid-value is still fenced as one.
    def streamed(arguments):
        acc = {0: {"id": "call_bad", "type": "function", "function": {"name": "read_file", "arguments": arguments}}}
        calls, truncated = _StreamingCall._assemble_tool_calls(acc, "tool_calls")
        return calls[0].function.arguments, truncated

    assert streamed('{"path": b.txt}') == ('{"path": b.txt}', False)
    assert streamed('{"path": "b.t')[1] is True


def test_write_sibling_is_never_run_and_recovery_pairs_errors_by_id():
    write = _call("call_w", "write_file", '{"path": "x", "content": "y"}')
    good = _call("call_good", "read_file", '{"path": "a.txt"}')
    bad = _call("call_bad", "read_file", '{"path": "b.txt",}')

    # A side-effecting sibling keeps the whole-answer retry: nothing dispatches.
    retry = _validate(_agent(), [write, good, bad], [])
    assert retry.action == "continue"

    # Retries exhausted: one result per call, paired by id, the error only on the broken one.
    messages: list = []
    recovery = _validate(_agent(retries=2), [write, good, bad], messages)
    assert recovery.action == "continue"
    results = {m["tool_call_id"]: m["content"] for m in messages if m.get("role") == "tool"}
    assert list(results) == ["call_w", "call_good", "call_bad"]
    # The complaint rides next to the bad call and names its tool (#125368 informed re-ask).
    assert results["call_bad"].startswith("Error: Invalid JSON arguments for 'read_file'.")
    assert results["call_good"].startswith("Skipped:") and results["call_w"].startswith("Skipped:")


def test_context_engine_owned_sibling_keeps_whole_answer_retry():
    # A context engine can own a registry-read-only name like web_search; treat it as
    # potentially effectful so a malformed sibling keeps the whole-answer retry.
    agent = _agent()
    agent.valid_tool_names.add("web_search")
    agent._context_engine_tool_names = {"web_search"}
    good = _call("call_ce", "web_search", '{"query": "hermes"}')
    bad = _call("call_bad", "read_file", '{"path": "b.txt",}')
    assert _validate(agent, [good, bad], []).action == "continue"
