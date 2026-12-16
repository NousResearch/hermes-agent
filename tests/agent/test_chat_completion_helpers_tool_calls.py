"""Streamed tool-call slot and function-name assembly (regression for #170599)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.chat_completion_helpers_tool_calls import _ToolCallAccumulator


def _calls(*deltas):
    acc = _ToolCallAccumulator()
    for tc_id, name, args in deltas:
        acc.feed(SimpleNamespace(index=0, id=tc_id, function=SimpleNamespace(name=name, arguments=args)))
    return [(e["function"]["name"], e["function"]["arguments"]) for _, e in sorted(acc.materialize().items())]


def test_nameless_fragments_with_fresh_ids_stay_one_call():
    # LM Studio / Kimi: fresh id on every argument fragment, name only on the first (#5254).
    assert _calls(
        ("701601222", "terminal", ""),
        ("tool-call-1", None, '{"com'),
        ("tool-call-2", None, 'mand": '),
        ("tool-call-3", None, '"ls"}'),
    ) == [("terminal", '{"command": "ls"}')]


def test_same_name_fresh_id_splits_only_after_complete_arguments():
    # A name resent on each fragment continues the call (MiniMax); a same-name delta after
    # closed arguments is a second parallel call (Ollama), even when the first is only repairable
    # JSON (trailing comma) or has brackets inside a string; a different name always splits.
    assert _calls(
        ("mm-1", "terminal", '{"command": '),
        ("mm-2", "terminal", '"echo \\"}{\\""}'),
        ("mm-3", "terminal", '{"command": "pwd",}'),
        ("mm-4", "terminal", '{"command": "ls"}'),
        ("mm-5", "read_file", "{}"),
    ) == [
        ("terminal", '{"command": "echo \\"}{\\""}'),
        ("terminal", '{"command": "pwd",}'),
        ("terminal", '{"command": "ls"}'),
        ("read_file", "{}"),
    ]


def test_fragmented_function_name_deltas_concatenate():
    assert _calls(
        ("call_1", "todo_", ""),
        ("call_1", "list", '{"todos":[{"content":"x","status":"pending"}]}'),
    ) == [("todo_list", '{"todos":[{"content":"x","status":"pending"}]}')]


def test_repeated_full_function_name_is_not_duplicated():
    assert _calls(
        ("call_1", "todo_list", '{"todos":'),
        ("call_1", "todo_list", "[]}"),
    ) == [("todo_list", '{"todos":[]}')]


def test_later_name_fragments_preserve_overlapping_prefixes():
    assert _calls(
        ("call_1", "l", ""),
        ("call_1", "lama_index", "{}"),
    ) == [("llama_index", "{}")]
    assert _calls(
        ("call_1", "l", ""),
        ("call_1", "l", ""),
        ("call_1", "ama_index", "{}"),
    ) == [("llama_index", "{}")]


@pytest.mark.parametrize("finish_reason", ["tool_calls", None])
def test_tool_notification_waits_for_assembled_name(monkeypatch, finish_reason):
    from run_agent import AIAgent

    events = []

    def chunk(name=None, arguments=None, reason=None):
        tool_calls = []
        if name:
            function = SimpleNamespace(name=name, arguments=arguments)
            tool_calls.append(SimpleNamespace(index=0, id="call_1", function=function))
        choice = SimpleNamespace(
            delta=SimpleNamespace(tool_calls=tool_calls),
            finish_reason=reason,
        )
        return SimpleNamespace(choices=[choice])

    def chunks():
        yield chunk("l")
        events.append("first fragment consumed")
        yield chunk("lama_index", "{}")
        if finish_reason:
            yield chunk(reason=finish_reason)

    client = MagicMock()
    client.chat.completions.create.return_value = chunks()
    monkeypatch.setattr(AIAgent, "_create_request_openai_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(AIAgent, "_close_request_openai_client", lambda *args, **kwargs: None)
    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "chat_completions"
    agent.tool_gen_callback = events.append

    response = agent._interruptible_streaming_api_call({})

    assert events == ["first fragment consumed", "llama_index"]
    assert response.choices[0].message.tool_calls[0].function.name == "llama_index"
