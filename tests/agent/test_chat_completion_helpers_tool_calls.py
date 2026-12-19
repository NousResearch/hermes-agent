"""Slot assignment of streamed tool-call deltas whose id changes at a reused index."""

from types import SimpleNamespace

import run_agent
from agent import chat_completion_helpers as helpers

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


def test_chunk_with_held_back_text_and_initial_tool_call_keeps_tool_name(monkeypatch):
    """#158731: a chunk carrying held-back text and the first tool_calls delta must not drop the tool name."""
    agent = run_agent.AIAgent(
        api_key="test-key", base_url="http://127.0.0.1:1/v1", model="gpt-4o", provider="custom",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], max_iterations=1,
    )
    call = helpers._StreamingCall(agent, {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, None)

    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(
                    content="data:",
                    tool_calls=[SimpleNamespace(
                        index=0, id="call_1",
                        function=SimpleNamespace(name="terminal", arguments='{"command": '),
                    )],
                ),
                finish_reason=None,
            )],
            usage=None, model="m", id="resp_1",
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    tool_calls=[SimpleNamespace(
                        index=0, id=None,
                        function=SimpleNamespace(name=None, arguments='"ls"}'),
                    )],
                ),
                finish_reason="tool_calls",
            )],
            usage=None, model="m", id="resp_1",
        ),
    ]

    monkeypatch.setattr(call, "_open_chat_stream", lambda kwargs: iter(chunks))
    response = call._call_chat_completions(0)
    assert response is not None
    tool_calls = response.choices[0].message.tool_calls
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "terminal"
    assert tool_calls[0].function.arguments == '{"command": "ls"}'
