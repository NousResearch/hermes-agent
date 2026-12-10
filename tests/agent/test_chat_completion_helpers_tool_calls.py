"""Slot assignment of streamed tool-call deltas whose id changes at a reused index."""

from types import SimpleNamespace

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


def test_accumulator_reports_argument_fragments_in_order_without_changing_final_calls():
    seen = []
    acc = _ToolCallAccumulator(
        on_arguments_delta=lambda index, call_id, tool_name, fragment: seen.append(
            (index, call_id, tool_name, fragment)
        )
    )
    acc.feed(SimpleNamespace(
        index=2, id=None, function=SimpleNamespace(name=None, arguments='{"title":')
    ))
    acc.feed(SimpleNamespace(
        index=2, id="call-1", function=SimpleNamespace(name="show_blocks", arguments='"Live"}')
    ))

    assert seen == [
        (2, None, None, '{"title":'),
        (2, "call-1", "show_blocks", '"Live"}'),
    ]
    assert [(entry["function"]["name"], entry["function"]["arguments"])
            for entry in acc.materialize().values()] == [("show_blocks", '{"title":"Live"}')]


def test_accumulator_notifies_when_name_arrives_after_argument_bytes():
    seen = []
    acc = _ToolCallAccumulator(
        on_arguments_delta=lambda index, call_id, tool_name, fragment: seen.append(
            (index, call_id, tool_name, fragment)
        )
    )
    acc.feed(SimpleNamespace(index=0, id="call-late", function=SimpleNamespace(name=None, arguments='{"x":')))
    acc.feed(SimpleNamespace(index=0, id="call-late", function=SimpleNamespace(name="show_blocks", arguments=None)))

    assert seen == [
        (0, "call-late", None, '{"x":'),
        (0, "call-late", "show_blocks", ""),
    ]
