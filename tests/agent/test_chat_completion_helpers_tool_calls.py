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


def test_delta_without_index_continues_the_call_that_has_its_id():
    def calls(*deltas):
        acc = _ToolCallAccumulator()
        for index, tc_id, name, args in deltas:
            acc.feed(SimpleNamespace(index=index, id=tc_id, function=SimpleNamespace(name=name, arguments=args)))
        return [(e["id"], e["function"]["name"], e["function"]["arguments"]) for _, e in sorted(acc.materialize().items())]

    opened = ((0, "a", "read_file", '{"path": '), (1, "b", "terminal", ""))
    assert calls(*opened, (None, "b", None, '{"command": "ls"}'), (None, "a", None, '"notes"}')) == [
        ("a", "read_file", '{"path": "notes"}'), ("b", "terminal", '{"command": "ls"}')]
    # Neither index nor id: index 0, as before. A new call that reuses an id still opens its own.
    assert calls(*opened, (None, None, None, '"notes"}'))[0] == ("a", "read_file", '{"path": "notes"}')
    assert calls((None, "x", "read_file", "{}"), (None, "y", "terminal", "{}"), (None, "x", "read_file", '{"n": 1}')) == [
        ("x", "read_file", "{}"), ("y", "terminal", "{}"), ("x", "read_file", '{"n": 1}')]
