"""Slot assignment of streamed tool calls with reused or missing indices."""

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


def test_indexless_fragments_continue_a_lone_nonzero_call():
    acc = _ToolCallAccumulator()
    acc.feed(SimpleNamespace(index=4, id="a", function=SimpleNamespace(name="read_file", arguments='{"pa')))
    acc.feed(SimpleNamespace(function=SimpleNamespace(arguments='th":"')))
    acc.feed(SimpleNamespace(index=None, id="fresh", function=SimpleNamespace(arguments='notes"}')))
    assert [(e["id"], e["function"]["arguments"]) for e in acc.materialize().values()] == [
        ("fresh", '{"path":"notes"}'),
    ]


def test_indexless_names_without_ids_split_only_at_call_boundaries():
    for name, args in (("terminal", '{"command":"pwd"}'), ("read_file", '{"path":"other"}')):
        acc = _ToolCallAccumulator()
        acc.feed(SimpleNamespace(index=4, id="a", function=SimpleNamespace(arguments='{"pa')))
        # The first name can arrive late and repeat while arguments are open.
        acc.feed(SimpleNamespace(function=SimpleNamespace(name="read_file", arguments='th":"')))
        acc.feed(SimpleNamespace(function=SimpleNamespace(name="read_file", arguments='notes"}')))
        acc.feed(SimpleNamespace(function=SimpleNamespace(name=name, arguments=args)))
        assert [e["function"] for e in acc.materialize().values()] == [
            {"name": "read_file", "arguments": '{"path":"notes"}'},
            {"name": name, "arguments": args},
        ]


def test_indexless_repeated_ids_resume_their_own_slots_without_redirecting_indexed_tails():
    # A and B can share a raw index, but an ID-only continuation of A must not
    # steal the next explicitly indexed fragment of B.
    for first_index, second_index in ((0, 0), (0, 4), (0, None), (4, None)):
        acc = _ToolCallAccumulator()
        for index, call_id, name, args in (
            (first_index, "a", "read_file", '{"path":"'),
            (second_index, "b", "terminal", '{"command":"'),
            (None, "a", None, 'notes'),
            (None, "b", None, "ls"),
            (None, "a", None, '"}') if first_index == 0 else (first_index, None, None, '"}'),
            (second_index, None, None, '"}'),
        ):
            acc.feed(SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=args)))
        assert [(e["id"], e["function"]["arguments"]) for e in acc.materialize().values()] == [
            ("a", '{"path":"notes"}'),
            ("b", '{"command":"ls"}'),
        ]


def test_ambiguous_indexless_fragments_keep_the_index_zero_fallback():
    # Open the nonzero slot first: picking the first matching ID or the first
    # active stream would send the continuation to the wrong call.
    for tail_id in ("duplicate", None):
        acc = _ToolCallAccumulator()
        for index, call_id, args in ((3, "duplicate", "{}"), (0, "duplicate", "{"), (None, tail_id, "}")):
            acc.feed(SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(arguments=args)))
        assert [entry["function"]["arguments"] for entry in acc.materialize().values()] == ["{}", "{}"]
