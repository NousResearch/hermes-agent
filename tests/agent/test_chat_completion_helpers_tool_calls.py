"""Slot assignment of streamed tool calls with reused or missing indices."""

from types import SimpleNamespace

from agent.chat_completion_helpers_relay import RelayChatAccumulator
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


def _run_both_consumers(rows):
    acc = _ToolCallAccumulator()
    relay = RelayChatAccumulator()
    for index, call_id, name, args in rows:
        acc.feed(SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=args)))
        tc = {"id": call_id, "function": {"arguments": args}}
        if index is not None:
            tc["index"] = index
        if name:
            tc["function"]["name"] = name
        relay.observe({"choices": [{"delta": {"tool_calls": [tc]}}]})
    chat_out = [(e["id"], e["function"]["name"], e["function"]["arguments"]) for _, e in sorted(acc.materialize().items())]
    relay_out = [
        (e["id"], e["function"]["name"], e["function"]["arguments"])
        for e in relay.finalize()["choices"][0]["message"]["tool_calls"]
    ]
    assert chat_out == relay_out
    return chat_out


def test_fresh_id_only_header_does_not_overwrite_nonzero_slot():
    # A fresh ID-only header (no arguments) must never overwrite a completed, zero-arg, or
    # interleaved open nonzero slot, while open-argument fragments still continue the slot.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"notes"}'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "read_file", '{"path":"notes"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "get_time", ""),
        (None, "b", None, ""),
        (None, "b", "list", "{}"),
    ]) == [
        ("b", "list", "{}"),
        ("a", "get_time", ""),
    ]
    # Interleaved open nonzero call with same-name and different-name fresh ID-only headers.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, 'notes"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "read_file", '{"path":"notes"}'),
    ]
    # Fresh same-name indexless call before nonzero call's arguments begin must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, '{"command":"pwd"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Fresh unnamed args before a nonzero call's arguments begin (with late name) must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", ""),
        (None, "b", None, '{"path":"notes"}'),
        (None, "b", "read_file", ""),
        (4, None, None, '{"command":"pwd"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Fresh unnamed complete JSON object against an open nonzero call must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", "{"),
        (None, "b", None, '{"path":"notes"}'),
        (None, "b", "read_file", ""),
        (4, None, None, '"command":"pwd"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Anonymous arguments after a completed nonzero call must not append to the closed call.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"ls"}'),
        (None, None, None, '{"path":"notes"}'),
        (None, None, "read_file", ""),
    ]) == [
        ("", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"ls"}'),
    ]
    # Fresh ID and anonymous partial JSON object prefixes against '{' must stay separate.
    for second_id, expected_id in (("b", "b"), (None, "")):
        assert _run_both_consumers([
            (4, "a", "terminal", "{"),
            (None, second_id, None, '{"pa'),
            (None, second_id, "read_file", 'th":"notes"}'),
            (4, None, None, '"command":"pwd"}'),
        ]) == [
            (expected_id, "read_file", '{"path":"notes"}'),
            ("a", "terminal", '{"command":"pwd"}'),
        ]
    # ID-less same-name call with incompatible object prefix against '{' must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", "{"),
        (None, None, "terminal", '{"command":"ls"}'),
        (4, None, None, '"command":"pwd"}'),
    ]) == [
        ("", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Repeated historical ID with unnamed arguments after completed call must not corrupt closed slot.
    assert _run_both_consumers([
        (4, "a", "terminal", "{}"),
        (4, "b", "terminal", "{"),
        (None, "a", None, '{"path":"x"}'),
        (None, "a", "read_file", ""),
        (4, None, None, "}"),
    ]) == [
        ("a", "read_file", '{"path":"x"}'),
        ("a", "terminal", "{}"),
        ("b", "terminal", "{}"),
    ]
    # Fresh indexless JSON object must not corrupt an open JSON string, while escaped JSON continues it.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"'),
        (None, "b", None, '{"path":"notes"}'),
        (None, "b", "read_file", ""),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"'),
        (None, "fresh", None, '{\\"path\\":\\"notes\\"}'),
        (4, None, None, '"}'),
    ]) == [
        ("fresh", "terminal", '{"command":"{\\"path\\":\\"notes\\"}"}'),
    ]
    # Empty initial arguments must accept a unique-ID JSON object continuation.
    assert _run_both_consumers([
        (4, "a", "read_file", ""),
        (None, "a", None, '{"path":"notes"}'),
    ]) == [
        ("a", "read_file", '{"path":"notes"}'),
    ]
    # Fresh object after scalar value (number or boolean) must stay separate, while split scalars continue.
    for prefix in ('{"limit":1', '{"ok":true'):
        assert _run_both_consumers([
            (4, "a", "list", prefix),
            (None, "b", None, '{"path":"notes"}'),
            (None, "b", "read_file", ""),
            (4, None, None, "}"),
        ]) == [
            ("b", "read_file", '{"path":"notes"}'),
            ("a", "list", prefix + "}"),
        ]
    assert _run_both_consumers([
        (4, "a", "list", '{"limit":1'),
        (None, "fresh", None, '0,"ok":tr'),
        (4, None, None, "ue}"),
    ]) == [
        ("fresh", "list", '{"limit":10,"ok":true}'),
    ]
    # Trailing RFC 8259 whitespace on a completed call (with or without resent name) stays on that call,
    # while non-RFC whitespace (NBSP) is rejected and pending backslash escapes reject invalid escapes.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"notes"}'),
        (None, "a", None, " \n"),
    ]) == [
        ("a", "read_file", '{"path":"notes"} \n'),
    ]
    for tail_args in (" ", ""):
        assert _run_both_consumers([
            (4, "a", "read_file", "{}"),
            (0, "b", "terminal", '{"cmd":"'),
            (None, "a", "read_file", tail_args),
            (0, None, None, 'ls"}'),
        ]) == [
            ("b", "terminal", '{"cmd":"ls"}'),
            ("a", "read_file", "{}" + tail_args),
        ]
    # Pending backslash escape rejects both '{}' and space from a fresh ID.
    for bad_frag in ("{}", " "):
        assert _run_both_consumers([
            (4, "a", "terminal", '{"cmd":"a\\'),
            (None, "b", None, bad_frag),
            (None, "b", "get_time", ""),
            (4, None, None, 'n"}'),
        ]) == [
            ("b", "get_time", bad_frag),
            ("a", "terminal", '{"cmd":"a\\n"}'),
        ]
    # Incomplete \\uXXXX escape rejects non-hex from a fresh ID while accepting split hex digits.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"cmd":"a\\u00'),
        (None, "b", None, "{}"),
        (None, "b", "get_time", ""),
        (4, None, None, '61"}'),
    ]) == [
        ("b", "get_time", "{}"),
        ("a", "terminal", '{"cmd":"a\\u0061"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "terminal", '{"cmd":"a\\u00'),
        (None, "fresh", None, '61"}'),
    ]) == [
        ("fresh", "terminal", '{"cmd":"a\\u0061"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", "{}"),
        (None, "a", None, "\u00a0"),
    ]) == [
        ("a", "", "\u00a0"),
        ("a", "read_file", "{}"),
    ]
    # ID-less same-name empty header after a completed call starts a new call instead of being swallowed.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"a"}'),
        (None, None, "read_file", ""),
        (None, None, None, '{"path":"b"}'),
    ]) == [
        ("", "read_file", '{"path":"b"}'),
        ("a", "read_file", '{"path":"a"}'),
    ]
    # Fresh-ID and ID-less empty JSON objects '{}' (single, split '{' + '}', or leading whitespace + '{}')
    # against an open string must stay separate.
    for second_id, expected_id in (("b", "b"), (None, "")):
        for frags in (["{}"], ["{", "}"], [" ", "{}"]):
            rows = [(4, "a", "terminal", '{"command":"')]
            rows.extend((None, second_id, None, frag) for frag in frags)
            rows.extend([(None, second_id, "get_time", ""), (4, None, None, 'pwd"}')])
            assert _run_both_consumers(rows) == [
                (expected_id, "get_time", "".join(frags)),
                ("a", "terminal", '{"command":"pwd"}'),
            ]
    # ID-less same-name fragment ('{', ' ', '', or None) against an open string stays separate.
    for first_frag in ("{", " ", "", None):
        second_frag = '"command":"ls"}' if first_frag == "{" else '{"command":"ls"}'
        expected_args = (first_frag or "") + second_frag
        assert _run_both_consumers([
            (4, "a", "terminal", '{"command":"'),
            (None, None, "terminal", first_frag),
            (None, None, None, second_frag),
            (4, None, None, 'pwd"}'),
        ]) == [
            ("", "terminal", expected_args),
            ("a", "terminal", '{"command":"pwd"}'),
        ]
    # ID-less same-name call or anonymous arguments arriving before a named nonzero slot has
    # started arguments stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", ""),
        (None, None, "terminal", '{"command":"ls"}'),
        (4, None, None, '{"command":"pwd"}'),
    ]) == [
        ("", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "terminal", ""),
        (None, None, None, '{"path":"notes"}'),
        (None, None, "read_file", ""),
        (4, None, None, '{"command":"pwd"}'),
    ]) == [
        ("", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]


def test_provisional_fresh_id_object_unwind_and_commit():
    # Fresh-ID JSON object arriving while a nonzero slot expects a value after ':' unwinds
    # cleanly back to slot 0 across tail orders, intervening whitespace, and indexless prev_id tails.
    for tail, expected_term_args in (
        ([(None, "b", "read_file", ""), (4, None, None, '"pwd"}')], '{"command":"pwd"}'),
        ([(4, None, None, '"pwd"}'), (None, "b", "read_file", "")], '{"command":"pwd"}'),
        ([(4, None, None, " "), (None, "b", "read_file", ""), (4, None, None, '"pwd"}')], '{"command": "pwd"}'),
        ([(None, "a", None, '"pwd"}'), (None, "b", "read_file", "")], '{"command":"pwd"}'),
    ):
        assert _run_both_consumers([
            (4, "a", "terminal", '{"command":'),
            (None, "b", None, '{"path":"notes"}'),
            *tail,
        ]) == [
            ("b", "read_file", '{"path":"notes"}'),
            ("a", "terminal", expected_term_args),
        ]
    # A completed nested object (whether closed on a later delta or on the initial provisional
    # fragment) commits provisional ownership so a subsequent new call does not unwind it.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"opts":'),
        (None, "b", None, '{"limit":10}'),
        (4, "b", None, "}"),
        (4, "c", "terminal", "{}"),
    ]) == [
        ("b", "read_file", '{"opts":{"limit":10}}'),
        ("c", "terminal", "{}"),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", '{"opts":'),
        (None, "b", None, '{"limit":10}}'),
        (4, "c", "terminal", "{}"),
    ]) == [
        ("b", "read_file", '{"opts":{"limit":10}}'),
        ("c", "terminal", "{}"),
    ]
    # A provisional object split across multiple same-ID fragments unwinds all of its fragments,
    # including when interleaved with original-slot fragments or explicit index-0 continuations.
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y":'),
        (None, "b", None, "2}"),
        (None, "b", "bar", None),
        (1, "a", None, "1}"),
    ]) == [
        ("b", "bar", '{"y":2}'),
        ("a", "foo", '{"x":1}'),
    ]
    for orig_idx, orig_id, orig_name in ((1, "a", None), (None, "a", "foo"), (1, None, None)):
        assert _run_both_consumers([
            (1, "a", "foo", '{"x":'),
            (None, "b", None, '{"y":'),
            (orig_idx, orig_id, orig_name, "1}"),
            (None, "b", None, "2}"),
            (None, "b", "bar", ""),
        ]) == [
            ("b", "bar", '{"y":2}'),
            ("a", "foo", '{"x":1}'),
        ]
    # An indexless prev_id delta that closes the combined nested object (including with
    # intervening whitespace or alternating combined-only continuations) keeps provisional ownership.
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y":2}'),
        (None, "a", "foo", "}"),
    ]) == [
        ("a", "foo", '{"x":{"y":2}}'),
    ]
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y":2}'),
        (None, "a", None, " "),
        (None, "a", "foo", "}"),
    ]) == [
        ("a", "foo", '{"x":{"y":2} }'),
    ]
    tail_payload = ',"z":3'
    for mid_idx in (None, 1):
        for split in range(1, len(tail_payload)):
            assert _run_both_consumers([
                (1, "a", "foo", '{"x":'),
                (None, "b", None, '{"y":2}'),
                (mid_idx, "a", None, tail_payload[:split]),
                (mid_idx, "a", None, tail_payload[split:]),
                (None, "b", None, "}"),
            ]) == [
                ("b", "foo", '{"x":{"y":2},"z":3}'),
            ]
    # Transitioning from an initially ambiguous prev_id fragment ('2') to a combined-only
    # fragment ('},"z":3') clears orig_continued along with orig_viable across every split.
    nested_tail = '2},"z":3'
    for mid_idx in (1, None):
        for split in range(1, len(nested_tail)):
            assert _run_both_consumers([
                (1, "a", "foo", '{"x":'),
                (None, "b", None, '{"y":'),
                (mid_idx, "a", None, nested_tail[:split]),
                (mid_idx, "a", None, nested_tail[split:]),
                (None, "b", None, "}"),
            ]) == [
                ("b", "foo", '{"x":{"y":2},"z":3}'),
            ]
    # Interleaving an explicit index-0 fragment between two provisional fragments preserves
    # chronological arrival order when unwinding.
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y":"'),
        (0, None, None, "mid"),
        (None, "b", None, 'end"}'),
        (None, "b", "bar", ""),
        (1, "a", None, "1}"),
    ]) == [
        ("b", "bar", '{"y":"midend"}'),
        ("a", "foo", '{"x":1}'),
    ]
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y"'),
        (0, "b", "bar", ":2}"),
        (1, "a", None, "1}"),
    ]) == [
        ("b", "bar", '{"y":2}'),
        ("a", "foo", '{"x":1}'),
    ]
    # Explicit nonzero index contradiction unwinds directly onto that nonzero index
    # (both for a distinct raw index and for a reused raw index with a different tool name).
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y":'),
        (2, "b", "bar", "2}"),
        (1, "a", None, "1}"),
    ]) == [
        ("a", "foo", '{"x":1}'),
        ("b", "bar", '{"y":2}'),
    ]
    for resume_idx in (None, 1):
        for resume_name in (None, "foo"):
            for resume_args, expected_foo in (("1}", '{"x":1}'), ('{"k":1}}', '{"x":{"k":1}}')):
                assert _run_both_consumers([
                    (1, "a", "foo", '{"x":'),
                    (None, "b", None, '{"y":'),
                    (1, "b", "bar", "2}"),
                    (resume_idx, "a", resume_name, resume_args),
                ]) == [
                    ("a", "foo", expected_foo),
                    ("b", "bar", '{"y":2}'),
                ]
    # A subsequent real raw index matching a synthetic unwind slot gets its own distinct slot.
    assert _run_both_consumers([
        (1, "a", "foo", '{"x":'),
        (None, "b", None, '{"y":'),
        (1, "b", "bar", "2}"),
        (1, "a", None, "1}"),
        (2, None, "baz", "{}"),
    ]) == [
        ("a", "foo", '{"x":1}'),
        ("b", "bar", '{"y":2}'),
        ("", "baz", "{}"),
    ]
    # Same-index contradiction also allocates a distinct slot when the original call has no ID.
    assert _run_both_consumers([
        (1, None, "foo", '{"x":'),
        (None, "b", None, '{"y":'),
        (1, "b", "bar", "2}"),
    ]) == [
        ("", "foo", '{"x":'),
        ("b", "bar", '{"y":2}'),
    ]
    # Compatible ID-less continuation on the same slot does not mark orig_continued or unwind
    # (whether the closing fresh-ID delta carries an explicit index or is indexless).
    for mid_idx in (1, None):
        for mid_id in (None, "a"):
            for close_idx in (1, None):
                for mid_arg, tail_arg in (("2", "}}"), ("2", "3}}"), ("2", " }}"), ("t", "rue}}")):
                    expected = f'{{"x":{{"y":{mid_arg}{tail_arg}'
                    assert _run_both_consumers([
                        (1, "a", "foo", '{"x":'),
                        (None, "b", None, '{"y":'),
                        (mid_idx, mid_id, None, mid_arg),
                        (close_idx, "b", None, tail_arg),
                    ]) == [("b", "foo", expected)]
                    for split in range(1, len(tail_arg)):
                        assert _run_both_consumers([
                            (1, "a", "foo", '{"x":'),
                            (None, "b", None, '{"y":'),
                            (mid_idx, mid_id, None, mid_arg),
                            (close_idx, "b", None, tail_arg[:split]),
                            (close_idx, "b", None, tail_arg[split:]),
                        ]) == [("b", "foo", expected)]
    # Interleaved closing fragments where both the combined stream and both independent streams
    # are complete retain reversible ownership so a subsequent contradictory tool name unwinds cleanly.
    for orig_idx in (1, None):
        assert _run_both_consumers([
            (1, "a", "foo", '{"x":'),
            (None, "b", None, '{"y":'),
            (orig_idx, "a", None, "1"),
            (None, "b", None, "2}"),
            (orig_idx, "a", None, "}"),
            (None, "b", "bar", ""),
        ]) == [
            ("b", "bar", '{"y":2}'),
            ("a", "foo", '{"x":1}'),
        ]
        # Repeated provisional fresh_id carrying a nested object after an intervening prev_id fragment
        # must preserve the original provisional snapshot instead of overwriting rollback ownership.
        assert _run_both_consumers([
            (1, "a", "foo", '{"x":'),
            (None, "b", None, '{"y":'),
            (orig_idx, "a", None, " "),
            (None, "b", None, '{"z":2}}'),
            (orig_idx, "a", None, "1}"),
            (None, "b", "bar", ""),
        ]) == [
            ("b", "bar", '{"y":{"z":2}}'),
            ("a", "foo", '{"x": 1}'),
        ]
        assert _run_both_consumers([
            (1, "a", "foo", '{"x":['),
            (None, "b", None, '{"y":'),
            (orig_idx, "a", None, " "),
            (None, "b", None, '{"z":2}}'),
            (orig_idx, "a", None, "1]}"),
            (None, "b", "bar", ""),
        ]) == [
            ("b", "bar", '{"y":{"z":2}}'),
            ("a", "foo", '{"x":[ 1]}'),
        ]
        # Whitespace-only or empty fresh-ID fragments after an orig_closed delta do not trigger
        # premature unwind; split and unsplit tails produce identical single-call output.
        for pad in (" ", ""):
            expected_nested = f'{{"x":{{"y":2}}{pad}}}'
            assert _run_both_consumers([
                (1, "a", "foo", '{"x":'),
                (None, "b", None, '{"y":'),
                (orig_idx, "a", None, "2}"),
                (None, "b", None, f"{pad}}}"),
            ]) == [("b", "foo", expected_nested)]
            assert _run_both_consumers([
                (1, "a", "foo", '{"x":'),
                (None, "b", None, '{"y":'),
                (orig_idx, "a", None, "2}"),
                (None, "b", None, pad),
                (None, "b", None, "}"),
            ]) == [("b", "foo", expected_nested)]
    # Unwind preserves post-snapshot original-slot metadata (thought_signature / extra_content).
    acc = _ToolCallAccumulator()
    acc.feed(SimpleNamespace(index=1, id="a", function=SimpleNamespace(name="foo", arguments='{"x":', thought_signature="old"), extra_content={"k": "v1"}))
    acc.feed(SimpleNamespace(index=None, id="b", function=SimpleNamespace(name=None, arguments='{"y":2}', thought_signature="bsig"), extra_content={"k": "vb"}))
    acc.feed(SimpleNamespace(index=1, id="a", function=SimpleNamespace(name=None, arguments=" ", thought_signature="updated"), extra_content={"k": "v2"}))
    acc.feed(SimpleNamespace(index=None, id="b", function=SimpleNamespace(name="bar", arguments=""), extra_content=None))
    acc.feed(SimpleNamespace(index=1, id="a", function=SimpleNamespace(name=None, arguments="1}"), extra_content=None))
    mat = acc.materialize()
    assert mat[0]["id"] == "b" and mat[0]["thought_signature"] == "bsig" and mat[0]["extra_content"] == {"k": "vb"}
    assert mat[1]["id"] == "a" and mat[1]["thought_signature"] == "updated" and mat[1]["extra_content"] == {"k": "v2"}
    # Legitimate nested-object value with rotating fresh ID still continues the open slot.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"opts": '),
        (None, "fresh", None, '{"limit": 10}'),
        (4, None, None, "}"),
    ]) == [
        ("fresh", "read_file", '{"opts": {"limit": 10}}'),
    ]
    # Open-fragment controls (same ID and rotating fresh ID carrying actual argument bytes).
    assert _run_both_consumers([
        (4, "a", "read_file", '{"pa'),
        (None, "a", None, 'th":"notes"}'),
    ]) == [
        ("a", "read_file", '{"path":"notes"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", '{"pa'),
        (None, "fresh", None, 'th":"notes"}'),
    ]) == [
        ("fresh", "read_file", '{"path":"notes"}'),
    ]


def test_repeated_indexless_id_after_completed_call_starts_new_call():
    # Consecutive A->A calls reusing the same ID after a completed call split cleanly
    # (both indexless and explicit index=0), while trailing whitespace on a completed call still merges.
    for call_idx in (None, 0):
        assert _run_both_consumers([
            (call_idx, "a", "terminal", "{}"),
            (call_idx, "a", "terminal", '{"n":1}'),
        ]) == [
            ("a", "terminal", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]
        for frag_id in (None, "a"):
            assert _run_both_consumers([
                (call_idx, "a", "terminal", "{}"),
                (call_idx, "a", "terminal", ""),
                (call_idx, frag_id, None, '{"n":'),
                (call_idx, frag_id, None, "1}"),
            ]) == [
                ("a", "terminal", "{}"),
                ("a", "terminal", '{"n":1}'),
            ]
        assert _run_both_consumers([
            (call_idx, "a", "terminal", "{}"),
            (call_idx, "a", "terminal", ""),
        ]) == [
            ("a", "terminal", "{}"),
        ]
        assert _run_both_consumers([
            (call_idx, "a", "terminal", "{}"),
            (call_idx, "a", "terminal", "  "),
        ]) == [
            ("a", "terminal", "{}  "),
        ]
    assert _run_both_consumers([
        (None, "a", "terminal", '{"command": "ls"}'),
        (None, "b", "terminal", '{"command": "pwd"}'),
        (None, "a", "terminal", '{"command": "id"}'),
    ]) == [
        ("a", "terminal", '{"command": "ls"}'),
        ("b", "terminal", '{"command": "pwd"}'),
        ("a", "terminal", '{"command": "id"}'),
    ]
    # Fragmented A->B->A indexless repeated-ID header (with indexless OR explicit-index args) must
    # not corrupt slot B, nor redirect an unfinished slot B's subsequent indexed tail.
    for arg_idx in (None, 0):
        assert _run_both_consumers([
            (None, "a", "terminal", "{}"),
            (None, "b", "read_file", "{}"),
            (None, "a", "terminal", ""),
            (arg_idx, "a", None, '{"n":1}'),
        ]) == [
            ("a", "terminal", "{}"),
            ("b", "read_file", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]
    for a_idx in (None, 0):
        for b_tool, b_open, b_close, b_full in (
            ("read_file", '{"x":', "2}", '{"x":2}'),
            ("terminal", '{"command":"', 'pwd"}', '{"command":"pwd"}'),
        ):
            # Empty-header variant AND inline-prefix variant on unfinished B at index 0 (different & same tool).
            assert _run_both_consumers([
                (0, "a", "terminal", "{}"),
                (0, "b", b_tool, b_open),
                (None, "a", "terminal", ""),
                (a_idx, "a", None, '{"n":'),
                (a_idx, "a", None, "1}"),
                (0, None, None, b_close),
            ]) == [
                ("a", "terminal", "{}"),
                ("b", b_tool, b_full),
                ("a", "terminal", '{"n":1}'),
            ]
            assert _run_both_consumers([
                (0, "a", "terminal", "{}"),
                (0, "b", b_tool, b_open),
                (None, "a", "terminal", '{"n":'),
                (a_idx, "a", None, "1}"),
                (0, None, None, b_close),
            ]) == [
                ("a", "terminal", "{}"),
                ("b", b_tool, b_full),
                ("a", "terminal", '{"n":1}'),
            ]
    for prefix_idx in (None, 0, 4):
        for suffix_idx in (None, 0, 4):
            assert _run_both_consumers([
                (4, "a", "terminal", "{}"),
                (None, "a", "terminal", ""),
                (prefix_idx, "a", None, '{"n":'),
                (suffix_idx, "a", None, "1}"),
            ]) == [
                ("a", "terminal", "{}"),
                ("a", "terminal", '{"n":1}'),
            ]
    for suffix_idx in (None, 0, 4):
        assert _run_both_consumers([
            (4, "a", "terminal", "{}"),
            (None, "a", "terminal", '{"n":'),
            (suffix_idx, "a", None, "1}"),
        ]) == [
            ("a", "terminal", '{"n":1}'),
            ("a", "terminal", "{}"),
        ]
    # Completed intervening B at index 0 with mixed-index inline repeated A.
    for suffix_idx in (None, 0, 4):
        assert _run_both_consumers([
            (4, "a", "terminal", "{}"),
            (0, "b", "terminal", "{}"),
            (None, "a", "terminal", '{"n":'),
            (suffix_idx, "a", None, "1}"),
        ]) == [
            ("b", "terminal", "{}"),
            ("a", "terminal", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]


def test_repeated_id_interleaved_and_delimiter_routing():
    # Unidentified (ID-less) completed or unfinished B at index 0 must not be overwritten by
    # indexless or explicit index-0 repeated A, and an indexless ID-less continuation routes to
    # whichever open slot (B or allocated repeat A) is uniquely structurally compatible.
    for rep_idx in (None, 0):
        assert _run_both_consumers([
            (4, "a", "terminal", "{}"),
            (0, None, "read_file", "{}"),
            (rep_idx, "a", "terminal", "{}"),
        ]) == [
            ("", "read_file", "{}"),
            ("a", "terminal", "{}"),
            ("a", "terminal", "{}"),
        ]
        assert _run_both_consumers([
            (4, "a", "terminal", "{}"),
            (0, None, "read_file", '{"path":"'),
            (rep_idx, "a", "terminal", '{"n":'),
            (0, "a", None, "1}"),
            (0, None, None, 'notes"}'),
        ]) == [
            ("", "read_file", '{"path":"notes"}'),
            ("a", "terminal", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]
        # Explicit-index and indexless empty/whitespace repeat headers against unfinished ID-less B.
        for hdr_args in ("", " "):
            exp_first_args = "{}" + hdr_args if rep_idx is None else "{}"
            exp_second_args = '{"n":1}' if rep_idx is None else hdr_args + '{"n":1}'
            assert _run_both_consumers([
                (4, "a", "terminal", "{}"),
                (0, None, "read_file", '{"path":"'),
                (rep_idx, "a", "terminal", hdr_args),
                (0, "a", None, '{"n":1}'),
                (0, None, None, 'notes"}'),
            ]) == [
                ("", "read_file", '{"path":"notes"}'),
                ("a", "terminal", exp_first_args),
                ("a", "terminal", exp_second_args),
            ]
        # Repeated-ID header with a DIFFERENT tool name must never rename the completed historical call.
        assert _run_both_consumers([
            (4, "a", "read", "{}"),
            (0, None, "other", '{"x":'),
            (rep_idx, "a", "write", ""),
            (rep_idx, "a", None, "{}"),
            (0, None, None, "1}"),
        ]) == [
            ("", "other", '{"x":1}'),
            ("a", "read", "{}"),
            ("a", "write", "{}"),
        ]
        # Explicit-index and indexless ID-only repeated headers (empty or whitespace) must not
        # overwrite unfinished or completed B at index 0.
        for hdr_args in ("", " "):
            expected_read = "{}" + (hdr_args if rep_idx is None else "")
            expected_write = ("" if rep_idx is None else hdr_args) + "{}"
            assert _run_both_consumers([
                (4, "a", "read", "{}"),
                (0, "b", "other", '{"x":'),
                (rep_idx, "a", None, hdr_args),
                (rep_idx, "a", "write", "{}"),
                (0, None, None, "1}"),
            ]) == [
                ("b", "other", '{"x":1}'),
                ("a", "read", expected_read),
                ("a", "write", expected_write),
            ]
            assert _run_both_consumers([
                (4, "a", "read", "{}"),
                (0, "b", "other", "{}"),
                (rep_idx, "a", None, hdr_args),
                (rep_idx, "a", "write", "{}"),
            ]) == [
                ("b", "other", "{}"),
                ("a", "read", expected_read),
                ("a", "write", expected_write),
            ]
            # Identified unstarted B (empty args) at index 0 is also protected from repeated ID-only headers.
            assert _run_both_consumers([
                (4, "a", "read", "{}"),
                (0, "b", "other", ""),
                (rep_idx, "a", None, hdr_args),
                (rep_idx, "a", "write", "{}"),
                (0, "b", None, '{"x":1}'),
            ]) == [
                ("b", "other", '{"x":1}'),
                ("a", "read", expected_read),
                ("a", "write", expected_write),
            ]
        # Consecutive A->A repeated-ID calls with a nameless object prefix must still split cleanly.
        assert _run_both_consumers([
            (rep_idx, "a", "terminal", "{}"),
            (rep_idx, "a", None, '{"n":'),
            (rep_idx, "a", "terminal", "1}"),
        ]) == [
            ("a", "terminal", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]
        # Nameless repeated-ID object prefix against completed identified B must not overwrite B.
        assert _run_both_consumers([
            (4, "a", "terminal", "{}"),
            (0, "b", "read_file", "{}"),
            (rep_idx, "a", None, '{"n":'),
            (rep_idx, "a", "terminal", "1}"),
        ]) == [
            ("b", "read_file", "{}"),
            ("a", "terminal", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]
    # Header-only unstarted ID-less slot at index 0 still adopts its first ID and arguments.
    assert _run_both_consumers([
        (4, "a", "terminal", "{}"),
        (0, None, "read_file", ""),
        (0, "a", None, '{"path":"x"}'),
    ]) == [
        ("a", "read_file", '{"path":"x"}'),
        ("a", "terminal", "{}"),
    ]
    assert _run_both_consumers([
        (0, "a", "terminal", "{}"),
        (0, "b", "read_file", '{"b":'),
        (None, "a", "terminal", ""),
        (None, None, None, "2}"),
        (None, "a", None, '{"n":1}'),
    ]) == [
        ("a", "terminal", "{}"),
        ("b", "read_file", '{"b":2}'),
        ("a", "terminal", '{"n":1}'),
    ]
    assert _run_both_consumers([
        (4, "a", "terminal", "{}"),
        (0, "b", "read_file", "{"),
        (None, "a", "terminal", '{"n":'),
        (None, None, None, "1}"),
        (0, None, None, '"path":"notes"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", "{}"),
        ("a", "terminal", '{"n":1}'),
    ]
    # Opposing object/array delimiters and incomplete object keys must not falsely match B
    # when repeat A is uniquely valid.
    assert _run_both_consumers([
        (4, "a", "terminal", "{}"),
        (0, "b", "other", '{"items":['),
        (None, "a", "terminal", '{"n":1'),
        (None, None, None, "}"),
        (0, None, None, "]}"),
    ]) == [
        ("b", "other", '{"items":[]}'),
        ("a", "terminal", "{}"),
        ("a", "terminal", '{"n":1}'),
    ]


def test_repeated_id_delimiter_and_parallel_routing():
    assert _run_both_consumers([
        (4, "a", "terminal", "{}"),
        (0, "b", "other", '{"x"'),
        (None, "a", "terminal", '{"n":1'),
        (None, None, None, "}"),
        (0, None, None, ":2}"),
    ]) == [
        ("b", "other", '{"x":2}'),
        ("a", "terminal", "{}"),
        ("a", "terminal", '{"n":1}'),
    ]
    # Inverse key-vs-value check: any completed value (string, number, boolean, null) must reject ':'
    # so repeat A's completed object key uniquely receives it, and completed true/false/null literals
    # must reject numeric continuations while split literals and scientific-notation numbers still merge.
    for val in ('"v"', "1", "false", "null"):
        assert _run_both_consumers([
            (4, "a", "read", "{}"),
            (0, "b", "other", f'{{"x":{val}'),
            (None, "a", "write", '{"n"'),
            (None, None, None, ":1}"),
            (0, None, None, "}"),
        ]) == [
            ("b", "other", f'{{"x":{val}}}'),
            ("a", "read", "{}"),
            ("a", "write", '{"n":1}'),
        ]
    for lit in ("true", "false", "null"):
        assert _run_both_consumers([
            (4, "a", "read", "{}"),
            (0, "b", "other", f'{{"x":{lit}'),
            (None, "a", "write", '{"n":'),
            (None, None, None, "1}"),
            (0, "b", None, "}"),
        ]) == [
            ("b", "other", f'{{"x":{lit}}}'),
            ("a", "read", "{}"),
            ("a", "write", '{"n":1}'),
        ]
    # Competing incomplete literal ('tr') must reject numeric '1}', while positive split literals
    # and scientific-notation numbers still continue normally.
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":tr'),
        (None, "a", "write", '{"n":'),
        (None, None, None, "1}"),
        (0, "b", None, "ue}"),
    ]) == [
        ("b", "other", '{"x":true}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":1}'),
    ]
    for head_frag, tail_frag in (("tr", "ue}"), ("fa", "lse}"), ("nu", "ll}"), ("1e", "5}")):
        assert _run_both_consumers([
            (4, "b", "other", f'{{"x":{head_frag}'),
            (None, "b", None, tail_frag),
        ]) == [
            ("b", "other", f'{{"x":{head_frag}{tail_frag}'),
        ]
    # Distinct explicit indices sharing the same ID must stay separate parallel calls (both inline
    # and reverse-order ID-bearing argument fragments after header-only parallel calls).
    assert _run_both_consumers([
        (0, "a", "read", "{}"),
        (1, "a", "write", ""),
        (2, "a", "write", '{"n":2}'),
        (1, None, None, '{"n":1}'),
    ]) == [
        ("a", "read", "{}"),
        ("a", "write", '{"n":1}'),
        ("a", "write", '{"n":2}'),
    ]
    # Distinct literal prefixes ('nu' vs 'tru'), incomplete exponents ('1e' vs '1'), and
    # completed numbers ('1' vs empty value) must route uniquely to the legally compatible slot.
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":nu'),
        (None, "a", "write", '{"n":tru'),
        (None, None, None, "e}"),
        (0, "b", None, "ll}"),
    ]) == [
        ("b", "other", '{"x":null}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":true}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":1e'),
        (None, "a", "write", '{"n":1'),
        (None, None, None, "}"),
        (0, "b", None, "5}"),
    ]) == [
        ("b", "other", '{"x":1e5}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":1}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":1'),
        (None, "a", "write", '{"n":'),
        (None, None, None, "true}"),
        (0, "b", None, "}"),
    ]) == [
        ("b", "other", '{"x":1}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":true}'),
    ]
    # Whitespace terminates completed numbers ('1 ' rejects '2}') and cannot split incomplete
    # literals or exponents ('tr' / '1e' reject leading-space continuations).
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":1 '),
        (None, "a", "write", '{"n":1'),
        (None, None, None, "2}"),
        (0, "b", None, "}"),
    ]) == [
        ("b", "other", '{"x":1 }'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":12}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":tr'),
        (None, "a", "write", '{"n":'),
        (None, None, None, " 1}"),
        (0, "b", None, "ue}"),
    ]) == [
        ("b", "other", '{"x":true}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n": 1}'),
    ]
    # Whitespace-only fragments inside a competing open string must not be stolen by an incomplete
    # literal/exponent, and a trailing comma ('{"x":1,') must not steal '}' from '{"n":1'.
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":tr'),
        (None, "a", "write", '{"n":"a'),
        (None, None, None, " "),
        (None, "a", None, 'b"}'),
        (0, "b", None, "ue}"),
    ]) == [
        ("b", "other", '{"x":true}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":"a b"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read", "{}"),
        (0, "b", "other", '{"x":1,'),
        (None, "a", "write", '{"n":1'),
        (None, None, None, "}"),
        (0, "b", None, '"y":2}'),
    ]) == [
        ("b", "other", '{"x":1,"y":2}'),
        ("a", "read", "{}"),
        ("a", "write", '{"n":1}'),
    ]
    # Array trailing, leading, and consecutive commas must not steal delimiters from valid arrays.
    for b_prefix, a_frag, b_tail, b_full, a_full in (
        ('{"x":[1,', "]}", "2]}", '{"x":[1,2]}', '{"n":[1]}'),
        ('{"x":[', ",2]}", "1]}", '{"x":[1]}', '{"n":[1,2]}'),
        ('{"x":[1,', ",2]}", "3]}", '{"x":[1,3]}', '{"n":[1,2]}'),
    ):
        assert _run_both_consumers([
            (4, "a", "read", "{}"),
            (0, "b", "other", b_prefix),
            (None, "a", "write", '{"n":[1'),
            (None, None, None, a_frag),
            (0, "b", None, b_tail),
        ]) == [
            ("b", "other", b_full),
            ("a", "read", "{}"),
            ("a", "write", a_full),
        ]


def test_repeated_id_parallel_explicit_indices():
    # Deferred repeat header on one explicit index must not steal or be swallowed by an explicitly
    # indexed same-ID parallel call on another index (both index assignments, arrival orders,
    # same/different tool names, and ID-less/ID-bearing tails).
    for idx_a, idx_b in ((0, 1), (1, 0)):
        for second_tool in ("read", "delete"):
            for tail_id in (None, "a"):
                res_before = _run_both_consumers([
                    (idx_a, "a", "delete", "{}"),
                    (idx_b, "a", second_tool, ""),
                    (idx_a, "a", "delete", ""),
                    (idx_b, tail_id, None, '{"path":"B"}'),
                    (idx_a, tail_id, None, '{"path":"A"}'),
                ])
                assert sorted(res_before) == sorted([
                    ("a", "delete", "{}"),
                    ("a", second_tool, '{"path":"B"}'),
                    ("a", "delete", '{"path":"A"}'),
                ])
                res_after = _run_both_consumers([
                    (idx_a, "a", "delete", "{}"),
                    (idx_a, "a", "delete", ""),
                    (idx_b, "a", second_tool, '{"path":"B"}'),
                    (idx_a, tail_id, None, '{"path":"A"}'),
                ])
                assert sorted(res_after) == sorted([
                    ("a", "delete", "{}"),
                    ("a", second_tool, '{"path":"B"}'),
                    ("a", "delete", '{"path":"A"}'),
                ])
                # Partially started arguments on idx_b before a competing explicit header on idx_a.
                res_started = _run_both_consumers([
                    (idx_a, "a", "delete", "{}"),
                    (idx_b, "a", second_tool, '{"p":'),
                    (idx_a, "a", "delete", ""),
                    (idx_b, tail_id, None, "1}"),
                    (idx_a, tail_id, None, '{"p":2}'),
                ])
                assert sorted(res_started) == sorted([
                    ("a", "delete", "{}"),
                    ("a", second_tool, '{"p":1}'),
                    ("a", "delete", '{"p":2}'),
                ])
    # Three distinct explicit indices with index 0 arriving last (both ID-less and ID-bearing tails).
    for tail_id in (None, "a"):
        assert _run_both_consumers([
            (2, "a", "read", "{}"),
            (1, "a", "read", ""),
            (0, "a", "read", ""),
            (1, tail_id, None, '{"p":1}'),
            (0, tail_id, None, '{"p":2}'),
        ]) == [
            ("a", "read", '{"p":2}'),
            ("a", "read", '{"p":1}'),
            ("a", "read", "{}"),
        ]
    # Competing explicit index prepopulated with a completed unrelated call (both index orders & tail shapes).
    for idx_a, idx_b in ((1, 0), (0, 1)):
        for tail_id in (None, "a"):
            res_occupied = _run_both_consumers([
                (idx_a, "a", "read", "{}"),
                (idx_b, "b", "other", "{}"),
                (idx_b, "a", "read", ""),
                (idx_a, "a", "read", ""),
                (idx_a, tail_id, None, '{"x":1}'),
                (idx_b, tail_id, None, '{"x":2}'),
            ])
            assert sorted(res_occupied) == sorted([
                ("b", "other", "{}"),
                ("a", "read", "{}"),
                ("a", "read", '{"x":1}'),
                ("a", "read", '{"x":2}'),
            ])
            # Parallel same-ID repeats alongside an unfinished incompatible competing call on idx_b
            # (second repeat on idx_a must not displace idx_b's open repeat ownership).
            res_parallel_unfinished = _run_both_consumers([
                (idx_a, "a", "read", "{}"),
                (idx_b, "b", "other", '{"p":tr'),
                (idx_b, "a", "read", ""),
                (idx_a, "a", "read", ""),
                (idx_a, tail_id, None, '{"x":1}'),
                (idx_b, tail_id, None, '{"x":2}'),
                (idx_b, "b", None, "ue}"),
            ])
            assert sorted(res_parallel_unfinished) == sorted([
                ("b", "other", '{"p":true}'),
                ("a", "read", "{}"),
                ("a", "read", '{"x":1}'),
                ("a", "read", '{"x":2}'),
            ])
            # Reverse allocation order: first repeat on idx_a already started ('{"x":') before
            # second repeat header arrives on idx_b over a same-name identified or ID-less competitor.
            for comp_id, comp_name in (("b", "read"), (None, "other")):
                res_started_first = _run_both_consumers([
                    (idx_a, "a", "read", "{}"),
                    (idx_b, comp_id, comp_name, '{"p":tr'),
                    (idx_a, "a", "read", ""),
                    (idx_a, tail_id, None, '{"x":'),
                    (idx_b, "a", "read", ""),
                    (idx_a, tail_id, None, "1}"),
                    (idx_b, tail_id, None, '{"x":2}'),
                    (idx_b, comp_id, None, "ue}"),
                ])
                assert sorted(res_started_first) == sorted([
                    (comp_id or "", comp_name, '{"p":true}'),
                    ("a", "read", "{}"),
                    ("a", "read", '{"x":1}'),
                    ("a", "read", '{"x":2}'),
                ])
    # Same-index deferred repeat header behind an unfinished incompatible competitor (zero & nonzero index).
    for reused_idx in (0, 4):
        for tail_id in (None, "a"):
            res_same_idx = _run_both_consumers([
                (reused_idx, "a", "read", "{}"),
                (reused_idx, "b", "other", '{"p":tr'),
                (reused_idx, "a", "read", ""),
                (reused_idx, tail_id, None, '{"x":2}'),
                (reused_idx, "b", None, "ue}"),
            ])
            assert sorted(res_same_idx) == sorted([
                ("a", "read", "{}"),
                ("b", "other", '{"p":true}'),
                ("a", "read", '{"x":2}'),
            ])
        # Three-way interleaving: deferred header must not steal an ID-less continuation from an
        # already-started open repeat on the same explicit index (indices 0 and 4, ID-less & ID-bearing).
        for c_tail_id in (None, "c"):
            res_three_way = _run_both_consumers([
                (reused_idx, "a", "delete", "{}"),
                (reused_idx, "c", "read", "{}"),
                (reused_idx, "b", "other", '{"p":tr'),
                (reused_idx, "c", "read", '{"x":'),
                (reused_idx, "a", "delete", ""),
                (reused_idx, c_tail_id, None, "1}"),
                (reused_idx, "a", None, '{"y":2}'),
                (reused_idx, "b", None, "ue}"),
            ])
            assert sorted(res_three_way) == sorted([
                ("a", "delete", "{}"),
                ("c", "read", "{}"),
                ("b", "other", '{"p":true}'),
                ("c", "read", '{"x":1}'),
                ("a", "delete", '{"y":2}'),
            ])
    assert _run_both_consumers([
        (0, "a", "read", "{}"),
        (1, "a", "write", ""),
        (2, "a", "delete", ""),
        (2, "a", None, '{"path":"B"}'),
        (1, "a", None, '{"path":"A"}'),
    ]) == [
        ("a", "read", "{}"),
        ("a", "write", '{"path":"A"}'),
        ("a", "delete", '{"path":"B"}'),
    ]
    # Cross-index repeated-ID empty header (same or different name) preserves original call and new name.
    for new_name in ("read_file", "write_file"):
        assert _run_both_consumers([
            (0, "a", "read_file", '{"p":1}'),
            (1, "b", "terminal", '{"y":1}'),
            (1, "a", new_name, ""),
            (1, "a", None, '{"x":2}'),
        ]) == [
            ("a", "read_file", '{"p":1}'),
            ("b", "terminal", '{"y":1}'),
            ("a", new_name, '{"x":2}'),
        ]
    # Empty-string id="" behaves identically to id=None when resolving a deferred repeat header.
    assert _run_both_consumers([
        (0, "x", "read_file", '{"p":1}'),
        (0, "x", "read_file", ""),
        (0, "", None, '{"p":2}'),
    ]) == [
        ("x", "read_file", '{"p":1}'),
        ("x", "read_file", '{"p":2}'),
    ]
    for arg_idx in (None, 0):
        assert _run_both_consumers([
            (4, "a", "terminal", "{}"),
            (None, "a", "terminal", ""),
            (arg_idx, None, None, '{"n":'),
            (arg_idx, None, None, "1}"),
        ]) == [
            ("a", "terminal", "{}"),
            ("a", "terminal", '{"n":1}'),
        ]
    # Deferred repeated empty/whitespace headers preserve original vs new thought_signature and
    # extra_content even across consecutive metadata-bearing and metadata-free headers (both consumers).
    for call_idx in (None, 0):
        acc = _ToolCallAccumulator()
        relay = RelayChatAccumulator()
        for call_id, name, args, sig, extra in (
            ("a", "terminal", "{}", "first", {"k": 1}),
            ("a", "terminal", "", "second", {"k": 2}),
            ("a", "terminal", " ", None, None),
            (None, None, '{"n":1}', None, None),
        ):
            acc.feed(SimpleNamespace(index=call_idx, id=call_id, function=SimpleNamespace(name=name, arguments=args, thought_signature=sig), extra_content=extra))
            tc = {"id": call_id, "function": {"arguments": args}}
            if call_idx is not None:
                tc["index"] = call_idx
            if name:
                tc["function"]["name"] = name
            if sig is not None:
                tc["function"]["thought_signature"] = sig
            if extra is not None:
                tc["extra_content"] = extra
            relay.observe({"choices": [{"delta": {"tool_calls": [tc]}}]})
        chat_mats = [e for _, e in sorted(acc.materialize().items())]
        relay_mats = relay.finalize()["choices"][0]["message"]["tool_calls"]
        for mats in (chat_mats, relay_mats):
            assert len(mats) == 2
            assert mats[0]["function"]["arguments"].strip() == "{}"
            assert mats[0].get("thought_signature") == "first"
            assert mats[0].get("extra_content") == {"k": 1}
            assert mats[1]["function"]["arguments"] == '{"n":1}'
            assert mats[1].get("thought_signature") == "second"
            assert mats[1].get("extra_content") == {"k": 2}
    # A rejected historical ID match must not fall through into an unrelated open nonzero slot.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"ls"}'),
        (4, "b", "terminal", '{"command":"'),
        (None, "a", "terminal", '{"command":"id"}'),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("a", "terminal", '{"command":"id"}'),
        ("a", "terminal", '{"command":"ls"}'),
        ("b", "terminal", '{"command":"pwd"}'),
    ]
    # An unidentified open nonzero call must not absorb a fresh ID-only header.
    assert _run_both_consumers([
        (4, None, "terminal", '{"command":"'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("", "terminal", '{"command":"pwd"}'),
    ]
    # Duplicate historical IDs on a reused nonzero index must not fall through into an unrelated open slot.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"'),
        (4, "b", "get_time", "{}"),
        (4, "a", "read_file", "{}"),
        (4, "c", "terminal", '{"command":"'),
        (None, "a", None, "notes"),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("a", "", "notes"),
        ("a", "read_file", '{"path":"'),
        ("b", "get_time", "{}"),
        ("a", "read_file", "{}"),
        ("c", "terminal", '{"command":"pwd"}'),
    ]
