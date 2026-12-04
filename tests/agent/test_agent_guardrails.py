"""Unit tests for AIAgent pre/post-LLM-call guardrails.

Covers three static methods on AIAgent (inspired by PR #1321 — @alireza78a):
  - _sanitize_api_messages()    — Phase 1: orphaned tool pair repair
  - _cap_delegate_task_calls()  — Phase 2a: subagent concurrency limit
  - _deduplicate_tool_calls()   — Phase 2b: identical call deduplication
  - _uniquify_tool_call_ids()   — Phase 2c: duplicate-id repair (lossless pairing)
"""

import types

import pytest

from run_agent import AIAgent

# Pin the concurrency limit instead of reading the runtime config.
# _cap_delegate_task_calls() resolves _get_max_concurrent_children() at CALL
# time (inside a per-test hermetic HERMES_HOME), but this module previously
# froze the value at IMPORT time — before the hermetic fixture ran — so a
# developer machine with delegation.max_concurrent_children in the real
# ~/.hermes/config.yaml saw a different limit at import vs call and the
# truncation tests failed locally while passing on CI.
MAX_CONCURRENT_CHILDREN = 3


@pytest.fixture(autouse=True)
def _pin_max_concurrent_children(monkeypatch):
    monkeypatch.setattr(
        "agent.subagents.spawn._get_max_concurrent_children",
        lambda: MAX_CONCURRENT_CHILDREN,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tc(name: str, arguments: str = "{}") -> types.SimpleNamespace:
    """Create a minimal tool_call SimpleNamespace mirroring the OpenAI SDK object."""
    tc = types.SimpleNamespace()
    tc.function = types.SimpleNamespace(name=name, arguments=arguments)
    return tc


def tool_result(call_id: str, content: str = "ok") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def assistant_dict_call(call_id: str, name: str = "terminal") -> dict:
    """Dict-style tool_call (as stored in message history)."""
    return {"id": call_id, "function": {"name": name, "arguments": "{}"}}


# ---------------------------------------------------------------------------
# Phase 1 — _sanitize_api_messages
# ---------------------------------------------------------------------------

class TestSanitizeApiMessages:

    def test_orphaned_result_removed(self):
        msgs = [
            {"role": "assistant", "tool_calls": [assistant_dict_call("c1")]},
            tool_result("c1"),
            tool_result("c_ORPHAN"),
        ]
        out = AIAgent._sanitize_api_messages(msgs)
        assert len(out) == 2
        assert all(m.get("tool_call_id") != "c_ORPHAN" for m in out)

    def test_orphaned_call_gets_stub_result(self):
        msgs = [
            {"role": "assistant", "tool_calls": [assistant_dict_call("c2")]},
        ]
        out = AIAgent._sanitize_api_messages(msgs)
        assert len(out) == 2
        stub = out[1]
        assert stub["role"] == "tool"
        assert stub["tool_call_id"] == "c2"
        assert stub["content"]

    def test_clean_messages_pass_through(self):
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "tool_calls": [assistant_dict_call("c3")]},
            tool_result("c3"),
            {"role": "assistant", "content": "done"},
        ]
        out = AIAgent._sanitize_api_messages(msgs)
        assert out == msgs

    def test_mixed_orphaned_result_and_orphaned_call(self):
        msgs = [
            {"role": "assistant", "tool_calls": [
                assistant_dict_call("c4"),
                assistant_dict_call("c5"),
            ]},
            tool_result("c4"),
            tool_result("c_DANGLING"),
        ]
        out = AIAgent._sanitize_api_messages(msgs)
        ids = [m.get("tool_call_id") for m in out if m.get("role") == "tool"]
        assert "c_DANGLING" not in ids
        assert "c4" in ids
        assert "c5" in ids

    def test_empty_list_is_safe(self):
        assert AIAgent._sanitize_api_messages([]) == []

    def test_invalid_tool_call_names_coerced_copy_on_write(self):
        """Invalid stored ``function.name`` values are coerced to ``^[A-Za-z0-9_-]{1,64}$`` on the
        per-call copy only (#51944): a shallow copy of the history row — the iteration-limit summary
        path's shape — must leave the persisted dict untouched, valid names must be byte-identical
        (prompt-cache prefix), and the result's wire name follows the coerced call name."""
        stored_call = {"id": "c1", "function": {"name": "multi_tool_use.parallel", "arguments": "{}"}}
        stored = {"role": "assistant", "tool_calls": [stored_call, assistant_dict_call("c2", "terminal")]}
        out = AIAgent._sanitize_api_messages(
            [dict(stored), {**tool_result("c1"), "name": "multi_tool_use.parallel"}, tool_result("c2")]
        )
        names = [tc["function"]["name"] for tc in out[0]["tool_calls"]]
        assert names == ["multi_tool_use_parallel", "terminal"]
        assert out[0]["tool_calls"][1] is stored["tool_calls"][1]
        assert stored_call["function"]["name"] == "multi_tool_use.parallel"
        assert out[1]["name"] == "multi_tool_use_parallel"

    def test_invalid_sdk_object_tool_call_name_coerced_without_mutation(self):
        """An SDK-object tool call with an invalid name is replaced by a dict copy on the per-call
        copy; the stored object's ``function.name`` is never mutated in place."""
        fn = types.SimpleNamespace(name="multi_tool_use.parallel", arguments='{"x": 1}')
        tc_obj = types.SimpleNamespace(id="c1", function=fn)
        stored = {"role": "assistant", "tool_calls": [tc_obj]}
        out = AIAgent._sanitize_api_messages([dict(stored), tool_result("c1")])
        assert out[0]["tool_calls"][0] == {
            "id": "c1", "type": "function",
            "function": {"name": "multi_tool_use_parallel", "arguments": '{"x": 1}'},
        }
        assert fn.name == "multi_tool_use.parallel"
        assert stored["tool_calls"][0] is tc_obj


    def test_sdk_object_tool_calls(self):
        tc_obj = types.SimpleNamespace(id="c6", function=types.SimpleNamespace(
            name="terminal", arguments="{}"
        ))
        msgs = [
            {"role": "assistant", "tool_calls": [tc_obj]},
        ]
        out = AIAgent._sanitize_api_messages(msgs)
        assert len(out) == 2
        assert out[1]["tool_call_id"] == "c6"

    def test_cross_turn_duplicate_tool_call_ids_uniquified(self):
        msgs = [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_123", "content": "res1"},
            {"role": "user", "content": "turn 2"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_123", "content": "res2"},
        ]
        out = AIAgent._sanitize_api_messages(msgs)
        # Turn 1 keeps call_123
        assert out[1]["tool_calls"][0]["id"] == "call_123"
        assert out[2]["tool_call_id"] == "call_123"
        # Turn 2 gets renamed to call_123_d2 for both call and response
        assert out[4]["tool_calls"][0]["id"] == "call_123_d2"
        assert out[5]["tool_call_id"] == "call_123_d2"

    def test_cross_turn_responses_alias_stays_paired(self):
        """A repeated Responses call whose result is keyed by response_item_id
        (fc_…), not the primary call id, must still project as one pair after
        the cross-turn rename. Stored history is not this sanitizer's output.
        """
        def turn(content):
            return {
                "id": "call_x",
                "call_id": "call_x",
                "response_item_id": "fc_x",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"},
            }, content

        call1, res1 = turn("a")
        call2, res2 = turn("b")
        stored = [
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "", "tool_calls": [call1]},
            {"role": "tool", "tool_call_id": "fc_x", "content": res1},
            {"role": "user", "content": "2"},
            {"role": "assistant", "content": "", "tool_calls": [call2]},
            {"role": "tool", "tool_call_id": "fc_x", "content": res2},
        ]
        snapshot = [dict(m) for m in stored]
        out = AIAgent._sanitize_api_messages(stored)
        assert out[1]["tool_calls"][0]["id"] == "call_x"
        assert out[1]["tool_calls"][0]["response_item_id"] == "fc_x"
        assert out[2]["tool_call_id"] == "fc_x"
        assert out[4]["tool_calls"][0]["id"] == "call_x_d2"
        assert out[4]["tool_calls"][0]["call_id"] == "call_x_d2"
        assert out[4]["tool_calls"][0]["response_item_id"] == "fc_x_d2"
        assert out[5]["tool_call_id"] == "fc_x_d2"
        assert stored[1]["tool_calls"][0]["id"] == snapshot[1]["tool_calls"][0]["id"]
        assert stored[5]["tool_call_id"] == snapshot[5]["tool_call_id"]

        from agent.codex_responses_adapter import _WireCallIds, _replay_tool_call_items, _tool_output_items
        wire = _WireCallIds()
        pairs = []
        for msg in out:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                pairs.extend(r.wire for r in _replay_tool_call_items(msg, start_index=0, wire_ids=wire))
            elif msg.get("role") == "tool":
                pairs.extend(_tool_output_items(msg, wire_ids=wire))
        calls = [i["call_id"] for i in pairs if i["type"] == "function_call"]
        outs = [i["call_id"] for i in pairs if i["type"] == "function_call_output"]
        assert calls == outs == ["call_x", "call_x_d2"]
    def test_cross_turn_reuse_far_apart_in_parallel_batch_is_stable(self):
        # Observed in a 500+ turn Antigravity session: a server-issued id reappeared
        # ~200 turns later inside a parallel batch, and Gemini rejected the whole
        # request with HTTP 400 INVALID_ARGUMENT until the reused id was renamed.
        def call(cid):
            return {"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [call("call_325040")]},
                {"role": "tool", "tool_call_id": "call_325040", "content": "a"}]
        for i in range(200):
            msgs += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
        msgs += [{"role": "assistant", "content": "", "tool_calls": [call("call_9"), call("call_325040")]},
                 {"role": "tool", "tool_call_id": "call_9", "content": "b"},
                 {"role": "tool", "tool_call_id": "call_325040", "content": "c"}]
        out = AIAgent._sanitize_api_messages(msgs)
        ids = [tc["id"] for m in out if m.get("tool_calls") for tc in m["tool_calls"]]
        assert len(ids) == len(set(ids)) == 3
        assert [m["tool_call_id"] for m in out[-2:]] == ["call_9", "call_325040_d2"]
        assert out[-3]["tool_calls"][1]["id"] == "call_325040_d2"
        # Sanitizing the sanitized copy again (every retry does) is a no-op.
        assert AIAgent._sanitize_api_messages(out) == out



# ---------------------------------------------------------------------------
# Phase 2a — _cap_delegate_task_calls
# ---------------------------------------------------------------------------

class TestCapDelegateTaskCalls:

    def test_excess_delegates_truncated(self):
        tcs = [make_tc("delegate_task") for _ in range(MAX_CONCURRENT_CHILDREN + 2)]
        out = AIAgent._cap_delegate_task_calls(tcs)
        delegate_count = sum(1 for tc in out if tc.function.name == "delegate_task")
        assert delegate_count == MAX_CONCURRENT_CHILDREN

    def test_non_delegate_calls_preserved(self):
        tcs = (
            [make_tc("delegate_task") for _ in range(MAX_CONCURRENT_CHILDREN + 1)]
            + [make_tc("terminal"), make_tc("web_search")]
        )
        out = AIAgent._cap_delegate_task_calls(tcs)
        names = [tc.function.name for tc in out]
        assert "terminal" in names
        assert "web_search" in names

    def test_at_limit_passes_through(self):
        tcs = [make_tc("delegate_task") for _ in range(MAX_CONCURRENT_CHILDREN)]
        out = AIAgent._cap_delegate_task_calls(tcs)
        assert out is tcs


    def test_empty_list_safe(self):
        assert AIAgent._cap_delegate_task_calls([]) == []


    def test_interleaved_order_preserved(self):
        delegates = [make_tc("delegate_task", f'{{"task":"{i}"}}')
                     for i in range(MAX_CONCURRENT_CHILDREN + 1)]
        t1 = make_tc("terminal", '{"cmd":"ls"}')
        w1 = make_tc("web_search", '{"q":"x"}')
        tcs = [delegates[0], t1, delegates[1], w1] + delegates[2:]
        out = AIAgent._cap_delegate_task_calls(tcs)
        expected = [delegates[0], t1, delegates[1], w1] + delegates[2:MAX_CONCURRENT_CHILDREN]
        assert len(out) == len(expected)
        for i, (actual, exp) in enumerate(zip(out, expected)):
            assert actual is exp, f"mismatch at index {i}"


# ---------------------------------------------------------------------------
# Phase 2b — _deduplicate_tool_calls
# ---------------------------------------------------------------------------

class TestDeduplicateToolCalls:

    def test_duplicate_pair_deduplicated(self):
        tcs = [
            make_tc("web_search", '{"query":"foo"}'),
            make_tc("web_search", '{"query":"foo"}'),
        ]
        out = AIAgent._deduplicate_tool_calls(tcs)
        assert len(out) == 1

    def test_duplicate_json_objects_with_reordered_keys_deduplicated(self):
        first = make_tc(
            "terminal",
            '{"command":"printf hello >> out.log","timeout":10}',
        )
        second = make_tc(
            "terminal",
            '{"timeout":10,"command":"printf hello >> out.log"}',
        )

        out = AIAgent._deduplicate_tool_calls([first, second])

        assert out == [first]

    def test_distinct_json_arguments_are_preserved(self):
        first = make_tc("terminal", '{"command":"one","timeout":10}')
        second = make_tc("terminal", '{"timeout":10,"command":"two"}')

        out = AIAgent._deduplicate_tool_calls([first, second])

        assert out == [first, second]

    def test_malformed_arguments_use_raw_string_for_deduplication(self):
        first = make_tc("terminal", '{"command":"one"')
        duplicate = make_tc("terminal", '{"command":"one"')
        distinct = make_tc("terminal", '{ "command":"one"')

        out = AIAgent._deduplicate_tool_calls([first, duplicate, distinct])

        assert out == [first, distinct]


    def test_empty_list_safe(self):
        assert AIAgent._deduplicate_tool_calls([]) == []


# ---------------------------------------------------------------------------
# Phase 2c — _uniquify_tool_call_ids
# ---------------------------------------------------------------------------

def make_tc_id(id_: str, name: str, arguments: str = "{}", call_id=None) -> types.SimpleNamespace:
    tc = types.SimpleNamespace()
    tc.id = id_
    if call_id is not None:
        tc.call_id = call_id
    tc.function = types.SimpleNamespace(name=name, arguments=arguments)
    return tc


class TestUniquifyToolCallIds:

    def test_distinct_calls_sharing_id_get_unique_ids(self):
        tcs = [
            make_tc_id("call_1", "read_file", '{"path":"a.txt"}'),
            make_tc_id("call_1", "read_file", '{"path":"b.txt"}'),
        ]
        out = AIAgent._uniquify_tool_call_ids(tcs)
        assert out is tcs
        assert tcs[0].id == "call_1"          # first occurrence untouched
        assert tcs[1].id == "call_1_d2"       # deterministic suffix
        assert len({tc.id for tc in tcs}) == 2

    def test_three_way_collision(self):
        tcs = [make_tc_id("x", "t", '{"a":1}'),
               make_tc_id("x", "t", '{"a":2}'),
               make_tc_id("x", "t", '{"a":3}')]
        AIAgent._uniquify_tool_call_ids(tcs)
        assert [tc.id for tc in tcs] == ["x", "x_d2", "x_d3"]


    def test_blank_and_missing_ids_left_for_fallback(self):
        tc_blank = make_tc_id("", "t1")
        tc_none = make_tc_id(None, "t2")
        tc_noattr = make_tc("t3")  # no .id attribute at all
        AIAgent._uniquify_tool_call_ids([tc_blank, tc_none, tc_noattr])
        assert tc_blank.id == ""
        assert tc_none.id is None
        assert not hasattr(tc_noattr, "id")

    def test_call_id_sibling_kept_consistent(self):
        # Responses-path objects carry call_id; build_assistant_message
        # prefers it, so the rename must update both.
        tcs = [make_tc_id("call_1", "t", '{"a":1}', call_id="call_1"),
               make_tc_id("call_1", "t", '{"a":2}', call_id="call_1")]
        AIAgent._uniquify_tool_call_ids(tcs)
        assert tcs[1].id == "call_1_d2"
        assert tcs[1].call_id == "call_1_d2"
        assert tcs[0].call_id == "call_1"

    def test_dict_entries_supported(self):
        tcs = [{"id": "c", "function": {"name": "t", "arguments": '{"a":1}'}},
               {"id": "c", "call_id": "c", "function": {"name": "t", "arguments": '{"a":2}'}}]
        AIAgent._uniquify_tool_call_ids(tcs)
        assert tcs[0]["id"] == "c"
        assert tcs[1]["id"] == "c_d2"
        assert tcs[1]["call_id"] == "c_d2"

    def test_empty_and_none_safe(self):
        assert AIAgent._uniquify_tool_call_ids([]) == []
        assert AIAgent._uniquify_tool_call_ids(None) is None

    def test_composite_responses_ids_collide_on_call_half(self):
        # "call_x|fc_y" composites pair on the call half; the rename must
        # keep the provider's response-item half intact.
        tcs = [make_tc_id("call_x|fc_1", "t", '{"a":1}'),
               make_tc_id("call_x|fc_2", "t", '{"a":2}')]
        AIAgent._uniquify_tool_call_ids(tcs)
        assert tcs[0].id == "call_x|fc_1"
        assert tcs[1].id == "call_x_d2|fc_2"


# ---------------------------------------------------------------------------
# _get_tool_call_id_static
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _get_tool_call_name_static
# ---------------------------------------------------------------------------

class TestGetToolCallNameStatic:


    def test_object_without_function_attr(self):
        tc = types.SimpleNamespace(id="call_1")
        assert AIAgent._get_tool_call_name_static(tc) == ""
