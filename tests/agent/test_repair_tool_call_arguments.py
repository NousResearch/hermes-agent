"""Tests for _repair_tool_call_arguments — malformed JSON repair pipeline."""

import json

import pytest

from agent.message_sanitization import _repair_tool_call_arguments
class TestRepairToolCallArguments:
    """Verify each repair stage in the pipeline."""

    # -- Stage 1: empty / whitespace-only --

    def test_empty_string_returns_empty_object(self):
        assert _repair_tool_call_arguments("", "t") == "{}"



    # -- Stage 2: Python None literal --



    # -- Stage 3: trailing comma repair --


    def test_trailing_comma_in_array(self):
        result = _repair_tool_call_arguments('{"a": [1, 2,]}', "t")
        parsed = json.loads(result)
        assert parsed == {"a": [1, 2]}


    # -- Stage 4: unclosed brackets --



    # -- Stage 5: excess closing delimiters --



    # -- Stage 6: last resort --


    def test_unrepairable_partial_returns_empty_object(self):
        # Truncated in the middle of a string key — bracket closing won't help
        assert _repair_tool_call_arguments('{"truncated": "val', "t") == "{}"

    def test_unrepairable_garbage_returns_empty_object(self):
        # No JSON structure to reconstruct: brackets/closing quotes cannot help.
        assert _repair_tool_call_arguments("garbage no json", "t") == "{}"

    def test_braces_inside_string_values_do_not_skew_the_balance(self):
        # A "}" inside a value must not be counted as closing the object: naive counting
        # sees 2 "}"-worth of closes for 1 "{" and drops a repairable call to "{}".
        result = _repair_tool_call_arguments('{"code": "}", "x": 1', "t")
        assert json.loads(result) == {"code": "}", "x": 1}

    def test_truncated_nested_array_closes_in_stack_order(self):
        # {"items": [{"n": 1}, {"n": 2 needs "}]} appended (stack order), not "}}" —
        # count-based appending grouped all braces before all brackets and never parsed.
        result = _repair_tool_call_arguments('{"items": [{"n": 1}, {"n": 2', "t")
        assert json.loads(result) == {"items": [{"n": 1}, {"n": 2}]}

    # -- Balanced but misnested: the "]" of an array of objects dropped, a "}" closing in
    # its place (#115061, deepseek-v4-flash via a portal). Counts balance, so nothing can be
    # appended; the missing closer has to be inserted BEFORE the misplaced one. --

    @pytest.mark.parametrize("raw, expected", [
        ('{"a": [{"b": 1}, {"c": 2}}]}', {"a": [{"b": 1}, {"c": 2}]}),
        ('{"edits": [{"path": "a.py", "mode": "w"}, {"path": "b.py", "mode": "w"}}',
         {"edits": [{"path": "a.py", "mode": "w"}, {"path": "b.py", "mode": "w"}]}),
        ('{"tool": "edit", "args": {"items": [{"k": 1}, {"k": 2}}}}',
         {"tool": "edit", "args": {"items": [{"k": 1}, {"k": 2}]}}),
        ('{"calls": [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {"y": 2}}}',
         {"calls": [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {"y": 2}}]}),
        ('{"a": [1, 2}', {"a": [1, 2]}),
    ])
    def test_misnested_closer_is_inserted_before_the_misplaced_one(self, raw, expected):
        assert json.loads(_repair_tool_call_arguments(raw, "t")) == expected

    # -- Pass 6: right-to-left candidate order + scalar-join guard (review F1/F2) --
    # The dominant malformation is an extra TRAILING closer; the minimal faithful
    # repair removes it (preserving sibling structure) instead of an inner closer
    # that re-parents a following sibling into a child container. Numeric syntax
    # (decimal point, exponent sign) must not fuse two scalar fragments into a
    # new token.

    @pytest.mark.parametrize("raw, expected", [
        # F1: sibling-capture — deleting the inner closer would pull the sibling
        # into the child array; right-to-left removes the extra trailing closer.
        ('{"b":[[1],1]]}', {"b": [[1], 1]}),
        ('{"b":[["a"],"b"]]}', {"b": [["a"], "b"]}),
        ('{"b":[[{"x":1}],{"y":2}]]}', {"b": [[{"x": 1}], {"y": 2}]}),
        ('{"b":[[true],false]]}', {"b": [[True], False]}),
        ('{"b":[[1],null]]}', {"b": [[1], None]}),
        # F1 variant with trailing content: the trim loop drops one excess "}"
        # first, then Pass 6 removes the extra "]" preserving both "b" and "c".
        ('{"b":[[1],1]],"c":2}}', {"b": [[1], 1], "c": 2}),
        # F2: numeric syntax — deletion would fuse 1|.5 → 1.5, 1e|-2 → 1e-2,
        # 2e|-3 → 2e-3; the extended scalar-join guard rejects, fail-closed {}.
        ('{"x":[1,].5]}', {}),
        ('{"x":[1e,]-2]}', {}),
        ('{"x":[2e,]-3,4]}', {}),
        # Original numeric-join witnesses (regression: must stay {}).
        ('{"x":[1,]2]}', {}),
        ('{"x":[1,2,]3]}', {}),
        ('{"x":[1,]2,3]}', {}),
    ])
    def test_pass6_right_to_left_and_scalar_join_guard(self, raw, expected):
        assert json.loads(_repair_tool_call_arguments(raw, "t")) == expected

    def test_pass6_attempt_cap_fails_closed(self, monkeypatch):
        # The explicit cost bound (_PASS6_MAX_ATTEMPTS) bounding Pass 6's quadratic
        # cost on pathological inputs: verify the cap mechanism (break -> unrepairable
        # -> "{}"). The input needs 2 deletion attempts (tail "]" fails, extra "}"
        # succeeds): under the default cap it is repaired; with the cap lowered to 1
        # the second attempt is abandoned at the bound -> fail-closed "{}".
        import agent.message_sanitization as ms
        raw = '[{"a":1},{"a":2}}]'
        # Baseline: default cap -> repaired (2 attempts, far under the bound)
        assert json.loads(ms._repair_tool_call_arguments(raw, "t")) == [{"a": 1}, {"a": 2}]
        # Cap lowered to 1 -> second attempt abandoned -> fail-closed
        monkeypatch.setattr(ms, "_PASS6_MAX_ATTEMPTS", 1)
        assert ms._repair_tool_call_arguments(raw, "t") == "{}"

    # -- Valid JSON passthrough (this path is via except, but still works) --


    # -- Combined repairs --



    # -- Stage 0: strict=False (literal control chars in strings) --
    # llama.cpp backends sometimes emit literal tabs/newlines inside JSON
    # string values. strict=False accepts these; we re-serialise to the
    # canonical wire form (#12068).




    # -- Stage 4: control-char escape fallback --


