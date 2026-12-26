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

    # -- Pass 6 round 3: structural faithfulness guard (mid-array inserted closer) --
    # Right-to-left ORDER alone is a heuristic: when the extra "]" sits mid-array the
    # tail is balanced, no tail deletion parses, and a later original closer also parses
    # by re-parenting the following token across a container boundary. The boundary
    # guard (stack-top comparison at the first following token) rejects the re-parenting
    # deletion and the faithful mid-array deletion wins; tail deletions (nothing follows)
    # stay exempt so the trailing-extra-closer captures above are unaffected.

    @pytest.mark.parametrize("raw, expected", [
        # String witness (review round 3): the faithful deletion restores ["x",true] as
        # one inner array; deleting the "]" after "true" instead moves the object into
        # the array ({"a":[["x"],true,{"k0":"x"}]}).
        ('{"a":[["x"],true],{"k0":"x"}]}', {"a": [["x", True], {"k0": "x"}]}),
        # Numeric witness: the same re-parenting shape with integers.
        ('{"a":[[1],2],{"x":3}]}', {"a": [[1, 2], {"x": 3}]}),
        # Nested random-insertion witness: the inserted "]" sits two levels deep.
        ('{"root0":{"k0":0,"k1":true,"k2":[["x"],true],{"k0":"x"}]},"root1":1,"root2":{"n":1}}',
         {"root0": {"k0": 0, "k1": True, "k2": [["x", True], {"k0": "x"}]},
          "root1": 1, "root2": {"n": 1}}),
    ])
    def test_pass6_mid_array_faithful_deletion_beats_later_original_closer(self, raw, expected):
        assert json.loads(_repair_tool_call_arguments(raw, "t")) == expected

    def test_pass6_boundary_guard_criteria(self):
        # Unit-level: the guard compares the innermost container enclosing the first
        # following token between the malformed source and the deletion result.
        import agent.message_sanitization as ms
        src = '{"a":[["x"],true],{"k0":"x"}]}'
        idx_inserted = src.index("]")                        # the inserted "]" after "x"
        idx_after_true = src.index("]", src.index("true"))   # the original "]" after true
        idx_tail = src.rindex("}")                           # tail deletion: nothing follows
        # Faithful deletion of the inserted closer: enclosure restored → no crossing.
        assert ms._pass6_deletion_crosses_boundary(src, idx_inserted) is False
        # Deleting the original "]" after "true" moves the object into the array.
        assert ms._pass6_deletion_crosses_boundary(src, idx_after_true) is True
        # Tail deletion is exempt (no following token to re-parent).
        assert ms._pass6_first_following_token(src, idx_tail) == -1
        assert ms._pass6_deletion_crosses_boundary(src, idx_tail) is False

    def test_pass6_bracket_stack_top_exempts_only_the_deletion_point(self):
        # skip_idx exempts the deletion target from mismatch reporting; a DIFFERENT
        # mismatched closer still poisons the reference walk (mismatch_seen=True).
        import agent.message_sanitization as ms
        src = '{"a":[["x"],true],{"k0":"x"}]}'
        # Walk to the "{" of {"k0":"x"} (index 18): stack top is "{" (both "]" popped).
        top, bad = ms._bracket_stack_top(src, 18)
        assert (top, bad) == ("{", False)
        # Exempting the "]" at index 16 (a genuine closer there) pops normally.
        top, bad = ms._bracket_stack_top(src, 18, skip_idx=16)
        assert (top, bad) == ("{", False)
        # A mismatched closer AWAY from skip_idx reports the anomaly.
        top, bad = ms._bracket_stack_top(src, 29, skip_idx=10)
        assert bad is True
        # An EXCESS closer at skip_idx is stepped over without poisoning the walk
        # (the F1-variant shape: two adjacent "]" where the second is the extra one).
        f1 = '{"b":[[1],1]],"c":2}'
        top, bad = ms._bracket_stack_top(f1, 14, skip_idx=12)
        assert (top, bad) == ("{", False)   # idx12 excess "]" exempted; top = "{"
        top, bad = ms._bracket_stack_top(f1, 14)
        assert bad is True                  # without exemption the excess "]" poisons

    # -- Pass 6 round 4 polish: root-object premature closer (syntax-repair check
    # widened to src_top in ("[", None)) --
    # {"a":{"x":1}},"z":2} — the extra "}" (index 12) prematurely pops the root
    # object before sibling key "z":2 (src_top None at t); the widened check excuses
    # the bare key "z" lifted into the root "{" (res_top "{") → faithful. Verified at
    # the guard level: the integration path tail-trims the trailing "}" first (the
    # preamble bounds excess closers), so this witness exercises the guard unit the
    # polish widens. Cross-container re-parenting stays rejected (res_top must be "{").
    def test_pass6_root_object_premature_closer_guard(self):
        import agent.message_sanitization as ms
        src = '{"a":{"x":1}},"z":2}'
        assert ms._pass6_deletion_crosses_boundary(src, 12) is False

    # -- Valid JSON passthrough (this path is via except, but still works) --


    # -- Combined repairs --



    # -- Stage 0: strict=False (literal control chars in strings) --
    # llama.cpp backends sometimes emit literal tabs/newlines inside JSON
    # string values. strict=False accepts these; we re-serialise to the
    # canonical wire form (#12068).




    # -- Stage 4: control-char escape fallback --


