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

    def test_excess_closer_trim_is_string_aware(self):
        # Regression pin for the string-aware excess-closer trim: the loop decides on NET
        # delimiters counted OUTSIDE strings (_net_delimiter_counts), so a "}" riding inside
        # a value never reads as an extra closer. Pinned shape: brace-inside-string payload
        # with a trailing comma — the strip pass removes the comma, then the loop trims the
        # excess closer. (Round-4 mutant check: swapping raw fixed.count arithmetic back
        # into the loop left this file green and diverged on 0 of 1,095 structured shapes —
        # the pin guards the shape class, not a mutation the suite could kill.)
        result = _repair_tool_call_arguments('{"code": "}", "x": 1,}}', "t")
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

    # -- Valid JSON passthrough (this path is via except, but still works) --

    # -- Combined repairs --



    # -- Stage 0: strict=False (literal control chars in strings) --
    # llama.cpp backends sometimes emit literal tabs/newlines inside JSON
    # string values. strict=False accepts these; we re-serialise to the
    # canonical wire form (#12068).




    # -- Stage 4: control-char escape fallback --


class TestRepairFloorAndHappyPath:
    """What the rulebook does NOT heal (loud '{}'), what pass 0 canonicalises untouched,
    and the control-char repair. The missing-comma / unquoted-key expansion (passes 4a/4b)
    was withdrawn pending a maintainer-recorded exception on the AGENTS.md rubric line —
    see the PR body's withdrawal note; the counters shipped here quantify the fault rate
    that would bring those passes back."""

    def test_bare_value_stays_unrepaired(self):
        # A bare value is not a fault class the rulebook heals (quoting it would be a guess
        # about intent); no surviving pass touches it → loud '{}' + WARNING.
        assert _repair_tool_call_arguments('{"query": x}', "t") == "{}"

    def test_trailing_unterminated_string_stays_unrepairable(self):
        # Same philosophy as _rebalance_json_closers' None: an open string is unrecoverable —
        # no pass guesses its content, even ahead of a repairable structural slip.
        assert _repair_tool_call_arguments('{a: "val', "t") == "{}"

    # -- Happy path: byte-identical passthrough (no corruption of a good document) --

    def test_valid_documents_are_canonicalised_by_pass_zero(self):
        raw = '{"query": "hermes", "limit": 5, "nested": {"a": [1, 2]}}'
        result = _repair_tool_call_arguments(raw, "t")
        # Pass 0 (strict parse + compact re-serialisation) owns valid documents; the
        # structural passes only run when parsing failed, so this is canonical output.
        assert result == json.dumps(json.loads(raw), separators=(",", ":"))

    def test_literal_control_chars_in_strings_are_escaped(self):
        raw = '{"text": "line1\nline2\ttab"}'  # real newline + tab inside the string
        assert json.loads(_repair_tool_call_arguments(raw, "t")) == {"text": "line1\nline2\ttab"}
