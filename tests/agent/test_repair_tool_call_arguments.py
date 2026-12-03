"""Tests for _repair_tool_call_arguments — malformed JSON repair pipeline."""

import json

import pytest

from agent.message_sanitization import (
    _insert_missing_commas,
    _repair_tool_call_arguments,
    parse_repaired_json,
)
class TestRepairToolCallArguments:
    """Verify each repair stage in the pipeline."""

    # -- Stage 1: empty / whitespace-only --

    def test_empty_string_returns_empty_object(self):
        assert _repair_tool_call_arguments("", "t") == "{}"



    # -- Stage 2: Python None literal --



    # -- Stage 3: trailing comma repair --


    # -- Stage 1.5: missing commas (#122711) --

    def test_missing_comma_between_members(self):
        # The reported class: a dropped separator between object members. The strict
        # parser reports "Expecting ',' delimiter" at the position AFTER the previous
        # value ends; insertion is parser-guided, so the comma lands in the right spot.
        result = _repair_tool_call_arguments(
            '{"date": "2026-09-25" "summary": "alle 10:30"}', "t")
        assert json.loads(result) == {"date": "2026-09-25", "summary": "alle 10:30"}

    def test_missing_comma_multiple_and_non_ascii(self):
        result = _repair_tool_call_arguments(
            '{"a": "à" "b": "è" "c": 1}', "t")
        assert json.loads(result) == {"a": "à", "b": "è", "c": 1}

    def test_missing_comma_between_array_elements(self):
        result = _repair_tool_call_arguments('{"items": ["a" "b"]}', "t")
        assert json.loads(result) == {"items": ["a", "b"]}

    def test_missing_comma_inside_truncated_text(self):
        # A dropped comma AND truncation together: closer-rebalancing closes the
        # structure, then comma insertion retries on the closed text.
        result = _repair_tool_call_arguments('{"a": 1 "b": 2', "t")
        assert json.loads(result) == {"a": 1, "b": 2}

    def test_inserted_comma_that_merges_two_entries_is_not_a_repair(self):
        # Dropped `},{` between two calls: the two entry bodies read as ONE object with a
        # missing separator. Inserting the comma makes it parse with `name`/`arguments`
        # twice, and json.loads keeps only the LAST entry — the first call would vanish.
        merged = '[{"name": "a", "arguments": {"x": 1} "name": "b", "arguments": {"y": 2}}]'
        assert _insert_missing_commas(merged) == merged  # refused: text returned untouched
        assert parse_repaired_json(merged) is None
        three = ('[{"name": "a", "arguments": {"x": 1} "name": "b", "arguments": {"y": 2} '
                 '"name": "c", "arguments": {"z": 3}}]')
        assert parse_repaired_json(three) is None

    def test_member_level_repeated_key_after_comma_insert_is_refused(self):
        # Same mechanism one level down: {"a": 1 "a": 2} is not a separator between two
        # members, it is one key given twice — which value did the model mean? Refuse on
        # both the bridge and the native path (the native one falls back to its usual
        # unrepairable handling, which the streaming path routes to the truncation ladder).
        assert parse_repaired_json('{"a": 1 "a": 2}') is None
        assert _repair_tool_call_arguments('{"a": 1 "a": 2}', "t") == "{}"

    def test_duplicate_key_guard_applies_to_repaired_text_only(self):
        # Scope boundary: strictly-valid input never reaches a repair, so its handling
        # (json.loads keeps the last of repeated keys) is byte-identical to upstream —
        # this PR's contract is the repair path, not re-validating what already parses.
        strict_dup = '[{"name": "a", "arguments": {"x": 1},"name": "b", "arguments": {"y": 2}}]'
        assert parse_repaired_json(strict_dup) == [{"name": "b", "arguments": {"y": 2}}]
        # A trailing-comma strip is still repaired text, so a repeated key is still refused.
        trailing_dup = ('[{"name": "a", "arguments": {"x": 1,},"name": "b", '
                        '"arguments": {"y": 2},}]')
        assert parse_repaired_json(trailing_dup) is None

    def test_duplicate_key_guard_is_document_wide(self):
        # The hook sees every object in the repaired text, at any depth: a repeated key
        # inside a nested argument object is as ambiguous as a repeated entry-level member
        # (which value did the model mean? plain json.loads would keep the last silently),
        # so the repair is refused there too, not only when the merged members sit at the
        # entry level. Same on the native path, which falls back to its usual unrepairable
        # handling.
        nested_dup = '[{"name": "x", "arguments": {"k": 1 "k": 1}}]'
        assert _insert_missing_commas(nested_dup) == nested_dup  # refused: text returned untouched
        assert parse_repaired_json(nested_dup) is None
        assert parse_repaired_json('[{"name": "x", "arguments": {"o": {"k": 1 "k": 2}}}]') is None
        assert _repair_tool_call_arguments('{"o": {"k": 1 "k": 1}}', "t") == "{}"
        # Refusal is per document: a genuine, unambiguous dropped comma in one entry does
        # not rescue a strictly-valid repeated key nested in ANOTHER entry. A repair is
        # accepted only if no key repeats anywhere in the repaired text.
        mixed = ('[{"name": "x", "arguments": {"k": 1 "j": 1}},'
                 '{"name": "y", "arguments": {"o": {"z": 1,"z": 2}}}]')
        assert parse_repaired_json(mixed) is None
        # The other side of the boundary: a nested dropped comma between DISTINCT keys
        # is a real repair on both paths.
        assert parse_repaired_json('[{"name": "x", "arguments": {"k": 1 "j": 2}}]') == [
            {"name": "x", "arguments": {"k": 1, "j": 2}}]
        assert json.loads(_repair_tool_call_arguments('{"o": {"k": 1 "j": 2}}', "t")) == {
            "o": {"k": 1, "j": 2}}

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

    # -- Valid JSON passthrough (this path is via except, but still works) --


    # -- Combined repairs --



    # -- Stage 0: strict=False (literal control chars in strings) --
    # llama.cpp backends sometimes emit literal tabs/newlines inside JSON
    # string values. strict=False accepts these; we re-serialise to the
    # canonical wire form (#12068).




    # -- Stage 4: control-char escape fallback --


