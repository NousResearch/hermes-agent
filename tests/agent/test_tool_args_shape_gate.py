"""Executor shape gate + health-walk lines for tool-call arguments (#125368 follow-up).

``_parse_tool_arguments`` is the pre-execution shape gate: after parse+repair the arguments
must be a JSON object, or the call is refused BEFORE execution with a complaint naming the
actual type. Every rejection class emits a WARNING line the health walk can read; repaired
slips log through ``_repair_tool_call_arguments`` itself."""

import json
import logging

import pytest

from agent.tool_executor import _parse_tool_arguments


class TestExecutorShapeGate:
    def test_object_arguments_pass_through(self):
        args, error = _parse_tool_arguments('{"query": "hermes", "limit": 5}', "web_search")
        assert args == {"query": "hermes", "limit": 5}
        assert error is None

    @pytest.mark.parametrize("raw, got_type", [
        ("[1, 2]", "list"),        # the #125368 repro shape: valid JSON, not an object
        ("42", "int"),
        ('"just a string"', "str"),
        ("true", "bool"),
        ("null", "NoneType"),      # parsed null must still be refused WITH its type named
    ])
    def test_valid_json_non_object_is_refused_with_the_type_named(self, raw, got_type):
        args, error = _parse_tool_arguments(raw, "web_search")
        assert args == {}
        assert error is not None
        payload = json.loads(error)
        assert payload["error"] == "Invalid tool arguments"
        assert f"(got {got_type})" in payload["message"]
        assert "JSON object" in payload["message"]  # pinned by test_malformed_tool_arguments

    @pytest.mark.parametrize("raw", ["", "   ", "not-json", '{"query": "cut off'])
    def test_blank_and_undecodable_and_cut_shaped_stay_refused(self, raw):
        # A truncated prefix is never silently emptied into "{}" at this boundary: the
        # rejection names it (cut-shaped rule mirrors the stream-assembly boundary).
        args, error = _parse_tool_arguments(raw, "web_search")
        assert args == {}
        assert error is not None
        assert json.loads(error)["error"] == "Invalid tool arguments"

    def test_complete_document_syntax_slip_is_repaired_before_execution(self):
        # Defence in depth: a dispatch path that skipped turn validation still receives the
        # rulebook's repair (here: the trailing comma) instead of a rejection.
        args, error = _parse_tool_arguments('{"query": "x", "limit": 5,}', "web_search")
        assert error is None
        assert args == {"query": "x", "limit": 5}

    def test_excess_closer_shape_is_trimmed_and_adopted(self):
        # B3 narrowing: the gate refuses only UNCLOSED structures (either net delimiter
        # count > 0). An excess closer ({"query": "x"}} nets -1 brace) trims back to a
        # parseable document and is adopted — the base behaviour the exact-(0, 0) equality
        # check had wrongly refused.
        args, error = _parse_tool_arguments('{"query": "x"}}', "web_search")
        assert error is None
        assert args == {"query": "x"}

    def test_nested_truncation_ending_on_a_closer_stays_refused(self):
        # Cut mid-array after a nested object's `}`: ends with a closer, but the outer object
        # and array never finished. The shape nets +1 brace AND +1 bracket (unclosed
        # structure), so the net-count gate refuses it instead of executing a silently
        # completed array — an endswith(("}", "]")) completeness test adopted it.
        args, error = _parse_tool_arguments('{"a": [1, {"b": 2}', "show_blocks")
        assert args == {}
        assert error is not None
        assert json.loads(error)["error"] == "Invalid tool arguments"

    def test_string_brace_truncated_shape_is_refused(self):
        # Discriminating pin for the string-aware half of the gate: a truncated object
        # whose "}" rides INSIDE a string value. String-aware counts net +1 brace
        # (unclosed → refused); raw str.count would net 0 and silently adopt the repaired
        # document instead. Probed at head before pinning: refused.
        args, error = _parse_tool_arguments('{"a": "}", "b": 1', "show_blocks")
        assert args == {}
        assert error is not None
        assert json.loads(error)["error"] == "Invalid tool arguments"

    def test_duplicate_key_shape_is_refused_at_the_shape_gate(self):
        # {"a": 1 "a": 2}: no surviving pass heals it (the missing-comma candidate pass
        # that once merged the repeated key is withdrawn), so the repair returns the loud
        # "{}" and the gate refuses — altered content never executes.
        args, error = _parse_tool_arguments('{"a": 1 "a": 2}', "show_blocks")
        assert args == {}
        assert error is not None
        assert json.loads(error)["error"] == "Invalid tool arguments"

    def test_gate_rejection_emits_a_health_walk_line(self, caplog):
        with caplog.at_level(logging.WARNING, logger="agent.tool_executor"):
            _parse_tool_arguments("[1]", "web_search")
        assert any("Shape gate rejected tool-call arguments for web_search" in record.getMessage()
                   for record in caplog.records)

    @pytest.mark.parametrize("raw", ["", "   ", "not-json", None, '{"query": "cut off'])
    def test_undecodable_and_blank_rejections_emit_a_health_walk_line_naming_the_tool(self, raw, caplog):
        # Every rejection class logs with the tool name — including blank/undecodable args
        # that skip repair entirely (previously silent).
        with caplog.at_level(logging.WARNING, logger="agent.tool_executor"):
            args, error = _parse_tool_arguments(raw, "web_search")
        assert args == {}
        assert error is not None
        assert any("Shape gate rejected tool-call arguments for web_search" in record.getMessage()
                   for record in caplog.records)

    def test_clean_call_emits_no_repair_or_gate_log(self, caplog):
        with caplog.at_level(logging.WARNING, logger="agent.tool_executor"):
            _parse_tool_arguments('{"query": "x"}', "web_search")
        assert [r for r in caplog.records if "tool-call arguments" in r.getMessage()] == []
