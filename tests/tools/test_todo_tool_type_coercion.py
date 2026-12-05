"""Tests for defensive type coercion in todo_tool (issue #14185).

Covers three crash patterns:
1. todos is a JSON string instead of a list
2. todos list contains non-dict items (e.g., bare strings)
3. Well-formed input continues to work unchanged
"""

import json
from types import SimpleNamespace

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from tools.arg_coercion import coerce_tool_args
from tools.todo_tool import TodoStore, todo_tool


class TestJsonStringCoercion:
    """Guard 1: the inline todo_list dispatch recovers when LLM sends todos as a JSON string."""

    def test_json_string_is_parsed_into_list(self):
        store = TodoStore()
        todos_str = json.dumps([
            {"id": "t1", "content": "Do A", "status": "pending"},
            {"id": "t2", "content": "Do B", "status": "in_progress"},
        ])
        agent = SimpleNamespace(_todo_store=store)
        result = json.loads(INLINE_TOOL_EXECUTORS["todo_list"](
            agent, {"todos": todos_str}, InlineToolContext(effective_task_id="t")))
        assert "error" not in result
        assert result["summary"]["total"] == 2
        # Order-agnostic: TodoStore._normalize_order may lift the in_progress
        # item ahead of earlier pending rows (#42649); this test only pins
        # JSON-string coercion, not ordering.
        by_id = {t["id"]: t for t in result["todos"]}
        assert set(by_id) == {"t1", "t2"}
        assert by_id["t2"]["status"] == "in_progress"


    def test_non_list_non_string_returns_error(self):
        store = TodoStore()
        result = json.loads(todo_tool(todos=42, store=store))
        assert "error" in result


class TestNonDictListItems:
    """Guards 2 & 3: _validate and _dedupe_by_id handle non-dict items."""

    def test_string_item_in_list_does_not_crash(self):
        store = TodoStore()
        result = store.write(["not-a-dict"])
        assert len(result) == 1
        assert result[0]["id"] == "?"
        assert result[0]["content"] == "(invalid item)"
        assert result[0]["status"] == "pending"


    def test_non_dict_items_via_todo_tool(self):
        """End-to-end: non-dict list items produce valid output, not a crash."""
        store = TodoStore()
        result = json.loads(todo_tool(todos=["bad", "also bad"], store=store))
        assert "error" not in result
        assert result["summary"]["total"] == 2
        assert result["summary"]["pending"] == 2


class TestWellFormedInputUnchanged:
    """Regression: normal usage must not be affected by the guards."""

    def test_normal_write_and_read(self):
        store = TodoStore()
        items = [
            {"id": "a", "content": "First", "status": "pending"},
            {"id": "b", "content": "Second", "status": "in_progress"},
        ]
        result = json.loads(todo_tool(todos=items, store=store))
        assert result["summary"]["total"] == 2
        assert result["summary"]["pending"] == 1
        assert result["summary"]["in_progress"] == 1


    def test_dedup_still_works(self):
        store = TodoStore()
        result = store.write([
            {"id": "1", "content": "v1", "status": "pending"},
            {"id": "1", "content": "v2", "status": "in_progress"},
        ])
        assert len(result) == 1
        assert result[0]["content"] == "v2"


def _register_todo_schema():
    """Register todo_list into the global registry so coerce_tool_args can read its schema."""
    import model_tools  # noqa: F401


class TestMisnestedEnvelopeCoercion:
    """#161117: the tool_call bridge can misnest a deferred tool's arguments
    one level deep (``{"todos": {"todos": [...]}}``). The coercer used to wrap
    that bare dict in a list, minting items whose required ``id`` was nested
    one level down so jsonschema rejected them with ``required: 'id'``.

    Against the real registry schema the misnested payload must validate.
    """

    def test_misnested_envelope_unwraps_one_level(self):
        _register_todo_schema()
        from tools.tool_search import validate_deferred_call_args

        items = [{"id": "1", "content": "x", "status": "pending"}]
        payload = {"todos": {"todos": items, "merge": False}}
        coerced = coerce_tool_args("todo_list", dict(payload))
        assert coerced["todos"] == items, f"expected unwrapped list, got {coerced['todos']!r}"
        assert validate_deferred_call_args("todo_list", coerced) is None

    def test_plain_bare_dict_stays_dict(self):
        """A bare dict that is NOT the misnested envelope is kept, not wrapped."""
        _register_todo_schema()

        payload = {"todos": {"id": "1", "content": "x", "status": "pending"}}
        coerced = coerce_tool_args("todo_list", dict(payload))
        assert isinstance(coerced["todos"], dict), coerced["todos"]

    def test_valid_list_untouched(self):
        _register_todo_schema()
        items = [{"id": "1", "content": "x", "status": "pending"}]
        coerced = coerce_tool_args("todo_list", {"todos": items})
        assert coerced["todos"] == items

    def test_json_string_items_still_parsed(self):
        """Existing behaviour: JSON-encoded array string is parsed, not wrapped."""
        _register_todo_schema()
        items = [{"id": "1", "content": "x", "status": "pending"}]
        payload = {"todos": json.dumps(items)}
        coerced = coerce_tool_args("todo_list", dict(payload))
        assert coerced["todos"] == items
