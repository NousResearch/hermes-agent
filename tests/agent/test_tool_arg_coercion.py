"""Tests for tool argument type coercion.

When LLMs return tool call arguments, they frequently put numbers as strings
("42" instead of 42) and booleans as strings ("true" instead of true).
coerce_tool_args() fixes these type mismatches by comparing argument values
against the tool's JSON Schema before dispatch.
"""

import json
from unittest.mock import patch

import pytest

import tools.schemas
from model_tools import handle_function_call
from tools.arg_coercion import (
    coerce_tool_args,
    _coerce_value,
    _coerce_number,
    _coerce_boolean,
    _schema_accepts_kind,
    _normalize_json_strings_for_schema,
)


# ── Low-level coercion helpers ────────────────────────────────────────────


class TestCoerceNumber:
    """Unit tests for _coerce_number."""

    def test_integer_only_rejects_float(self):
        """When integer_only=True, "3.14" should stay as string."""
        result = _coerce_number("3.14", integer_only=True)
        assert result == "3.14"
        assert isinstance(result, str)











class TestCoerceBoolean:
    """Unit tests for _coerce_boolean."""

    def test_one_zero_not_coerced(self):
        """'1' and '0' are not boolean values."""
        assert _coerce_boolean("1") == "1"
        assert _coerce_boolean("0") == "0"



class TestCoerceValue:
    """Unit tests for _coerce_value."""

    def test_array_type_parsed_from_json_string(self):
        """Stringified JSON arrays are parsed into native lists."""
        assert _coerce_value('["a", "b"]', "array") == ["a", "b"]
        assert _coerce_value("[1, 2, 3]", "array") == [1, 2, 3]







# ── Full coerce_tool_args with registry ───────────────────────────────────


class TestCoerceToolArgs:
    """Integration tests for coerce_tool_args using the tool registry."""

    def test_drops_unset_placeholders_only_where_schema_rejects_them(self):
        """``""``/``null``/``{}`` at an optional field whose type cannot hold it means "unset", so the
        handler default applies. A required field, or a schema that may accept the value, keeps it."""
        props = {
            "limit": {"type": "integer"}, "flag": {"type": "boolean"}, "ratio": {"type": ["number", "null"]},
            "notify": {"anyOf": [{"type": "boolean"}, {"type": "array"}]}, "count": {"$ref": "#/$defs/Count"},
            "need": {"type": "integer"}, "path": {"type": "string"}, "either": {"type": ["integer", "string"]},
            "mode": {"type": "string", "enum": ["a", None]}, "cfg": {"type": "object"},
        }
        schema = {"parameters": {"type": "object", "properties": props, "required": ["need"],
                                 "$defs": {"Count": {"type": "integer"}}}}
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            blank = coerce_tool_args("test_tool", dict.fromkeys(props, ""))
            null = coerce_tool_args("test_tool", dict.fromkeys(props))
            empty = coerce_tool_args("test_tool", {"limit": {}, "cfg": {}})
        assert blank == {"need": "", "path": "", "either": "", "mode": "", "cfg": ""}
        assert null == {"ratio": None, "notify": None, "need": None, "either": None, "mode": None}
        assert empty == {"cfg": {}}

    def test_a_blank_or_null_that_clears_a_setting_still_reaches_the_handler(self):
        """A cron job's run limit is removed with a blank, and a nullable union of literals with null."""
        from tools.schema_sanitizer import collapse_const_unions, strip_nullable_unions
        import tools.cronjob_tools
        args = {"action": "update", "job_id": "j", "repeat": "", "jitter_seconds": "", "limit": ""}
        coerced = coerce_tool_args("cronjob_manage", dict(args))
        assert (coerced["repeat"], coerced["jitter_seconds"]) == ("", "")
        assignee = collapse_const_unions(strip_nullable_unions(
            {"anyOf": [{"oneOf": [{"const": "alice"}, {"const": "bob"}]}, {"type": "null"}]}, keep_nullable_hint=True))
        schema = {"name": "t", "parameters": {"type": "object", "properties": {"assignee": assignee}}}
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            assert coerce_tool_args("t", {"assignee": None}) == {"assignee": None}

    @pytest.mark.parametrize("unset", ["", None])
    def test_search_files_runs_with_every_optional_number_unset(self, tmp_path, unset):
        """Live symptom: ``context: ""`` failed the whole search with ``'>' not supported between
        instances of 'str' and 'int'``."""
        (tmp_path / "a.txt").write_text("needle\n", encoding="utf-8")
        out = handle_function_call("search_files", {
            "pattern": "needle", "path": str(tmp_path), "limit": unset, "offset": unset, "context": unset})
        assert "error" not in json.loads(out) and "needle" in out

    def test_strips_unmatched_trailing_tool_argument_closers(self):
        schema = {"parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "command": {"type": "string"},
        }}}
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            args = {
                "path": "docs/architecture.md</arg_value>>",
                "command": "pwd</parameter>",
            }
            result = coerce_tool_args("test_tool", args)
            assert result == {"path": "docs/architecture.md", "command": "pwd"}

    def test_does_not_strip_closers_from_unrelated_string_arguments(self):
        schema = {"parameters": {"type": "object", "properties": {
            "code": {"type": "string"},
            "xml": {"type": "string"},
            "description": {"type": "string"},
        }}}
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            args = {
                "code": 'print("</parameter>")',
                "xml": "<parameter>value</parameter>",
                "description": "The literal suffix is </parameter>",
            }
            result = coerce_tool_args("test_tool", args)
            assert result == args

    def test_real_read_file_schema(self):
        """Test against the actual read_file schema from the registry."""
        # This uses the real registry — read_file should be registered
        args = {"path": "foo.py", "offset": "10", "limit": "100"}
        result = coerce_tool_args("read_file", args)
        assert result["path"] == "foo.py"
        assert result["offset"] == 10
        assert isinstance(result["offset"], int)
        assert result["limit"] == 100
        assert isinstance(result["limit"], int)


# ── Schema-guided nested JSON-string normalization (cline/cline#11803) ─────


class TestSchemaAcceptsKind:
    """Unit tests for _schema_accepts_kind."""

    def test_non_dict(self):
        assert _schema_accepts_kind(None, "array") is False

    def test_recursive_union_refs_keep_noncyclic_alternatives(self):
        for union_key in ("anyOf", "oneOf", "allOf"):
            root = {"$defs": {"Node": {
                union_key: [{"$ref": "#/$defs/Node"}, {"type": "object"}],
            }}}
            schema = {"type": "array", "items": {"$ref": "#/$defs/Node"}}
            assert _schema_accepts_kind(root["$defs"]["Node"], "array", root) is False
            assert _normalize_json_strings_for_schema(
                ['{"street": "Alpha Ave"}'], schema, root,
            ) == [{"street": "Alpha Ave"}]


class TestNormalizeJsonStringsForSchema:
    """Unit tests for _normalize_json_strings_for_schema (the recursive pass)."""

    def test_parses_json_string_array_when_schema_expects_array(self):
        schema = {"type": "array", "items": {"type": "string"}}
        out = _normalize_json_strings_for_schema('["git status", "bun test"]', schema)
        assert out == ["git status", "bun test"]




    def test_native_list_preserved_identity(self):
        schema = {"type": "array", "items": {"type": "object", "properties": {}}}
        value = [{"id": "1"}]
        # Nothing to change — same object back (no-op identity preserved).
        assert _normalize_json_strings_for_schema(value, schema) is value

    def test_non_dict_schema_returns_value(self):
        assert _normalize_json_strings_for_schema("x", None) == "x"


class TestCoerceToolArgsNested:
    """Integration: nested JSON-string elements/fields are normalized via the
    registry schema, while legitimate string fields are preserved."""

    def _array_of_objects_schema(self):
        return {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                            },
                        },
                    },
                },
            },
        }

    def test_array_elements_as_json_strings_are_parsed(self):
        schema = self._array_of_objects_schema()
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            args = {"items": ['{"id": "1", "content": "x"}']}
            result = coerce_tool_args("test_tool", args)
            assert result["items"] == [{"id": "1", "content": "x"}]

    def test_nested_scalar_strings_coerced_to_item_schema(self):
        """``"2"`` inside a container follows the same rule as a top-level ``"2"``."""
        schema = {"parameters": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "count": {"type": "integer"}, "size": {"type": ["integer", "null"]}, "label": {"type": "string"}}}},
            "flags": {"type": "array", "items": {"type": "boolean"}},
        }}}
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            result = coerce_tool_args("test_tool", {
                "items": [{"count": "2", "size": "3", "label": "4"}], "flags": ["true", "no"]})
        assert result == {"items": [{"count": 2, "size": 3, "label": "4"}], "flags": [True, "no"]}

    def test_object_arg_referenced_via_defs_is_parsed(self):
        schema = {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "$defs": {
                    "Address": {
                        "type": "object",
                        "properties": {
                            "street": {"type": "string"},
                            "zip": {"type": "string"},
                        },
                    },
                },
                "properties": {
                    "address": {"$ref": "#/$defs/Address"},
                },
            },
        }
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            args = {"address": '{"street": "Alpha Ave", "zip": "A-001"}'}
            result = coerce_tool_args("test_tool", args)
            assert result["address"] == {
                "street": "Alpha Ave",
                "zip": "A-001",
            }

    def test_scalar_args_behind_a_ref_are_coerced(self):
        schema = {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "$defs": {"Count": {"type": "integer"}, "Flag": {"type": "boolean"}},
                "properties": {
                    "count": {"$ref": "#/$defs/Count"},
                    "verbose": {"$ref": "#/$defs/Flag", "description": "a keyword beside $ref"},
                },
            },
        }
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            result = coerce_tool_args("test_tool", {"count": "5", "verbose": "true"})
            assert result == {"count": 5, "verbose": True}

    def test_ref_paths_through_arrays_and_percent_escapes_resolve(self):
        schema = {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "$defs": {"My Type": {"type": "integer"}},
                "properties": {
                    "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    # zod-to-json-schema points a reused schema at its first occurrence by path.
                    "offset": {"$ref": "#/properties/limit/anyOf/0"},
                    "page": {"$ref": "#/$defs/My%20Type"},
                },
            },
        }
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            result = coerce_tool_args("test_tool", {"offset": "7", "page": "3"})
            assert result == {"offset": 7, "page": 3}

    def test_malformed_pointer_escape_is_left_unresolved(self):
        schema = {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "$defs": {"a~2b": {"type": "integer"}},
                "properties": {"count": {"$ref": "#/$defs/a~2b"}},
            },
        }
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            assert coerce_tool_args("test_tool", {"count": "5"}) == {"count": "5"}

    def test_sanitized_keys_behind_a_ref_map_back_to_wire_names(self):
        # Providers reject keys like "first name"; the sanitizer renames them in $defs too.
        schema = {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "$defs": {"Person": {"type": "object", "properties": {"first name": {"type": "string"}}}},
                "properties": {"person": {"$ref": "#/$defs/Person"}},
            },
        }
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            result = coerce_tool_args("test_tool", {"person": {"first_name": "Ada"}})
            assert result == {"person": {"first name": "Ada"}}

    def test_array_item_referenced_via_defs_is_parsed(self):
        schema = {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "$defs": {
                    "Address": {
                        "type": "object",
                        "properties": {"street": {"type": "string"}},
                    },
                },
                "properties": {
                    "addresses": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/Address"},
                    },
                },
            },
        }
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            args = {"addresses": ['{"street": "Alpha Ave"}']}
            result = coerce_tool_args("test_tool", args)
            assert result["addresses"] == [{"street": "Alpha Ave"}]

    def test_external_and_cyclic_refs_are_preserved(self):
        for ref, definitions in (
            ("https://example.com/address.json", {}),
            ("#/$defs/Address", {"Address": {"$ref": "#/$defs/Address"}}),
        ):
            schema = {
                "name": "test_tool",
                "description": "test",
                "parameters": {
                    "type": "object",
                    "$defs": definitions,
                    "properties": {"address": {"$ref": ref}},
                },
            }
            with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
                raw = '{"street": "Alpha Ave"}'
                result = coerce_tool_args("test_tool", {"address": raw})
                assert result["address"] == raw


    def test_string_subfield_with_json_content_preserved(self):
        """A string-typed sub-field whose value looks like JSON must NOT be parsed."""
        schema = self._array_of_objects_schema()
        with patch("tools.arg_coercion.registry.get_schema", return_value=schema):
            args = {"items": [{"id": "1", "content": '{"not": "parsed"}'}]}
            result = coerce_tool_args("test_tool", args)
            assert result["items"][0]["content"] == '{"not": "parsed"}'



    def test_real_todo_schema_element_strings(self):
        """Against the real todo schema from the registry."""
        import json as _json
        args = {"todos": [_json.dumps({"id": "1", "content": "x", "status": "pending"})]}
        result = coerce_tool_args("todo_list", args)
        assert result["todos"][0] == {"id": "1", "content": "x", "status": "pending"}


# ── Container-shaped unparseable strings are not wrapped (#132942) ─────────

class TestUnparseableContainerStringNotWrapped:
    """A string that looks like a JSON container but fails to parse is a malformed
    emission, not a scalar — wrapping it as [value] hands the tool a valid one-element
    list and smuggles the payload past the tool's own guards (#132942)."""

    def _todos_schema(self):
        return {
            "name": "test_tool",
            "description": "test",
            "parameters": {
                "type": "object",
                "properties": {"todos": {"type": "array", "items": {"type": "object"}}},
            },
        }

    def test_unparseable_array_shaped_string_kept_as_is(self):
        # Missing opening quote on the first value — the observed GLM emission.
        raw = '[{"content":Read config and pins","id":"1","status":"completed"}]'
        with patch("tools.arg_coercion.registry.get_schema", return_value=self._todos_schema()):
            result = coerce_tool_args("test_tool", {"todos": raw})
        assert result["todos"] is raw

    def test_bare_scalar_string_still_wrapped(self):
        with patch("tools.arg_coercion.registry.get_schema", return_value=self._todos_schema()):
            result = coerce_tool_args("test_tool", {"todos": "single task"})
        assert result["todos"] == ["single task"]
