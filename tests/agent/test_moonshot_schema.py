"""Tests for Moonshot/Kimi flavored-JSON-Schema sanitizer.

Moonshot's tool-parameter validator rejects several shapes that the rest of
the JSON Schema ecosystem accepts:

1. Properties without ``type`` — Moonshot requires ``type`` on every node.
2. ``type`` at the parent of ``anyOf`` — Moonshot requires it only inside
   ``anyOf`` children.

These tests cover the repairs applied by ``agent/moonshot_schema.py``.
"""

from __future__ import annotations

import pytest

from agent.moonshot_schema import (
    is_moonshot_model,
    sanitize_moonshot_tool_parameters,
    sanitize_moonshot_tools,
)
from agent.transports.chat_completions import ChatCompletionsTransport
from tools.deferral import bridge_tool_schemas


class TestMoonshotModelDetection:
    """is_moonshot_model() must match across aggregator prefixes."""

    @pytest.mark.parametrize(
        "model",
        [
            "kimi-k2.6",
            "k3",
            "K3",
            "moonshotai/k3",
            "k3.1-preview",
            "nous/moonshotai/kimi-k2.6",
            "MOONSHOTAI/KIMI-K2.6",
        ],
    )
    def test_positive_matches(self, model):
        assert is_moonshot_model(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "",
            None,
            "anthropic/claude-sonnet-4.6",
            "deepseek-chat",
        ],
    )
    def test_negative_matches(self, model):
        assert is_moonshot_model(model) is False


class TestMissingTypeFilled:
    """Rule 1: every property must carry a type."""



    def test_nested_properties_are_repaired(self):
        params = {
            "type": "object",
            "properties": {
                "filter": {
                    "type": "object",
                    "properties": {
                        "field": {"description": "no type"},
                    },
                },
            },
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert out["properties"]["filter"]["properties"]["field"]["type"] == "string"


    def test_ref_node_is_not_given_synthetic_type(self):
        """$ref nodes should NOT get a synthetic type — the referenced
        definition supplies it, and Moonshot would reject the conflict."""
        params = {
            "type": "object",
            "properties": {"payload": {"$ref": "#/$defs/Payload"}},
            "$defs": {"Payload": {"type": "object", "properties": {}}},
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert "type" not in out["properties"]["payload"]
        assert out["properties"]["payload"]["$ref"] == "#/$defs/Payload"


class TestConditionalSchemaNotGivenSyntheticType:
    """A bare if/then/else conditional constrains the enclosing instance; it
    does not describe its own type, so it must not be defaulted to "string"."""

    def test_if_then_node_is_not_given_synthetic_type(self):
        params = {
            "oneOf": [
                {"required": ["prompt"], "not": {"required": ["goal"]}},
                {"required": ["goal"], "not": {"required": ["prompt"]}},
            ],
            "allOf": [
                {
                    "if": {"required": ["goal"]},
                    "then": {"properties": {"mode": {"enum": ["build", "edit"]}}},
                }
            ],
        }
        out = sanitize_moonshot_tool_parameters(params)
        conditional = out["allOf"][0]
        assert "type" not in conditional
        # Nested schemas under then/if still get repaired.
        assert conditional["then"]["properties"]["mode"]["type"] == "string"


class TestAnyOfParentType:
    """Rule 2: type must not appear at the anyOf parent level.

    When an anyOf contains a null-type branch, Moonshot rejects it.
    The sanitizer collapses the anyOf: single non-null branch is promoted,
    multiple non-null branches have null removed from the list.
    """

    def test_anyof_null_branch_collapsed_to_single_type(self):
        """anyOf [string, null] → plain string (anyOf removed)."""
        params = {
            "type": "object",
            "properties": {
                "from_format": {
                    "type": "string",
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ],
                },
            },
        }
        out = sanitize_moonshot_tool_parameters(params)
        from_format = out["properties"]["from_format"]
        # null branch removed, anyOf collapsed to the single non-null type
        assert "anyOf" not in from_format
        assert from_format["type"] == "string"

    def test_anyof_multiple_non_null_preserved(self):
        """anyOf [string, integer] (no null) → kept as-is with parent type stripped."""
        params = {
            "type": "object",
            "properties": {
                "mode": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "integer"},
                    ],
                },
            },
        }
        out = sanitize_moonshot_tool_parameters(params)
        mode = out["properties"]["mode"]
        assert "anyOf" in mode
        assert "type" not in mode  # parent type stripped

    def test_anyof_enum_with_null_collapsed(self):
        """anyOf [{enum: [...], type: string}, {type: null}] → enum + type only."""
        params = {
            "type": "object",
            "properties": {
                "db_type": {
                    "anyOf": [
                        {"enum": ["mysql", "postgresql", ""]},
                        {"type": "null"},
                    ],
                },
            },
        }
        out = sanitize_moonshot_tool_parameters(params)
        db_type = out["properties"]["db_type"]
        assert "anyOf" not in db_type
        assert db_type["type"] == "string"
        assert db_type["enum"] == ["mysql", "postgresql"]  # "" stripped by enum cleanup


class TestTopLevelGuarantees:
    """The returned top-level schema is always a well-formed object."""

    def test_non_dict_input_returns_empty_object(self):
        empty = {"type": "object", "properties": {}, "required": []}
        assert sanitize_moonshot_tool_parameters(None) == empty
        assert sanitize_moonshot_tool_parameters("garbage") == empty
        assert sanitize_moonshot_tool_parameters([]) == empty


    def test_does_not_mutate_input(self):
        params = {
            "type": "object",
            "properties": {"q": {"description": "no type"}},
        }
        snapshot = {
            "type": params["type"],
            "properties": {"q": dict(params["properties"]["q"])},
        }
        sanitize_moonshot_tool_parameters(params)
        assert params["type"] == snapshot["type"]
        assert "type" not in params["properties"]["q"]


class TestRequiredArray:
    """Rule 4: every object schema must carry a ``required`` array (#66835)."""




    def test_dangling_required_pruned(self):
        params = {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q", "ghost"],
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert out["required"] == ["q"]


    def test_nested_object_property_gets_required(self):
        params = {
            "type": "object",
            "properties": {
                "filter": {"type": "object", "properties": {}},
            },
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert out["properties"]["filter"]["required"] == []
        assert out["required"] == []

    def test_coerced_top_level_gets_required(self):
        # A non-object top level is forced to object and must gain required.
        out = sanitize_moonshot_tool_parameters({"type": "string"})
        assert out["type"] == "object"
        assert out["required"] == []


class TestAdditionalProperties:
    """A schema that allows any extra value must still allow any extra value."""

    @pytest.mark.parametrize(
        "node",
        [
            {"type": "object", "properties": {}, "additionalProperties": {}},
            {"additionalProperties": {}},
        ],
    )
    def test_empty_schema_stays_unrestricted(self, node):
        free_form = {"type": "object", "additionalProperties": True, "required": []}
        params = {
            "type": "object",
            "properties": {
                "plain": node,
                "union": {"anyOf": [node, {"type": "string"}]},
            },
            "additionalProperties": {},
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert out["additionalProperties"] is True
        expected = {**node, **free_form}
        assert out["properties"]["plain"] == expected
        assert out["properties"]["union"]["anyOf"] == [expected, {"type": "string"}]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ({"description": "foo"}, {"description": "foo", "type": "string"}),
            ({"type": "integer"}, {"type": "integer"}),
            (
                {"properties": {"n": {"type": "integer"}}},
                {"type": "object", "properties": {"n": {"type": "integer"}}, "required": []},
            ),
            (True, True),
            (False, False),
        ],
    )
    def test_other_values_keep_their_constraint(self, value, expected):
        params = {"type": "object", "properties": {}, "additionalProperties": value}
        assert sanitize_moonshot_tool_parameters(params)["additionalProperties"] == expected

    @pytest.mark.parametrize(
        ("node", "expected"),
        [
            # Any keys allowed: must say so.
            ({"type": "object"}, True),
            ({"type": "object", "properties": {}}, True),
            ({"type": ["object", "null"]}, True),
            ({"anyOf": [{"type": "object"}, {"type": "null"}]}, True),
            # Keys declared, closed, or decided elsewhere: must not be opened.
            ({"type": "object", "properties": {"a": {"type": "string"}}}, None),
            ({"type": "object", "additionalProperties": False}, False),
            ({"type": "object", "patternProperties": {"^x": {"type": "string"}}}, None),
            ({"type": "object", "unevaluatedProperties": False}, None),
            ({"type": "object", "maxProperties": 0}, None),
            ({"type": "object", "$ref": "#/$defs/Closed"}, None),
            ({"type": "object", "allOf": [{"properties": {"a": {"type": "string"}}}]}, None),
            ({"type": "object", "oneOf": [{"properties": {"a": {"type": "string"}}}]}, None),
        ],
    )
    def test_nested_object_is_opened_only_when_free_form(self, node, expected):
        params = {
            "type": "object",
            "properties": {"direct": node, "listed": {"type": "array", "items": node}},
            "$defs": {"Defined": node, "Closed": {"type": "object", "additionalProperties": False}},
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert "additionalProperties" not in out
        props = out["properties"]
        for repaired in (props["direct"], props["listed"]["items"], out["$defs"]["Defined"]):
            assert repaired.get("additionalProperties") is expected

    @pytest.mark.parametrize(
        ("parent", "branch", "expected"),
        [
            ({"additionalProperties": False}, {}, {"additionalProperties": False}),
            ({"additionalProperties": False}, {"additionalProperties": {}}, {"additionalProperties": False}),
            ({"additionalProperties": True}, {}, {"additionalProperties": True}),
            ({"additionalProperties": True}, {"additionalProperties": False}, {"additionalProperties": False}),
            (
                {"additionalProperties": {"type": "integer"}},
                {"additionalProperties": False},
                {"additionalProperties": False},
            ),
            ({"properties": {"a": {"type": "string"}}}, {}, {"properties": {"a": {"type": "string"}}}),
            (
                {"properties": {"a": {"type": "string"}}},
                {"properties": {}, "additionalProperties": False},
                {"properties": {}, "additionalProperties": False},
            ),
        ],
    )
    def test_null_branch_collapse_neither_widens_nor_closes(self, parent, branch, expected):
        node = {**parent, "anyOf": [{"type": "object", **branch}, {"type": "null"}]}
        out = sanitize_moonshot_tool_parameters({"type": "object", "properties": {"payload": node}})
        assert out["properties"]["payload"] == {"type": "object", "required": [], **expected}

    @pytest.mark.parametrize(
        ("combinator", "parent", "expected"),
        [
            # Assertions about an object whose keys the parent declares.
            ("anyOf", {"properties": {"a": {"type": "string"}}}, None),
            ("oneOf", {"properties": {"a": {"type": "string"}}}, None),
            ("allOf", {"properties": {"a": {"type": "string"}}}, None),
            # Alternatives that are free-form values themselves.
            ("anyOf", {}, True),
            ("oneOf", {}, True),
            ("anyOf", {"additionalProperties": True}, True),
        ],
    )
    def test_branch_is_opened_only_when_parent_leaves_keys_undecided(self, combinator, parent, expected):
        node = {**parent, combinator: [{"required": ["a"]}, {"type": "string"}]}
        out = sanitize_moonshot_tool_parameters({"type": "object", "properties": {"filter": node}})
        assert out["properties"]["filter"][combinator][0].get("additionalProperties") is expected

    def test_bridge_tool_arguments_are_open_on_the_wire(self):
        """A closed ``arguments`` object makes every deferred tool call arrive empty."""
        tools = bridge_tool_schemas(3)

        def wire_tools(model):
            messages = [{"role": "user", "content": "hi"}]
            return ChatCompletionsTransport().build_kwargs(model=model, messages=messages, tools=tools)["tools"]

        call = next(t for t in wire_tools("kimi-k2.6") if t["function"]["name"] == "tool_call")
        arguments = call["function"]["parameters"]["properties"]["calls"]["items"]["properties"]["arguments"]
        assert arguments["additionalProperties"] is True
        assert wire_tools("deepseek-chat") == bridge_tool_schemas(3)


class TestToolListSanitizer:
    """sanitize_moonshot_tools() walks an OpenAI-format tool list."""

    def test_applies_per_tool(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"description": "query"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "description": "Does nothing",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]
        out = sanitize_moonshot_tools(tools)
        assert out[0]["function"]["parameters"]["properties"]["q"]["type"] == "string"
        # Second tool: empty object gains the required-array Moonshot demands
        assert out[1]["function"]["parameters"] == {
            "type": "object", "properties": {}, "required": []
        }

    def test_empty_list_is_passthrough(self):
        assert sanitize_moonshot_tools([]) == []
        assert sanitize_moonshot_tools(None) is None

    def test_skips_malformed_entries(self):
        """Entries without a function dict are passed through untouched."""
        tools = [{"type": "function"}, {"not": "a tool"}]
        out = sanitize_moonshot_tools(tools)
        assert out == tools


class TestRealWorldMCPShape:
    """End-to-end: a realistic MCP-style schema that used to 400 on Moonshot."""

    def test_combined_rewrites(self):
        # Shape: missing type on a property, anyOf with parent type + null, array
        # items without type — all in one tool.
        params = {
            "type": "object",
            "properties": {
                "query": {"description": "search text"},
                "filter": {
                    "type": "string",
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ],
                },
                "tags": {
                    "type": "array",
                    "items": {"description": "tag"},
                },
            },
            "required": ["query"],
        }
        out = sanitize_moonshot_tool_parameters(params)
        assert out["properties"]["query"]["type"] == "string"
        # anyOf with null collapsed to plain type
        assert "anyOf" not in out["properties"]["filter"]
        assert out["properties"]["filter"]["type"] == "string"
        assert out["properties"]["tags"]["items"]["type"] == "string"
        assert out["required"] == ["query"]


class TestEnumNullStripping:
    """Rule 3: Moonshot rejects null/empty-string inside enum arrays."""




    def test_dataslayer_db_type_after_mcp_normalize(self):
        """Real-world: dataslayer db_type anyOf+enum after MCP normalization."""
        # This is the exact shape after _normalize_mcp_input_schema runs:
        # anyOf collapsed, but enum still has null + empty string
        params = {
            "type": "object",
            "properties": {
                "datasource": {"type": "string"},
                "db_type": {
                    "enum": ["mysql", "mariadb", "postgresql", "sqlserver", "oracle", "", None],
                    "type": "string",
                    "nullable": True,
                    "default": None,
                },
            },
            "required": ["datasource"],
        }
        out = sanitize_moonshot_tool_parameters(params)
        db_type = out["properties"]["db_type"]
        assert "nullable" not in db_type, "nullable keyword must be stripped"
        assert None not in db_type["enum"]
        assert "" not in db_type["enum"]
        assert db_type["enum"] == ["mysql", "mariadb", "postgresql", "sqlserver", "oracle"]
        assert db_type["type"] == "string"




class TestUnionTypeList:
    """Moonshot sanitizer accepts JSON Schema union type arrays."""

    def test_union_type_list_normalizes_to_first_concrete_type(self):
        params = {
            "type": "object",
            "properties": {
                "limit": {
                    "type": ["number", "string"],
                    "description": "Max results",
                },
            },
        }

        out = sanitize_moonshot_tool_parameters(params)

        assert out["properties"]["limit"]["type"] == "number"

    def test_union_type_list_skips_null_type(self):
        params = {
            "type": "object",
            "properties": {
                "name": {"type": ["null", "string"]},
            },
        }

        out = sanitize_moonshot_tool_parameters(params)

        assert out["properties"]["name"]["type"] == "string"

    def test_union_type_list_with_enum_does_not_crash_or_mutate_input(self):
        params = {
            "type": "object",
            "properties": {
                "sort": {
                    "type": ["string", "null"],
                    "enum": ["asc", "desc", None, ""],
                },
            },
        }

        out = sanitize_moonshot_tool_parameters(params)

        sort = out["properties"]["sort"]
        assert sort["type"] == "string"
        assert sort["enum"] == ["asc", "desc"]
        assert params["properties"]["sort"]["type"] == ["string", "null"]
