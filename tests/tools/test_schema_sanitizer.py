"""Tests for tools/schema_sanitizer.py.

Targets the known llama.cpp ``json-schema-to-grammar`` failure modes that
cause ``HTTP 400: Unable to generate parser for this template. ...
Unrecognized schema: "object"`` errors on local inference backends.
"""

from __future__ import annotations

import copy

import pytest

from tools.schema_sanitizer import (
    cut_required_ref_loops,
    sanitize_tool_schemas,
    strip_pattern_and_format,
    unrename_tool_args,
)


def _tool(name: str, parameters: dict) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


def test_object_without_properties_gets_empty_properties():
    tools = [_tool("t", {"type": "object"})]
    out = sanitize_tool_schemas(tools)
    assert out[0]["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}


def test_nested_object_without_properties_gets_empty_properties():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "arguments": {"type": "object", "description": "free-form"},
        },
        "required": ["name"],
    })]
    out = sanitize_tool_schemas(tools)
    args = out[0]["function"]["parameters"]["properties"]["arguments"]
    assert args["type"] == "object"
    assert args["properties"] == {}
    assert args["description"] == "free-form"


def test_bare_string_object_value_replaced_with_schema_dict():
    # Malformed: a property's schema value is the bare string "object".
    # This is the exact shape llama.cpp reports as `Unrecognized schema: "object"`.
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "payload": "object",  # <-- invalid, should be {"type": "object"}
        },
    })]
    out = sanitize_tool_schemas(tools)
    payload = out[0]["function"]["parameters"]["properties"]["payload"]
    assert isinstance(payload, dict)
    assert payload["type"] == "object"
    assert payload["properties"] == {}


def test_nullable_type_array_collapsed_to_single_string():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "maybe_name": {"type": ["string", "null"]},
        },
    })]
    out = sanitize_tool_schemas(tools)
    prop = out[0]["function"]["parameters"]["properties"]["maybe_name"]
    assert prop["type"] == "string"
    assert prop.get("nullable") is True


def test_multitype_array_becomes_anyof_no_branch_dropped():
    # Ported from anomalyco/opencode#31877: a genuine multi-type array such as
    # ["number", "string"] (common in MCP tool schemas) must keep BOTH branches
    # as an anyOf, not silently drop all but the first. Several backends
    # (llama.cpp, Gemini via OpenAI-compatible transports) reject the array form.
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "status": {"type": ["number", "string"], "description": "status filter"},
        },
    })]
    out = sanitize_tool_schemas(tools)
    prop = out[0]["function"]["parameters"]["properties"]["status"]
    assert "type" not in prop
    assert prop["anyOf"] == [{"type": "number"}, {"type": "string"}]
    assert prop.get("nullable") is None
    # Sibling keywords survive alongside the generated anyOf.
    assert prop["description"] == "status filter"


def test_all_null_type_array_becomes_null_type():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "n": {"type": ["null"]},
        },
    })]
    out = sanitize_tool_schemas(tools)
    prop = out[0]["function"]["parameters"]["properties"]["n"]
    assert prop["type"] == "null"


def test_single_element_type_array_unwrapped():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "s": {"type": ["string"]},
        },
    })]
    out = sanitize_tool_schemas(tools)
    prop = out[0]["function"]["parameters"]["properties"]["s"]
    assert prop["type"] == "string"
    assert prop.get("nullable") is None


def test_anyof_nested_objects_sanitized():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "opt": {
                "anyOf": [
                    {"type": "object"},               # bare object
                    {"type": "string"},
                ],
            },
        },
    })]
    out = sanitize_tool_schemas(tools)
    variants = out[0]["function"]["parameters"]["properties"]["opt"]["anyOf"]
    assert variants[0] == {"type": "object", "properties": {}, "required": []}
    assert variants[1] == {"type": "string"}


def test_missing_parameters_gets_default_object_schema():
    tools = [{"type": "function", "function": {"name": "t"}}]
    out = sanitize_tool_schemas(tools)
    assert out[0]["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}


def test_non_dict_parameters_gets_default_object_schema():
    tools = [_tool("t", "object")]  # pathological
    out = sanitize_tool_schemas(tools)
    assert out[0]["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}


def test_required_pruned_to_existing_properties():
    tools = [_tool("t", {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name", "missing_field"],
    })]
    out = sanitize_tool_schemas(tools)
    assert out[0]["function"]["parameters"]["required"] == ["name"]


def test_empty_required_key_survives_sanitization():
    """A ``required`` list that is empty (or emptied by pruning) is kept as ``[]`` — strict
    OpenAI-compatible proxies read a missing key as ``null`` and 400 the whole request."""
    declared_empty = _tool("t", {"type": "object", "properties": {}, "required": []})
    all_pruned = _tool("u", {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["missing_field"],
    })
    out = sanitize_tool_schemas([declared_empty, all_pruned])
    assert out[0]["function"]["parameters"]["required"] == []
    assert out[1]["function"]["parameters"]["required"] == []


def test_well_formed_schema_unchanged():
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"},
            "offset": {"type": "integer", "minimum": 1},
        },
        "required": ["path"],
    }
    tools = [_tool("read_file", copy.deepcopy(schema))]
    out = sanitize_tool_schemas(tools)
    assert out[0]["function"]["parameters"] == schema


def test_additional_properties_schema_sanitized():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "dict_field": {
                "type": "object",
                "additionalProperties": {"type": "object"},  # bare object schema
            },
        },
    })]
    out = sanitize_tool_schemas(tools)
    field = out[0]["function"]["parameters"]["properties"]["dict_field"]
    assert field["additionalProperties"] == {"type": "object", "properties": {}, "required": []}


def test_items_sanitized_in_array_schema():
    tools = [_tool("t", {
        "type": "object",
        "properties": {
            "bag": {
                "type": "array",
                "items": {"type": "object"},  # bare object items
            },
        },
    })]
    out = sanitize_tool_schemas(tools)
    items = out[0]["function"]["parameters"]["properties"]["bag"]["items"]
    assert items == {"type": "object", "properties": {}, "required": []}


# ─────────────────────────────────────────────────────────────────────────
# strip_pattern_and_format — reactive recovery when llama.cpp rejects a
# schema with an HTTP 400 grammar-parse error. Must be opt-in (only
# invoked on recovery) and must not damage property names.
# ─────────────────────────────────────────────────────────────────────────


def test_strip_responses_mixed_formats():
    """Mixed list of OpenAI-format and Responses-format tools should both be sanitized."""

    tools = [
        # OpenAI-format: {"function": {"parameters": {...}}}
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "pattern": "^[a-z]+$"}
                    }
                }
            }
        },
        # Responses-format: {"name": "...", "parameters": {...}}
        {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {
                    "tz": {"type": "string", "format": "date-time"}
                }
            },
            "type": "function"
        }
    ]

    result, stripped = strip_pattern_and_format(tools)
    assert stripped == 2, f"Expected 2 stripped (1 pattern + 1 format), got {stripped}"

    # OpenAI-format tool: pattern stripped from parameters
    openai_params = result[0]["function"]["parameters"]["properties"]["query"]
    assert "pattern" not in openai_params, f"pattern should be stripped: {openai_params}"

    # Responses-format tool: format stripped
    resp_params = result[1]["parameters"]["properties"]["tz"]
    assert "format" not in resp_params, f"format should be stripped: {resp_params}"

    # Verify structure preserved
    assert result[0]["function"]["parameters"]["type"] == "object"
    assert result[1]["parameters"]["type"] == "object"


def test_strip_keeps_properties_named_like_keywords():
    """A ``properties`` map is property names, not keywords: a tool with params named ``type``,
    ``format`` and ``pattern`` keeps all three (only the keywords inside each schema go)."""
    params = {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["png", "jpg"]},
            "format": {"type": "string", "pattern": "^[a-z]+$"},
            "pattern": {"type": "object", "properties": {"type": {"type": "string"},
                                                         "format": {"type": "string",
                                                                    "format": "uri"}}},
        },
        "required": ["type", "format", "pattern"],
    }
    tools = [{"type": "function", "function": {"name": "export", "parameters": params}}]

    result, stripped = strip_pattern_and_format(tools)

    props = result[0]["function"]["parameters"]["properties"]
    assert set(props) == {"type", "format", "pattern"}
    assert set(props["pattern"]["properties"]) == {"type", "format"}
    assert props["format"] == {"type": "string"}
    assert props["pattern"]["properties"]["format"] == {"type": "string"}
    assert stripped == 2


# ─────────────────────────────────────────────────────────────────────────
# strip_slash_enum — reactive recovery when xAI's /v1/responses (and
# /v1/chat/completions) grammar-compiler rejects enum values containing
# a forward slash. Symptom: HTTP 400 "Invalid arguments passed to the
# model" before any token is emitted. Most commonly hit by MCP-derived
# tools whose enum lists HuggingFace IDs like "Qwen/Qwen3.5-0.8B".
# ─────────────────────────────────────────────────────────────────────────


# ---------------------------------------------------------------------------
# Property-key renaming (provider ^[a-zA-Z0-9_.-]{1,64}$ pattern compat)
# Real-world source: Cloudflare flat API MCP ships keys like
# ``issue_class~neq`` and ``meta.<field>[<operator>]`` — one bad key anywhere
# in the tools array 400s the whole request on Anthropic/Bedrock/Vertex/Azure.
# ---------------------------------------------------------------------------

from tools.schema_sanitizer import sanitize_property_key


def test_sanitize_property_key_empty_falls_back():
    assert sanitize_property_key("~~~") == "___"
    assert sanitize_property_key("") == "param"


# ---------------------------------------------------------------------------
# dependentRequired -- literal property-name strings must survive
# ---------------------------------------------------------------------------


def test_dependent_required_preserved_through_public_api():
    """dependentRequired values are literal property names, not schemas."""
    schema = {
        "type": "object",
        "properties": {
            "owner": {"type": "string"},
            "repo": {"type": "string"},
            "organization": {"type": "string"},
        },
        "dependentRequired": {
            "owner": ["repo", "organization"],
            "repo": ["owner"],
        },
    }
    tools = [_tool("t", copy.deepcopy(schema))]
    out = sanitize_tool_schemas(tools)
    params = out[0]["function"]["parameters"]
    dep = params.get("dependentRequired", {})
    # Values are the original property-name strings unchanged.
    assert dep.get("owner") == ["repo", "organization"]
    assert dep.get("repo") == ["owner"]
    # Normal property schemas are still present and valid.
    assert params["properties"]["owner"] == {"type": "string"}
    assert params["properties"]["repo"] == {"type": "string"}
    assert params["properties"]["organization"] == {"type": "string"}


def test_dependent_required_does_not_mutate_original_input():
    """The original schema's dependentRequired must be unchanged after sanitize."""
    original_dep = {"owner": ["repo", "organization"], "repo": ["owner"]}
    schema = {
        "type": "object",
        "properties": {
            "owner": {"type": "string"},
            "repo": {"type": "string"},
            "organization": {"type": "string"},
        },
        "dependentRequired": {k: list(v) for k, v in original_dep.items()},
    }
    saved_copy = copy.deepcopy(schema)
    tools = [_tool("t", schema)]
    _ = sanitize_tool_schemas(tools)
    assert schema == saved_copy
    assert schema["dependentRequired"] == original_dep


def test_dependent_schemas_still_recursively_sanitized():
    """dependentSchemas (real schemas, not literal lists) must still be sanitized."""
    schema = {
        "type": "object",
        "properties": {
            "owner": {"type": "string"},
        },
        "dependentSchemas": {
            "owner": {"type": "object"},  # bare object -- needs properties: {}
        },
    }
    tools = [_tool("t", copy.deepcopy(schema))]
    out = sanitize_tool_schemas(tools)
    dep_schemas = out[0]["function"]["parameters"]["dependentSchemas"]
    assert dep_schemas["owner"] == {"type": "object", "properties": {}, "required": []}, (
        f"dependentSchemas['owner'] was not fully sanitized: {dep_schemas['owner']!r}"
    )


# ---------------------------------------------------------------------------
# collapse_const_unions — anyOf/oneOf of same-typed const branches -> enum
# Ported from: block/goose tool_schema_normalize.rs (Apache-2.0)
# ---------------------------------------------------------------------------

from tools.schema_sanitizer import collapse_const_unions


def test_pure_const_union_collapses_to_enum():
    schema = {
        "anyOf": [
            {"const": "red"},
            {"const": "green"},
            {"const": "blue"},
        ]
    }
    out = collapse_const_unions(schema)
    assert out == {"type": "string", "enum": ["red", "green", "blue"]}


def test_oneof_const_union_collapses_to_enum():
    schema = {"oneOf": [{"const": 1}, {"const": 2}, {"const": 3}]}
    out = collapse_const_unions(schema)
    assert out == {"type": "integer", "enum": [1, 2, 3]}


def test_mixed_union_left_alone():
    schema = {
        "anyOf": [
            {"const": "a"},
            {"type": "string", "minLength": 3},
        ]
    }
    out = collapse_const_unions(copy.deepcopy(schema))
    assert out == schema


def test_non_uniform_const_types_left_alone():
    schema = {"anyOf": [{"const": "a"}, {"const": 1}]}
    out = collapse_const_unions(copy.deepcopy(schema))
    assert out == schema


def test_bool_consts_not_confused_with_integers():
    # bool is a subclass of int in Python; True/1 must not merge types.
    schema = {"anyOf": [{"const": True}, {"const": 1}]}
    out = collapse_const_unions(copy.deepcopy(schema))
    assert out == schema
    collapsed = collapse_const_unions({"anyOf": [{"const": True}, {"const": False}]})
    assert collapsed == {"type": "boolean", "enum": [True, False]}


def test_nested_const_unions_collapse():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"anyOf": [{"const": "fast"}, {"const": "slow"}]},
            "inner": {
                "type": "object",
                "properties": {
                    "level": {"oneOf": [{"const": 1}, {"const": 2}]},
                },
            },
        },
    }
    out = collapse_const_unions(schema)
    assert out["properties"]["mode"] == {"type": "string", "enum": ["fast", "slow"]}
    assert out["properties"]["inner"]["properties"]["level"] == {
        "type": "integer",
        "enum": [1, 2],
    }


def test_outer_metadata_carried_onto_collapsed_enum():
    schema = {
        "title": "Color",
        "description": "Pick a color",
        "default": "red",
        "anyOf": [{"const": "red"}, {"const": "blue"}],
    }
    out = collapse_const_unions(schema)
    assert out == {
        "type": "string",
        "enum": ["red", "blue"],
        "title": "Color",
        "description": "Pick a color",
        "default": "red",
    }


def test_branch_metadata_does_not_block_collapse():
    schema = {
        "anyOf": [
            {"const": "a", "title": "A", "description": "first"},
            {"const": "b", "type": "string"},
        ]
    }
    out = collapse_const_unions(schema)
    assert out == {"type": "string", "enum": ["a", "b"]}


def test_branch_with_mismatched_declared_type_left_alone():
    schema = {"anyOf": [{"const": "a", "type": "integer"}, {"const": "b"}]}
    out = collapse_const_unions(copy.deepcopy(schema))
    assert out == schema


def test_null_plus_const_union_ordering_with_nullable_strip():
    """MCP pipeline: nullable strip runs first, then const collapse.

    ``anyOf: [{const a}, {const b}, {type: null}]`` has TWO non-null branches
    so strip_nullable_unions leaves it; collapse_const_unions must then handle
    the remaining null branch by collapsing consts and keeping nullability as
    a hint.
    """
    from tools.mcp.schema import _normalize_mcp_input_schema

    schema = {
        "type": "object",
        "properties": {
            "mode": {
                "anyOf": [
                    {"const": "fast"},
                    {"const": "slow"},
                    {"type": "null"},
                ],
                "default": None,
            }
        },
    }
    out = _normalize_mcp_input_schema(schema)
    mode = out["properties"]["mode"]
    assert mode["type"] == "string"
    assert mode["enum"] == ["fast", "slow"]
    assert mode.get("nullable") is True


def test_normalize_mcp_input_schema_collapses_const_unions():
    from tools.mcp.schema import _normalize_mcp_input_schema

    schema = {
        "type": "object",
        "properties": {
            "color": {
                "description": "Pick one",
                "anyOf": [{"const": "red"}, {"const": "green"}],
            }
        },
    }
    out = _normalize_mcp_input_schema(schema)
    assert out["properties"]["color"] == {
        "description": "Pick one",
        "type": "string",
        "enum": ["red", "green"],
    }


def test_collapse_const_unions_does_not_mutate_input():
    schema = {"anyOf": [{"const": "x"}, {"const": "y"}]}
    snapshot = copy.deepcopy(schema)
    collapse_const_unions(schema)
    assert schema == snapshot


def test_normalize_mcp_input_schema_preserves_constraint_fragments():
    """``oneOf``/``if``/``then``/``else``/``not`` branches carrying ``required`` without
    ``properties`` are constraints on the parent instance, not object declarations (#107141).

    Regression: ``_repair_object_shape`` stamped ``type: object`` + ``properties: {}`` on them
    and then pruned every name out of ``required``, so ``if: {required: [action]}`` matched
    every object and the ``then`` branch (``effects: false``) always applied — the tool was
    registered with "never effects" instead of "action OR effects" and every ``effects`` call
    failed client-side validation while the MCP server was healthy.
    """
    from jsonschema.validators import Draft202012Validator  # what tool_search_validation selects
    from tools.mcp.schema import _normalize_mcp_input_schema

    out = _normalize_mcp_input_schema({
        "type": "object",
        "properties": {"action": {"type": "string"}, "effects": {"type": "array"},
                       "chain": {"type": "string"}, "chainId": {"type": "integer"}},
        "if": {"required": ["action"]},
        "then": {"properties": {"effects": False}},
        "else": {"required": ["effects"]},
        "allOf": [{"oneOf": [{"required": ["chain"], "not": {"required": ["chainId"]}},
                             {"required": ["chainId"], "not": {"required": ["chain"]}}]}],
    })
    assert out["if"] == {"required": ["action"]}
    assert out["else"] == {"required": ["effects"]}
    assert out["allOf"] == [{"oneOf": [{"required": ["chain"], "not": {"required": ["chainId"]}},
                                       {"required": ["chainId"], "not": {"required": ["chain"]}}]}]

    valid = Draft202012Validator(out).is_valid
    assert valid({"action": "enable", "chain": "eth"})
    assert valid({"effects": ["blur"], "chainId": 1})
    assert not valid({"action": "enable", "effects": ["blur"], "chain": "eth"})
    assert not valid({"chain": "eth"})  # neither action nor effects
    assert not valid({"action": "x", "chain": "eth", "chainId": 1})  # oneOf mutex


def test_normalize_mcp_input_schema_still_repairs_declared_objects():
    """The dangling-``required`` repair (PR #4651, Gemini 400s otherwise) still fires on the
    root and on nested nodes that declare ``properties``/``type`` — only bare fragments are exempt."""
    from tools.mcp.schema import _normalize_mcp_input_schema

    out = _normalize_mcp_input_schema({
        "type": "object",
        "properties": {"a": {"type": "string"}, "opts": {"properties": {"x": {"type": "string"}}}},
        "required": ["a", "ghost"],
    })
    assert out["required"] == ["a"]
    assert out["properties"]["opts"] == {"type": "object", "properties": {"x": {"type": "string"}}, "required": []}
    bare = _normalize_mcp_input_schema({"type": "object", "required": ["a"]})
    assert bare["properties"] == {} and bare["required"] == []




def test_builtin_tool_without_required_gets_empty_required_list():
    """Object nodes that never had ``required`` are coerced to ``required: []`` (#56123):
    strict OpenAI-compatible backends read a missing key as ``null`` and 400 the request."""
    from tools.read_window_tool import READ_WINDOW_BELOW_SCHEMA

    tools = [{"type": "function", "function": copy.deepcopy(READ_WINDOW_BELOW_SCHEMA)}]
    params = sanitize_tool_schemas(tools)[0]["function"]["parameters"]
    assert params["required"] == []
    nested = sanitize_tool_schemas([_tool("t", {
        "type": "object",
        "properties": {"opts": {"type": "object", "properties": {"k": {"type": "string"}}}},
    })])[0]["function"]["parameters"]
    assert nested["properties"]["opts"]["required"] == []


# ---------------------------------------------------------------------------
# #131278: llama.cpp's json-schema-to-grammar rejects bounded repetition >= 2000
# ---------------------------------------------------------------------------


def _walk_schema(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk_schema(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_schema(v)


def test_registered_tool_schemas_stay_inside_llama_cpp_repetition_limit():
    """No built-in tool may ship a length/count bound of 2000+ (llama.cpp rejects the whole request)."""
    import model_tools
    from tools.registry import registry
    offenders = []
    for name in registry.get_all_tool_names():
        entry = registry.get_entry(name)
        schema = getattr(entry, "schema", None) or {}
        for node in _walk_schema(schema.get("parameters", {})):
            for key in ("maxLength", "minLength", "maxItems", "minItems"):
                val = node.get(key)
                if isinstance(val, int) and val >= 2000:
                    offenders.append((name, key, val))
    assert not offenders, offenders


def _gemini_required_loop(schema: dict) -> bool:
    """Independent oracle for Gemini's rule: a $ref loop is legal only through an optional or
    nullable property, or array items that may be empty."""
    def edges(node):
        req = node.get("required") if isinstance(node.get("required"), list) else []
        for key, val in node.items():
            if key in ("properties", "patternProperties") and isinstance(val, dict):
                for name, child in val.items():
                    yield child, key == "properties" and name not in req
            elif key in ("anyOf", "oneOf", "allOf") and isinstance(val, list):
                for child in val:
                    yield child, False
            elif key == "items" and isinstance(val, dict):
                yield val, not node.get("minItems")
            elif key == "additionalProperties" and isinstance(val, dict):
                yield val, False

    def resolve(ref):
        node = schema
        for tok in ref[2:].split("/") if ref != "#" else ():
            node = node[tok.replace("~1", "/")]
        return node

    def refs(node):
        if isinstance(node, dict):
            yield from (v for k, v in node.items() if k == "$ref" and isinstance(v, str))
        for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
            yield from refs(child)

    def reaches(node, start, seen):
        if nullable(node):
            return False
        ref = node.get("$ref")
        if ref == start:
            return True
        if ref and ref not in seen and reaches(resolve(ref), start, seen | {ref}):
            return True
        return any(not opt and reaches(child, start, seen) for child, opt in edges(node))

    def nullable(node):
        return node.get("nullable") and "type" in node and "$ref" not in node

    starts = sorted(set(refs(schema)))
    return any(not nullable(resolve(s)) and any(not opt and reaches(child, s, frozenset())
                                                for child, opt in edges(resolve(s))) for s in starts)


_LOOPS = {
    "required self-loop": {"type": "object", "properties": {"v": {"$ref": "#/$defs/n"}}, "required": ["v"],
                           "$defs": {"n": {"type": "object", "properties": {"c": {"$ref": "#/$defs/n"}},
                                           "required": ["c"]}}},
    "anyOf JSON value": {"type": "object", "properties": {"v": {"$ref": "#/$defs/a"}}, "required": ["v"],
                         "$defs": {"a": {"type": "object", "required": ["items"], "properties": {
                             "items": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/a"}]}}}}},
    "indirect A->B->A": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "required": ["a"],
                         "$defs": {"A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}, "required": ["b"]},
                                   "B": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "required": ["a"]}}},
    "additionalProperties": {"type": "object", "properties": {"v": {"$ref": "#/$defs/j"}}, "required": ["v"],
                             "$defs": {"j": {"anyOf": [{"type": "string"},
                                                       {"type": "object", "additionalProperties": {"$ref": "#/$defs/j"}}]}}},
    "null anyOf branch": {"type": "object", "properties": {"v": {"$ref": "#/$defs/n"}}, "required": ["v"],
                          "$defs": {"n": {"type": "object", "required": ["c"], "properties": {
                              "c": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/n"}]}}}}},
    "root self-ref": {"type": "object", "required": ["next"],
                      "properties": {"next": {"anyOf": [{"type": "string"}, {"$ref": "#"}]}}},
    "ref to a property": {"type": "object", "required": ["payload"], "properties": {"payload": {
        "type": "object", "required": ["child"], "properties": {"child": {"$ref": "#/properties/payload"}}}}},
    "nested $defs": {"type": "object", "required": ["v"], "properties": {"v": {
        "$ref": "#/properties/v/$defs/n",
        "$defs": {"n": {"type": "object", "required": ["c"],
                        "properties": {"c": {"$ref": "#/properties/v/$defs/n"}}}}}}},
    "escaped name": {"type": "object", "properties": {"v": {"$ref": "#/$defs/a~1b"}}, "required": ["v"],
                     "$defs": {"a/b": {"type": "object", "required": ["c"], "properties": {"c": {"$ref": "#/$defs/a~1b"}}}}},
    "entered below its own parent": {
        "type": "object", "required": ["in"], "properties": {"in": {"$ref": "#/$defs/p/properties/kid"}},
        "$defs": {"p": {"type": "object", "required": ["kid"], "properties": {
            "kid": {"type": "object", "required": ["up"], "properties": {"up": {"$ref": "#/$defs/p"}}}}}}},
}
_LEGAL = {
    "optional property loop": {"type": "object", "properties": {"v": {"$ref": "#/$defs/n"}}, "required": ["v"],
                               "$defs": {"n": {"type": "object", "properties": {"c": {"$ref": "#/$defs/n"}}}}},
    "possibly-empty items loop": {"type": "object", "properties": {"v": {"$ref": "#/$defs/n"}}, "required": ["v"],
                                  "$defs": {"n": {"type": "object", "required": ["kids"], "properties": {
                                      "kids": {"type": "array", "items": {"$ref": "#/$defs/n"}}}}}},
    "nullable def loop": {"type": "object", "properties": {"v": {"$ref": "#/$defs/n"}}, "required": ["v"],
                          "$defs": {"n": {"type": "object", "nullable": True, "required": ["c"],
                                          "properties": {"c": {"$ref": "#/$defs/n"}}}}},
    "acyclic refs": {"type": "object", "properties": {"v": {"$ref": "#/$defs/s"}}, "required": ["v"],
                     "$defs": {"s": {"type": "string"}}},
}


@pytest.mark.parametrize("name", sorted({**_LOOPS, **_LEGAL}))
def test_cut_required_ref_loops_leaves_no_gemini_rejected_loop_and_keeps_legal_schemas(name):
    """Gemini 400s the whole request on a required-only $ref loop (live: "ref loops are only
    supported if they include optional or nullable property values..."). After the cut no such
    loop remains; a schema Gemini already accepts comes back as the very same tools list."""
    tools = [_tool("t", copy.deepcopy({**_LOOPS, **_LEGAL}[name]))]
    out = cut_required_ref_loops(tools)
    params = out[0]["function"]["parameters"]
    assert not _gemini_required_loop(params)
    if name in _LEGAL:
        assert out is tools
    else:
        assert _gemini_required_loop(tools[0]["function"]["parameters"])  # input untouched
        assert out is not tools


def test_a_cut_loop_keeps_the_other_fields_of_the_types_on_the_way_round():
    """A -> B -> A loses only the link back to A: what B itself holds still reaches the model."""
    out = cut_required_ref_loops([_tool("t", copy.deepcopy(_LOOPS["indirect A->B->A"]))])
    assert out[0]["function"]["parameters"]["$defs"] == {
        "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}, "required": ["b"]},
        "B": {"type": "object", "properties": {"a": {}}, "required": ["a"]}}


def test_a_cut_loop_keeps_a_definition_that_another_parameter_points_to():
    out = cut_required_ref_loops([_tool("t", {
        "type": "object", "required": ["v"],
        "properties": {"v": {"$ref": "#", "$defs": {"x": {"type": "string"}}}, "w": {"$ref": "#/properties/v/$defs/x"}}})])
    assert out[0]["function"]["parameters"]["properties"] == {
        "v": {"$defs": {"x": {"type": "string"}}}, "w": {"$ref": "#/properties/v/$defs/x"}}


def test_a_recursive_tool_keeps_parameters_named_like_schema_keywords_through_both_cleanups():
    """The Gemini loop cut and the format/pattern strip read schema positions only: names in a
    ``properties`` map and literal data are never keywords, in either order."""
    def make():
        return [_tool("export", {
            "type": "object", "required": ["type", "format", "$ref", "tree"],
            "properties": {
                "type": {"type": "string"}, "format": {"type": "string", "enum": ["pdf", "csv"]},
                "pattern": {"type": "string", "pattern": "^a"}, "$ref": {"type": "string"},
                "tree": {"$ref": "#/$defs/n"},
                "opts": {"type": "object", "default": {"$ref": "#", "format": "x"}},
            },
            "$defs": {"n": {"type": "object", "required": ["c"], "properties": {"c": {"$ref": "#/$defs/n"}}}},
        })]

    cut_first, _ = strip_pattern_and_format(cut_required_ref_loops(make()))
    strip_first = cut_required_ref_loops(strip_pattern_and_format(make())[0])
    assert cut_first == strip_first
    params = cut_first[0]["function"]["parameters"]
    assert params["$defs"]["n"]["properties"]["c"] == {}  # the loop itself is cut
    assert params["properties"] == {
        "type": {"type": "string"}, "format": {"type": "string", "enum": ["pdf", "csv"]},
        "pattern": {"type": "string"}, "$ref": {"type": "string"}, "tree": {"$ref": "#/$defs/n"},
        "opts": {"type": "object", "default": {"$ref": "#", "format": "x"}}}


# ---------------------------------------------------------------------------
# unrename_tool_args — positional prefixItems and nested array support
# ---------------------------------------------------------------------------


def test_unrename_tool_args_prefixItems_basic():
    original_params = {
        "type": "object",
        "properties": {
            "tuple": {
                "type": "array",
                "prefixItems": [
                    {
                        "type": "object",
                        "properties": {"bad~key": {"type": "string"}},
                    }
                ],
            }
        },
    }
    model_args = {"tuple": [{"bad_key": "test"}]}
    restored = unrename_tool_args(original_params, model_args)
    assert restored["tuple"][0] == {"bad~key": "test"}


def test_prefix_items_sanitize_and_unrename_round_trip():
    original_params = {
        "type": "object",
        "properties": {
            "tuple": {
                "type": "array",
                "prefixItems": [
                    {
                        "type": "object",
                        "properties": {"bad~key": {"type": "string"}},
                    }
                ],
            }
        },
    }
    sanitized_tools = sanitize_tool_schemas([
        _tool("t", copy.deepcopy(original_params))
    ])
    sanitized_params = sanitized_tools[0]["function"]["parameters"]
    tuple_item = sanitized_params["properties"]["tuple"]["prefixItems"][0]
    assert set(tuple_item["properties"]) == {"bad_key"}

    model_args = {"tuple": [{"bad_key": "test"}]}
    assert unrename_tool_args(original_params, model_args) == {
        "tuple": [{"bad~key": "test"}]
    }


def test_unrename_tool_args_prefixItems_positional():
    original_params = {
        "type": "object",
        "properties": {
            "tuple": {
                "type": "array",
                "prefixItems": [
                    {
                        "type": "object",
                        "properties": {"first~key": {"type": "string"}},
                    },
                    {
                        "type": "object",
                        "properties": {"second~key": {"type": "string"}},
                    },
                ],
            }
        },
    }
    model_args = {"tuple": [{"first_key": "a"}, {"second_key": "b"}]}
    restored = unrename_tool_args(original_params, model_args)
    assert restored["tuple"][0] == {"first~key": "a"}
    assert restored["tuple"][1] == {"second~key": "b"}


def test_unrename_tool_args_prefixItems_and_items():
    original_params = {
        "type": "object",
        "properties": {
            "tuple": {
                "type": "array",
                "prefixItems": [
                    {
                        "type": "object",
                        "properties": {"pos~key": {"type": "string"}},
                    }
                ],
                "items": {
                    "type": "object",
                    "properties": {"trail~key": {"type": "string"}},
                },
            }
        },
    }
    model_args = {"tuple": [{"pos_key": "a"}, {"trail_key": "b"}, {"trail_key": "c"}]}
    restored = unrename_tool_args(original_params, model_args)
    assert restored["tuple"][0] == {"pos~key": "a"}
    assert restored["tuple"][1] == {"trail~key": "b"}
    assert restored["tuple"][2] == {"trail~key": "c"}


def test_unrename_tool_args_nested_prefixItems():
    original_params = {
        "type": "object",
        "properties": {
            "tuple": {
                "type": "array",
                "prefixItems": [
                    {
                        "type": "array",
                        "prefixItems": [
                            {
                                "type": "object",
                                "properties": {"bad~key": {"type": "string"}},
                            }
                        ],
                    }
                ],
            }
        },
    }
    model_args = {"tuple": [[{"bad_key": "value"}]]}

    assert unrename_tool_args(original_params, model_args) == {
        "tuple": [[{"bad~key": "value"}]]
    }


def test_unrename_tool_args_nested_homogeneous_items():
    original_params = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"bad~key": {"type": "string"}},
                    },
                },
            }
        },
    }
    model_args = {"rows": [[{"bad_key": "a"}], [{"bad_key": "b"}]]}

    assert unrename_tool_args(original_params, model_args) == {
        "rows": [[{"bad~key": "a"}], [{"bad~key": "b"}]]
    }


def test_unrename_tool_args_prefixItems_resolves_local_ref():
    original_params = {
        "type": "object",
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {"ref~key": {"type": "string"}},
            }
        },
        "properties": {
            "tuple": {
                "type": "array",
                "prefixItems": [{"$ref": "#/$defs/Item"}],
            }
        },
    }
    model_args = {"tuple": [{"ref_key": "value"}]}

    assert unrename_tool_args(original_params, model_args) == {
        "tuple": [{"ref~key": "value"}]
    }
