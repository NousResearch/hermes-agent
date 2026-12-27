"""Tools whose input schema is a ROOT union (zod ``z.union``/``discriminatedUnion``) stay usable.

A bare ``{"anyOf": [...]}`` root made the SDK reject the whole ``tools/list`` page, so the server
connected with zero tools; with ``"type": "object"`` beside the union, the provider-side strip of
root combinators left the model ``properties: {}``.
"""

from __future__ import annotations

import copy
import json
import sys
import textwrap

import pytest
from jsonschema import Draft202012Validator

from tests.tools.mcp.fixtures import reset_mcp_state
from tools.arg_coercion import coerce_tool_args
from tools.calls import handle_function_call
from tools.deferral import validate_deferred_call_args
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import get_runtime_store
from tools.mcp.schema import _normalize_mcp_input_schema
from tools.registry import registry
from tools.schema_sanitizer import sanitize_tool_schemas

_BRANCHES = [
    {"type": "object", "properties": {"action": {"type": "string", "const": "get"}, "record id": {"type": "string"}},
     "required": ["action", "record id"], "additionalProperties": False},
    {"type": "object", "properties": {"action": {"type": "string", "const": "search"}, "query": {"type": "string"},
                                      "limit": {"type": "integer"}},
     "required": ["action", "query"], "additionalProperties": False},
]
_NULLABLE_OUT = {"anyOf": [{"type": "object", "properties": {"owner": {"type": "string"}}}, {"type": "null"}]}

# The server checks each call against its own schema, as a real one does.
_SERVER = textwrap.dedent("""
    import json, sys
    from jsonschema import Draft202012Validator
    BRANCHES, OUT, MODERN = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3] == "stateless"
    TOOLS = [{"name": "typed", "description": "Records.", "inputSchema": {"type": "object", "oneOf": BRANCHES}},
             {"name": "bare", "description": "Records.", "inputSchema": {"anyOf": BRANCHES}},
             {"name": "plain", "inputSchema": {"type": "object", "properties": {}}, "outputSchema": OUT}]
    common = {"resultType": "complete", "cacheScope": "private", "ttlMs": 0} if MODERN else {}
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        reply = {"jsonrpc": "2.0", "id": msg["id"]}
        if msg["method"] == "server/discover" and MODERN:
            reply["result"] = {**common, "supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}
        elif msg["method"] == "initialize" and not MODERN:
            reply["result"] = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                               "serverInfo": {"name": "u", "version": "1"}}
        elif msg["method"] == "tools/list":
            reply["result"] = {**common, "tools": TOOLS}
        elif msg["method"] == "tools/call":
            tool = next(t for t in TOOLS if t["name"] == msg["params"]["name"])
            args = msg["params"].get("arguments") or {}
            errors = [e.message for e in Draft202012Validator(tool["inputSchema"]).iter_errors(args)]
            reply["result"] = {**common, "content": [{"type": "text", "text": json.dumps(errors or args)}],
                               "isError": bool(errors)}
        else:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        print(json.dumps(reply), flush=True)
""")


def _model_visible(schema: dict) -> dict:
    return sanitize_tool_schemas([{"type": "function", "function": schema}])[0]["function"]


@pytest.mark.parametrize("protocol", ["auto", "stateless"])
def test_union_tools_load_and_every_branch_reaches_the_server(hermes_home, tmp_path, protocol) -> None:
    script = tmp_path / "server.py"
    script.write_text(_SERVER, encoding="utf-8")
    hermes_home.write_config({"mcp_servers": {"u": {
        "command": sys.executable, "trust": "full", "protocol": protocol,
        "args": [str(script), json.dumps(_BRANCHES), json.dumps(_NULLABLE_OUT), protocol]}}})
    with reset_mcp_state():
        assert set(discover_mcp_tools()) >= {"mcp__u__typed", "mcp__u__bare", "mcp__u__plain"}
        for name in ("mcp__u__typed", "mcp__u__bare"):
            fn = _model_visible(registry.get_schema(name))
            assert fn["parameters"] == {
                "type": "object", "required": ["action"],
                "properties": {"action": {"type": "string", "enum": ["get", "search"]}, "record_id": {"type": "string"},
                               "query": {"type": "string"}, "limit": {"type": "integer"}}}
            assert fn["description"].endswith(
                'Argument sets (provide one): action="get", record id | action="search", query')
            for args, received in (
                    ({"action": "get", "record_id": "R-42"}, {"action": "get", "record id": "R-42"}),
                    ({"action": "search", "query": "x", "limit": "5"}, {"action": "search", "query": "x", "limit": 5})):
                assert validate_deferred_call_args(name, dict(args)) is None
                assert json.loads(json.loads(handle_function_call(name, dict(args)))["result"]) == received
            assert "NOT invoked" in (validate_deferred_call_args(name, {"action": "get", "query": "x"}) or "")
        # Only what the negotiated version rejects is repaired: 2026-07-28 accepts this output schema.
        plain = next(t for t in get_runtime_store().servers["u"]._tools if t.name == "plain")
        assert plain.output_schema == (
            _NULLABLE_OUT if protocol == "stateless" else {**_NULLABLE_OUT, "type": "object"})


_S, _I = {"type": "string"}, {"type": "integer"}
_FILTER = {"type": "object", "properties": {"owner": _S}, "required": ["owner"]}


@pytest.mark.parametrize("schema, required, accepted", [
    pytest.param({"allOf": [{"properties": {"id": _S, "x": _S}, "required": ["id"]},
                            {"properties": {"id": _S, "y": _I}, "required": ["id"]}]},
                 ["id"], [{"id": "a", "x": "b", "y": 1}], id="allOf parts share a required name"),
    pytest.param({"anyOf": [{"allOf": [{"properties": {"kind": {"const": "a"}}, "required": ["kind"]},
                                       {"properties": {"x": _S}, "required": ["x"]}]},
                            {"properties": {"kind": {"const": "b"}, "y": _I}, "required": ["kind", "y"]}]},
                 ["kind"], [{"kind": "a", "x": "v"}, {"kind": "b", "y": 1}], id="nested composition"),
    pytest.param({"anyOf": [{"properties": {"id": _S, "query": _S}, "required": ["id", "query"]}, True]},
                 [], [{"id": "R-42"}], id="an alternative that accepts anything"),
    pytest.param({"anyOf": [{"properties": {"op": {"const": "one"}, "filter": _FILTER}, "required": ["op", "filter"]},
                            {"properties": {"op": {"const": "many"}, "filters": {
                                "type": "array", "items": {"$ref": "#/anyOf/0/properties/filter"}}},
                             "required": ["op", "filters"]}]},
                 ["op"], [{"op": "many", "filters": [{"owner": "alice"}]}], id="path ref into a branch"),
    pytest.param({"anyOf": [{"properties": {"node": {"type": "object", "properties": {
                                "label": _S, "next": {"$ref": "#/anyOf/0/properties/node"}}}}},
                            {"properties": {"x": _S}}]},
                 [], [{"node": {"label": "a", "next": {"label": "b", "next": {}}}}], id="recursive ref"),
    pytest.param({"$defs": {"Tree": {"type": "object", "properties": {"kids": {
                      "type": "array", "items": {"$ref": "#/$defs/Tree"}}}}},
                  "oneOf": [{"properties": {"t": {"$ref": "#/$defs/Tree"}}}, {"properties": "malformed"}]},
                 [], [{"t": {"kids": [{"kids": []}]}}], id="shared definition"),
])
def test_lifted_schema_is_valid_and_accepts_each_alternative(schema, required, accepted) -> None:
    schema = {"type": "object", **schema}
    original = copy.deepcopy(schema)
    params = _model_visible({"name": "t", "description": "d", "parameters": schema})["parameters"]
    Draft202012Validator.check_schema(params)
    assert params["required"] == required
    assert not params.keys() & {"anyOf", "oneOf", "allOf"}
    for args in accepted:
        assert args.keys() <= params["properties"].keys()
        Draft202012Validator(params).validate(args)  # raises on a dangling $ref
    assert schema == original


def test_union_whose_branches_add_no_argument_is_left_as_it_was() -> None:
    fn = _model_visible({"name": "t", "description": "d", "parameters": {
        "type": "object", "properties": {"m": _S}, "oneOf": [{"required": ["m"]}, {"required": ["n"]}]}})
    assert fn == {"name": "t", "description": "d",
                  "parameters": {"type": "object", "properties": {"m": _S}, "required": []}}


@pytest.fixture
def register():
    """Register one tool the way discovery does; returns (model-visible parameters, dispatch repair)."""
    def _register(schema: dict):
        params = _normalize_mcp_input_schema({"type": "object", **schema})
        registry.register(name="mcp__u__t", toolset="mcp-u", handler=lambda args, **kw: "{}",
                          schema={"name": "mcp__u__t", "description": "d", "parameters": params})
        return (_model_visible(registry.get_schema("mcp__u__t"))["parameters"],
                lambda args: coerce_tool_args("mcp__u__t", copy.deepcopy(args)))
    yield _register
    registry.deregister("mcp__u__t")


def test_a_string_some_alternative_accepts_is_sent_unchanged(register) -> None:
    rows = {"type": "array", "items": {"anyOf": [_S, {"type": "object"}]}}
    _, repair = register({"anyOf": [
        {"properties": {"code": {"type": ["string", "integer"]}, "rows": rows}}, {"properties": {"n": _I}}]})
    assert repair({"code": "00123", "rows": ['{"x": 1}'], "n": "7"}) == {
        "code": "00123", "rows": ['{"x": 1}'], "n": 7}


def test_arguments_declared_beside_a_ref_are_shown_and_sent(register) -> None:
    schema = {
        "$defs": {"Base": {"type": "object", "properties": {"id": _S}, "required": ["id"]},
                  "Mid": {"$ref": "#/$defs/Base", "properties": {"mid key": _S}, "required": ["mid key"]}},
        "anyOf": [{"$ref": "#/$defs/Mid", "properties": {"extra": _FILTER}, "required": ["extra"]},
                  {"properties": {"id": _S, "more": {"$ref": "#/anyOf/0/properties/extra", "properties": {"a b": _S},
                                                     "required": ["a b"]}}, "required": ["id", "more"]}]}
    shown, repair = register(schema)
    assert shown["properties"].keys() == {"id", "mid_key", "extra", "more"} and shown["required"] == ["id"]
    for args, wire in (
            ({"id": "1", "mid_key": "m", "extra": {"owner": "o"}}, {"id": "1", "mid key": "m", "extra": {"owner": "o"}}),
            ({"id": "1", "more": {"owner": "o", "a_b": "x"}}, {"id": "1", "more": {"owner": "o", "a b": "x"}})):
        Draft202012Validator(shown).validate(args)
        assert repair(args) == wire
        Draft202012Validator(schema).validate(wire)
    assert list(Draft202012Validator(shown).iter_errors({"id": "1", "more": {"owner": "o"}}))  # "a_b" is required


def test_renamed_keys_inside_a_merged_argument_are_sent_under_their_own_name(register) -> None:
    def branch(key: str) -> dict:
        obj = {"type": "object", "properties": {key: _S}, "required": [key], "additionalProperties": False}
        return {"properties": {"filter": obj, "filters": {"type": "array", "items": obj}}, "required": ["filter", "filters"]}
    schema = {"anyOf": [branch("owner name"), branch("team/id"), branch("plain_id")]}
    shown, repair = register(schema)
    for seen, name in (("owner_name", "owner name"), ("team_id", "team/id"), ("plain_id", "plain_id")):
        args = {"filter": {seen: "x"}, "filters": [{seen: "y"}]}
        Draft202012Validator(shown).validate(args)
        assert repair(args) == {"filter": {name: "x"}, "filters": [{name: "y"}]}
        Draft202012Validator(schema).validate(repair(args))
