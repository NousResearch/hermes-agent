"""``plugin.tool(schema=...)``: a tool that publishes the schema it already has."""

from collections.abc import Mapping
from typing import Any

import pytest

from hermes_sdk import Plugin, ToolCall, ToolParams
from hermes_sdk.testing import FakeServices, TestHost
from hermes_sdk.tools import ArgumentError


def _schema(**changes: object) -> dict[str, Any]:
    return {
        "name": "data_read",
        "description": "Read rows from a table.",
        "parameters": {
            "type": "object",
            "title": "Read",
            "properties": {"table": {"type": "string", "title": "Table"}, "ctx": {"$ref": "#/$defs/Hint"}},
            "required": ["table"],
            "$defs": {"Hint": {"type": ["string", "null"]}},
        },
        **changes,
    }


def test_schema_is_published_as_written_and_names_the_tool():
    plugin, schema = Plugin(), _schema()

    @plugin.tool(schema=schema, toolset="warehouse", summary="Read rows")
    def handle(args):
        """Not what the model reads."""

    (tool,) = plugin.tools
    schema["parameters"]["properties"].clear()
    tool.schema["parameters"].clear()
    assert tool.schema == _schema()
    assert (tool.name, tool.description, tool.toolset, tool.summary) == (
        "data_read", "Read rows from a table.", "warehouse", "Read rows")
    assert plugin.declarations()["provides_tools"] == ["data_read"]
    assert plugin.owns(handle)
    with pytest.raises(ValueError, match="Duplicate tool: data_read"):
        plugin.tool(handle, schema=_schema())


def test_handler_receives_its_own_copy_of_the_arguments():
    plugin = Plugin()
    seen = []

    def read(ctx: ToolCall, args: dict[str, Any]) -> list:
        args["rows"].append("added")
        seen.append(args)
        return [ctx.session_id, sorted(args)]

    plugin.tool(read, schema=_schema())
    sent = {"table": "t", "ctx": "a hint", "undeclared": 1, "rows": ["a"]}
    with TestHost(plugin, services=FakeServices(session_id="chat")) as host:
        assert host.call_tool("data_read", sent) == ["chat", ["ctx", "rows", "table", "undeclared"]]
    assert seen == [{**sent, "rows": ["a", "added"]}] and sent["rows"] == ["a"]


@pytest.mark.parametrize("arguments", [[], {1: "a"}, {"table": float("nan")}, {"table": object()}])
def test_arguments_that_are_not_json_data_are_refused(arguments):
    plugin = Plugin()
    plugin.tool(lambda args: args, schema=_schema())
    with pytest.raises(ArgumentError, match="data_read: invalid arguments"):
        plugin.tools[0].parse(arguments)


def _typed(table: str): ...
def _grouped(args: ToolParams): ...
def _legacy(args, **kwargs): ...
def _two(args: dict, limit: int = 3): ...
def _none(): ...
def _only_call(ctx: ToolCall): ...
def _positional(args, /): ...


@pytest.mark.parametrize("handler", [_typed, _grouped, _legacy, _two, _none, _only_call, _positional])
def test_handler_must_take_the_arguments_as_one_dict(handler):
    with pytest.raises(TypeError, match="data_read: with schema=, the function takes the arguments as one dict"):
        Plugin().tool(handler, schema=_schema())


def _bare(args): ...
def _mapping(args: Mapping[str, object]): ...
def _keyword(ctx: ToolCall, *, args: dict): ...


@pytest.mark.parametrize("handler", [_bare, _mapping, _keyword])
def test_accepted_handler_shapes(handler):
    plugin = Plugin()
    plugin.tool(handler, schema=_schema())
    with TestHost(plugin) as host:
        assert host.call_tool("data_read", {}) is None


@pytest.mark.parametrize(("schema", "problem"), [
    ("data_read", "must be a mapping"),
    ({}, "needs a name"),
    (_schema(name=" "), "needs a name"),
    (_schema(description=None), "needs a description"),
    (_schema(parameters=None), "data_read: schema needs parameters"),
    (_schema(parameters={"default": float("inf")}), "data_read: schema must be JSON data"),
    (_schema(parameters={"default": {1, 2}}), "data_read: schema must be JSON data"),
])
def test_unusable_schema_is_refused_when_it_is_declared(schema, problem):
    with pytest.raises((TypeError, ValueError), match=problem):
        Plugin().tool(_bare, schema=schema)
