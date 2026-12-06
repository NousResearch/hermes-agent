"""JSON Schema pass-through onto mcp tools."""

from __future__ import annotations

import asyncio
import json

import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool

from agent.transports.mcp_schema import register_passthrough_tool
from tools.cronjob_tools import CRONJOB_SCHEMA
from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA
from tools.memory_tool import MEMORY_SCHEMA

_SECRET = "ghp_" + ("a" * 20)


def _parameters():
    return {
        "delegate_task": DELEGATE_TASK_SCHEMA["parameters"],
        "memory": MEMORY_SCHEMA["parameters"],
        "cronjob_manage": CRONJOB_SCHEMA["parameters"],
    }


def _descriptions():
    return {
        "delegate_task": DELEGATE_TASK_SCHEMA["description"],
        "memory": MEMORY_SCHEMA["description"],
        "cronjob_manage": CRONJOB_SCHEMA["description"],
    }


def _server(captured):
    server = MCPServer("schema-pass-through")

    def _handler(name):
        def handler(**kwargs):
            captured[name] = kwargs
            return json.dumps({"tool": name, "ok": True})

        return handler

    descriptions = _descriptions()
    for name, parameters in _parameters().items():
        register_passthrough_tool(
            server,
            name=name,
            description=descriptions[name],
            parameters=parameters,
            handler=_handler(name),
        )
    return server


def _listed(server):
    tools = asyncio.run(server.list_tools())
    return {tool.name: tool.model_dump(by_alias=True)["inputSchema"] for tool in tools}


def test_list_tools_input_schema_equals_hermes_schema():
    server = _server({})
    listed = _listed(server)
    expected = _parameters()
    for name, parameters in expected.items():
        assert listed[name] == parameters
        registered = server._tool_manager.get_tool(name)
        assert registered.parameters == parameters
        assert registered.parameters["type"] == "object"
    tasks = listed["delegate_task"]["properties"]["tasks"]
    assert tasks["items"]["required"] == ["goal"]
    operations = listed["memory"]["properties"]["operations"]
    assert operations["items"]["properties"]["action"]["enum"] == ["add", "patch", "remove"]
    assert operations["items"]["additionalProperties"] is False
    assert listed["memory"]["properties"]["target"]["enum"] == ["memory", "user"]
    assert listed["cronjob_manage"]["properties"]["repeat"]["type"] == "integer"
    assert listed["cronjob_manage"]["required"] == ["action"]


def test_registration_does_not_call_tool_from_function(monkeypatch):
    calls = []
    real = Tool.from_function

    def _spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(Tool, "from_function", _spy)
    server = _server({})
    assert calls == []
    tool = server._tool_manager.get_tool("memory")
    assert tool.parameters == MEMORY_SCHEMA["parameters"]


def test_valid_nested_call_keeps_integers_and_enums():
    captured = {}
    server = _server(captured)
    asyncio.run(
        server.call_tool(
            "delegate_task",
            {"tasks": [{"goal": "check logs", "context": "short"}]},
        )
    )
    assert captured["delegate_task"]["tasks"][0]["goal"] == "check logs"
    asyncio.run(server.call_tool("cronjob_manage", {"action": "list", "repeat": 3}))
    assert captured["cronjob_manage"]["repeat"] == 3
    assert type(captured["cronjob_manage"]["repeat"]) is int
    asyncio.run(
        server.call_tool(
            "memory",
            {"target": "user", "operations": [{"action": "add", "content": "likes tea"}]},
        )
    )
    assert captured["memory"]["operations"][0]["action"] == "add"


@pytest.mark.parametrize(
    ("name", "arguments", "path_bits"),
    [
        ("memory", {}, ("target",)),
        ("memory", {"target": "memory", "operations": [{}]}, ("operations",)),
        (
            "memory",
            {"target": "memory", "operations": [{"action": _SECRET}]},
            ("operations", "action"),
        ),
        (
            "memory",
            {"target": "memory", "operations": [{"action": "explode"}]},
            ("operations", "action"),
        ),
        ("cronjob_manage", {}, ("action",)),
    ],
)
def test_schema_errors_name_the_path_and_hide_secrets(name, arguments, path_bits):
    server = _server({})
    with pytest.raises(ToolError) as raised:
        asyncio.run(server.call_tool(name, arguments))
    message = str(raised.value)
    for bit in path_bits:
        assert bit in message
    assert _SECRET not in message
    assert "ghp_" not in message


def test_docstring_names_fail_closed_rules():
    import agent.transports.mcp_schema as schema

    text = schema.__doc__ or ""
    assert "prompt" in text
    assert "caller_kind" in text
    assert "operator" in text and "oneshot" in text
    assert "identity" in text.lower() or "session_id" in text
