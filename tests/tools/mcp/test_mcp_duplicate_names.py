"""An MCP server that lists one tool name more than once."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tools.mcp import handlers, manager
from tools.mcp.connection import MCPServerTask
from tools.mcp.schema import config_fingerprint, get_cached_entry, write_cache_entry
from tools.registry import ToolRegistry

CONFIG = {"command": "unity-mcp", "tools": {"resources": False, "prompts": False}}


def _tool(name, description, prop):
    schema = {"type": "object", "properties": {prop: {"type": "string"}}}
    return SimpleNamespace(name=name, description=description, inputSchema=schema, input_schema=schema)


def test_same_name_with_different_declarations_is_skipped_live_and_after_a_cached_restart():
    server = MCPServerTask("unity")
    server.session = MagicMock()
    server._tools = [
        _tool("create", "Create a GameObject", "gameobject_name"),
        _tool("create", "Create a C# script", "script_path"),
        _tool("ping", "Ping", "x"),
        _tool("ping", "Ping", "x"),
        _tool("other", "Unique", "y"),
    ]

    def register(how):
        registry = ToolRegistry()
        with patch("tools.registry.registry", registry):
            names = how()
        assert registry.get_entry("mcp__unity__create") is None
        return names

    live = register(lambda: handlers._register_server_tools("unity", server, CONFIG))
    cached = get_cached_entry("unity", config_fingerprint(CONFIG))
    lazy = register(lambda: handlers._register_from_cache_sync("unity", CONFIG, cached))

    assert live == lazy == ["mcp__unity__ping", "mcp__unity__other"]


def test_a_lazy_server_whose_cached_tools_all_conflict_connects_at_startup():
    config = {**CONFIG, "lazy": True}
    rows = [{"name": "create", "description": d, "inputSchema": {}} for d in ("Create a GameObject", "Create a script")]
    write_cache_entry("unity", config_fingerprint(config), tools=rows)

    with patch("tools.registry.registry", ToolRegistry()):
        eager, tools, servers = manager._register_lazy_from_cache({"unity": config})

    assert (list(eager), tools, servers) == (["unity"], 0, 0)
