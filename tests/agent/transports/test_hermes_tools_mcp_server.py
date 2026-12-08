"""Tests for the hermes-tools-as-MCP server module surface.

We don't run a live MCP session in unit tests — that requires the codex
subprocess + client + an event loop. These tests pin the static
contract: the module imports, the EXPOSED_TOOLS list is sane, and the
build helper assembles a server when the SDK is present.
"""

from __future__ import annotations

import inspect

import pytest

from agent.transports.hermes_tools_mcp_server import (
    _signature_from_schema,
)


class TestSignatureFromSchema:
    """Test the JSON Schema -> Python signature conversion."""

    def test_simple_required_string_param(self):
        """A required string param becomes str with no default."""
        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        sig, annots = _signature_from_schema(schema)

        assert len(sig.parameters) == 1
        param = sig.parameters["query"]
        assert param.name == "query"
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
        assert annots["query"] is str
        assert param.default is inspect.Parameter.empty


    def test_skip_private_params(self):
        """Params starting with '_' are excluded from the signature."""
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "_internal": {"type": "string"},
            },
            "required": ["query", "_internal"],
        }
        sig, annots = _signature_from_schema(schema)

        assert "_internal" not in sig.parameters
        assert "_internal" not in annots
        assert "query" in sig.parameters

    def test_all_json_types(self):
        """All JSON schema types map to correct Python types."""
        schema = {
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "n": {"type": "number"},
                "b": {"type": "boolean"},
                "a": {"type": "array"},
                "o": {"type": "object"},
            },
            "required": ["s", "i", "n", "b", "a", "o"],
        }
        _sig, annots = _signature_from_schema(schema)

        assert annots["s"] is str
        assert annots["i"] is int
        assert annots["n"] is float
        assert annots["b"] is bool
        assert annots["a"] is list
        assert annots["o"] is dict


class TestAdvertisedParameters:
    """What a Codex model reads about a parameter comes from the schema this server lists."""

    def test_listed_schema_keeps_each_parameter_description_and_limit(self):
        import asyncio

        from mcp.server import MCPServer

        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search for."},
                "limit": {"type": "integer", "description": "Rows to return.", "default": 5, "minimum": 1, "maximum": 100},
                "urls": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                "mode": {"type": "string", "enum": ["fast", "deep"]},
            },
            "required": ["query"],
        }
        sig, annots = _signature_from_schema(schema)

        def search(**arguments):
            return "{}"

        search.__signature__ = sig
        search.__annotations__ = {**annots, "return": str}
        server = MCPServer("probe")
        server.add_tool(search, name="search", description="Search.")
        listed = asyncio.run(server.list_tools())[0].model_dump()
        advertised = next(value for key, value in listed.items() if key.lower().startswith("input"))["properties"]

        assert advertised["query"]["description"] == "Text to search for."
        assert {key: advertised["limit"][key] for key in ("description", "default", "minimum", "maximum")} == {
            "description": "Rows to return.", "default": 5, "minimum": 1, "maximum": 100}
        assert advertised["urls"]["items"] == {"type": "string"} and advertised["urls"]["maxItems"] == 5
        assert advertised["mode"]["enum"] == ["fast", "deep"]

    def test_value_past_an_advertised_limit_still_reaches_the_tool(self):
        """Hermes's own handler cuts or refuses past a limit; the SDK must not refuse first."""
        import asyncio

        from mcp.server import MCPServer

        sig, annots = _signature_from_schema({
            "type": "object", "properties": {"limit": {"type": "integer", "maximum": 100}}, "required": ["limit"]})
        received = []

        def search(**arguments):
            received.append(arguments)
            return "{}"

        search.__signature__ = sig
        search.__annotations__ = {**annots, "return": str}
        server = MCPServer("probe")
        server.add_tool(search, name="search", description="Search.")
        asyncio.run(server.call_tool("search", {"limit": 500}))

        assert received == [{"limit": 500}]


class TestModuleSurface:

    def test_exposed_tools_are_safe_subset(self):
        """We MUST NOT expose tools codex already has, because codex'
        own builtins are better-integrated with its sandbox + approvals.
        Specifically: no terminal/shell, no read_file/write_file, no
        patch — those are codex's built-in tools."""
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
        forbidden = {
            "terminal", "shell", "read_file", "write_file", "patch",
            "search_files", "process",
        }
        leaked = forbidden & set(EXPOSED_TOOLS)
        assert not leaked, (
            f"these tools must NOT be exposed via the codex callback "
            f"because codex has built-in equivalents: {leaked}"
        )


    def test_every_exposed_tool_is_a_core_registered_tool(self):
        """Each exposed name must dispatch through handle_function_call in a plain Hermes process:
        a name only a plugin registers (the camofox plugin's browser_navigate & co.) is not core."""
        from tools import schemas as tool_schemas
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
        missing = set(EXPOSED_TOOLS) - set(tool_schemas.get_all_tool_names())
        assert not missing, f"EXPOSED_TOOLS names no core tool registers: {sorted(missing)}"


class TestMain:
    def test_main_returns_2_when_mcp_unavailable(self, monkeypatch):
        """When the mcp package isn't installed, main() should exit
        cleanly with code 2 and an install hint, not crash."""
        import agent.transports.hermes_tools_mcp_server as m

        def boom_build(*a, **kw):
            raise ImportError("mcp not installed")

        monkeypatch.setattr(m, "_build_server", boom_build)
        rc = m.main(["--verbose"])
        assert rc == 2

    def test_main_handles_keyboard_interrupt(self, monkeypatch):
        import agent.transports.hermes_tools_mcp_server as m

        class FakeServer:
            def run(self):
                raise KeyboardInterrupt()

        monkeypatch.setattr(m, "_build_server", lambda: FakeServer())
        rc = m.main([])
        assert rc == 0

    def test_main_returns_1_on_runtime_error(self, monkeypatch):
        import agent.transports.hermes_tools_mcp_server as m

        class CrashingServer:
            def run(self):
                raise RuntimeError("boom")

        monkeypatch.setattr(m, "_build_server", lambda: CrashingServer())
        rc = m.main([])
        assert rc == 1


class TestDisabledToolsetsPolicy:
    """#165766: hermes-tools MCP server must enforce agent.disabled_toolsets from config.yaml."""

    @staticmethod
    def _configure_home(tmp_path, monkeypatch, config_text: str) -> None:
        from tools.registry import invalidate_check_fn_cache

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(config_text, encoding="utf-8")
        invalidate_check_fn_cache()

    def test_disabled_web_toolset_omits_tools_and_blocks_calls(self, tmp_path, monkeypatch):
        import asyncio
        import tools.calls as tool_calls

        self._configure_home(
            tmp_path,
            monkeypatch,
            "web:\n  backend: tavily\nagent:\n  disabled_toolsets:\n    - web\n",
        )
        dispatched = []
        monkeypatch.setattr(
            tool_calls,
            "handle_function_call",
            lambda name, args: dispatched.append((name, args)) or "{}",
        )

        from agent.transports.hermes_tools_mcp_server import _build_server

        server = _build_server()
        names = {t.name for t in asyncio.run(server.list_tools())}
        assert "web_search" not in names
        assert "web_extract" not in names
        assert "skills_list" in names
        assert "skill_view" in names

        with pytest.raises(Exception):
            asyncio.run(server.call_tool("web_search", {"query": "release notes"}))
        assert dispatched == []

    def test_web_toolset_exposed_when_not_disabled(self, tmp_path, monkeypatch):
        import asyncio

        self._configure_home(
            tmp_path,
            monkeypatch,
            "web:\n  backend: tavily\n",
        )

        from agent.transports.hermes_tools_mcp_server import _build_server

        server = _build_server()
        names = {t.name for t in asyncio.run(server.list_tools())}
        assert "web_search" in names
        assert "web_extract" in names

    def test_scalar_disabled_toolset_string_is_enforced(self, tmp_path, monkeypatch):
        import asyncio

        self._configure_home(
            tmp_path,
            monkeypatch,
            "web:\n  backend: tavily\nagent:\n  disabled_toolsets: web\n",
        )

        from agent.transports.hermes_tools_mcp_server import _build_server

        server = _build_server()
        names = {t.name for t in asyncio.run(server.list_tools())}
        assert "web_search" not in names
        assert "web_extract" not in names
        assert "skills_list" in names

