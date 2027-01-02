"""Bare-name resolution for MCP server toolsets shadowed by a same-name grouping.

A bare MCP server name in ``toolsets:`` resolves through ``get_toolset``. When a
registry grouping exists under the bare name -- built-in tools declaring
``toolset="<name>"`` create exactly that grouping -- the plugin-toolset branch
resolves the name to the GROUPING and never consults the server's alias or its
``mcp-<name>`` toolset: the server's registered tools stay invisible to session
builds even though discovery registered them and the server is connected. The
alias map alone does not save the name (the grouping branch runs first), and a
name with no grouping at all still fails to resolve while the alias is cold
(``_drop_toolset_aliases`` removes it with the server's last tool entry).

The fix pins bare-name resolution to the MCP owner: the live alias target, or
the ``mcp-<name>`` grouping as the durable convention join (raw and sanitized
spellings -- ``sanitize_mcp_name_component`` folds dashes to underscores).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
try:  # PM dependency activation (may execv); no-op outside the gateway toolchain
    import hermes_bootstrap
except ImportError:
    pass

from tools import toolsets
from tools.registry import registry

_SCHEMA = {"type": "object", "properties": {}}

_MCP_TOOLS = ("mcp__demo_cdp__cdp_list", "mcp__demo_cdp__cdp_click", "mcp__demo_cdp__cdp_eval")
_BUILTIN_STYLE = ("demo_cdp_probe_a", "demo_cdp_probe_b")


class McpBareNameResolutionTests(unittest.TestCase):
    def setUp(self):
        self._added: list[str] = []
        self._aliases: list[str] = []

    def tearDown(self):
        for alias in self._aliases:
            registry._toolset_aliases.pop(alias, None)
        for name in self._added:
            try:
                registry.deregister(name)
            except Exception:
                pass

    def _add(self, name: str, toolset: str) -> None:
        registry.register(
            name, toolset,
            {"name": name.split("__")[-1], "parameters": _SCHEMA},
            lambda args: "ok",
        )
        self._added.append(name)

    def _add_alias(self, alias: str, target: str) -> None:
        registry.register_toolset_alias(alias, target)
        self._aliases.append(alias)

    def _register_server_shape(self) -> None:
        """The collision shape: built-in-style grouping under the bare name plus
        a connected MCP server's tools under ``mcp-<name>``."""
        for name in _BUILTIN_STYLE:
            self._add(name, "demo-cdp")
        for name in _MCP_TOOLS:
            self._add(name, "mcp-demo-cdp")

    def test_grouping_does_not_shadow_server_with_alias_cold(self):
        self._register_server_shape()
        # No alias registered (cold): the bare name must still find the server.
        self.assertNotIn("demo-cdp", registry.get_registered_toolset_aliases())
        resolved = set(toolsets.resolve_toolset("demo-cdp"))
        self.assertTrue(set(_MCP_TOOLS) <= resolved,
                        f"bare name resolved to {sorted(resolved)}, missing the server's tools")

    def test_grouping_does_not_shadow_server_with_alias_live(self):
        self._register_server_shape()
        self._add_alias("demo-cdp", "mcp-demo-cdp")
        resolved = set(toolsets.resolve_toolset("demo-cdp"))
        self.assertTrue(set(_MCP_TOOLS) <= resolved,
                        f"live alias ignored: resolved {sorted(resolved)}")

    def test_selection_funnel_includes_server_tools(self):
        self._register_server_shape()
        selected = toolsets._select_tool_names(["demo-cdp"], None, quiet_mode=True)
        self.assertTrue(set(_MCP_TOOLS) <= selected,
                        f"selection missing the server's tools: {sorted(selected)}")

    def test_sanitized_spelling_grouping_found_without_alias(self):
        # A server whose tools landed under the SANITIZED grouping spelling
        # (dashes folded to underscores) and no bare-name grouping at all.
        self._add("mcp__demo_cdp__extra_tool", "mcp-demo_cdp")
        self.assertTrue(toolsets.validate_toolset("demo-cdp"),
                        "bare name with only a sanitized mcp- grouping must validate")
        self.assertIn("mcp__demo_cdp__extra_tool", set(toolsets.resolve_toolset("demo-cdp")))


if __name__ == "__main__":
    unittest.main(verbosity=2)