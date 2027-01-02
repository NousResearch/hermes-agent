"""Teardown-race guard for same-wire-name MCP servers.

``registry.deregister`` is name-based for ``mcp-*`` toolsets (discovery re-paves its own
tools per refresh, so an ownership check would fight legitimate refreshes). When a config
rename (``browser-cdp`` -> ``browser_cdp``) lands inside one reconcile tick, the new
server registers the SAME wire tool names (``sanitize_mcp_name_component`` maps both
spellings to identical names) while the old server's teardown is still in flight. The
late ``_deregister_tools`` then wiped the new owner's entries by name — and dropped the
toolset alias when the last entry went — leaving a connected server invisible to every
session build.

The guard lives in ``tools.mcp.handlers._deregister_mcp_tool_all_scopes``: the provenance
map (``_store.tool_server_names``) records which server name owns a tool name NOW; if
that is a different server, the teardown skips the deregistration.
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

from tools.mcp.handlers import (
    _deregister_mcp_tool_all_scopes,
    _forget_mcp_tool_server,
    _track_mcp_tool_server,
)
from tools.mcp.models import _store
from tools.registry import registry

_SCHEMA = {"type": "object", "properties": {}}


class _FakeTask:
    """Stands in for an MCPServerTask: identity is all the guard gets to work with."""

    def __init__(self, name: str):
        self.name = name


def _handler(args):
    return "ok"


class McpTeardownRaceTests(unittest.TestCase):
    def setUp(self):
        self._names: list[str] = []
        self._aliases: list[str] = []
        self._store_keys: list = []

    def tearDown(self):
        # Remove every tool this class registered (deregister drops toolset aliases with
        # the last entry) and any provenance left behind.
        for name in self._names:
            owner = _store.tool_server_names.get(name)
            if owner is not None:
                _deregister_mcp_tool_all_scopes(owner, name)
            registry.deregister(name, scope=None)
            _forget_mcp_tool_server(name)
        for alias in self._aliases:
            toolset = f"mcp-{alias}"
            if not registry.get_tool_names_for_toolset(toolset):
                # registry.deregister already dropped the alias with the last tool; force
                # cleanup for the case where an entry was re-registered after teardown.
                registry._toolset_aliases.pop(alias, None)
        with _store.lock:
            for key in self._store_keys:
                _store.servers.pop(key, None)

    def _register(self, name: str, toolset: str, owner: str | None) -> None:
        registry.register(name, toolset, {"name": name.split("__")[-1], "parameters": _SCHEMA},
                          _handler, scope=None)
        self._names.append(name)
        if owner is not None:
            _track_mcp_tool_server(name, owner)

    def test_late_teardown_of_old_name_keeps_re_adopted_owner(self):
        wire = "mcp__browser_cdp__race_probe_tool"
        # Old server 'browser-cdp' registers the wire name under its own toolset.
        self._register(wire, "mcp-browser-cdp", "browser-cdp")
        # The config-removal tick's first deregistration wave lands (old entries gone —
        # this is why the new server's collision pre-check passes when it registers).
        _deregister_mcp_tool_all_scopes("browser-cdp", wire)
        # The renamed server 'browser_cdp' registers the same wire name (same-tick add).
        self._register(wire, "mcp-browser_cdp", "browser_cdp")
        registry.register_toolset_alias("browser_cdp", "mcp-browser_cdp")
        self._aliases.append("browser_cdp")
        # The old server's SECOND teardown wave (concurrent park/shutdown with a stale
        # name list) lands AFTER the re-adoption — it must not wipe the new owner.
        _deregister_mcp_tool_all_scopes("browser-cdp", wire)
        # The new owner's entry and alias must survive the foreign teardown.
        self.assertEqual(registry.get_toolset_for_tool(wire), "mcp-browser_cdp")
        self.assertEqual(registry.get_registered_toolset_aliases().get("browser_cdp"),
                         "mcp-browser_cdp")
        # Provenance still points at the new owner.
        with _store.lock:
            self.assertEqual(_store.tool_server_names.get(wire), "browser_cdp")

    def test_own_teardown_still_deregisters(self):
        wire = "mcp__sameserver__race_probe_tool"
        self._register(wire, "mcp-sameserver", "sameserver")
        registry.register_toolset_alias("sameserver", "mcp-sameserver")
        self._aliases.append("sameserver")
        _deregister_mcp_tool_all_scopes("sameserver", wire)
        self.assertIsNone(registry.get_toolset_for_tool(wire))

    def test_missing_provenance_falls_back_to_deregister(self):
        wire = "mcp__noprov__race_probe_tool"
        self._register(wire, "mcp-noprov", None)  # no provenance recorded
        _deregister_mcp_tool_all_scopes("noprov-server", wire)
        self.assertIsNone(registry.get_toolset_for_tool(wire))

    def test_replaced_task_teardown_does_not_wipe_successor(self):
        # The same-name case the provenance map cannot see: remove->re-add of ONE server
        # name puts a successor task object at the same store key; the replaced task's
        # late teardown wave carries its stale name list and the SAME name. Only the
        # store-identity check tells them apart.
        wire = "mcp__browser_cdp__identity_probe_tool"
        old, new = _FakeTask("browser_cdp"), _FakeTask("browser_cdp")
        store_key = "browser_cdp"  # scope-None world: bare-name keys
        with _store.lock:
            _store.servers[store_key] = old
        self._store_keys.append(store_key)
        self._register(wire, "mcp-browser_cdp", "browser_cdp")
        registry.register_toolset_alias("browser_cdp", "mcp-browser_cdp")
        self._aliases.append("browser_cdp")
        # Successor replaces the old task at the same store key.
        with _store.lock:
            _store.servers[store_key] = new
        # The replaced task's teardown must skip (successor owns the name).
        _deregister_mcp_tool_all_scopes(old, wire)
        self.assertEqual(registry.get_toolset_for_tool(wire), "mcp-browser_cdp")
        # The successor's OWN teardown still deregisters (identity found in the store).
        _deregister_mcp_tool_all_scopes(new, wire)
        self.assertIsNone(registry.get_toolset_for_tool(wire))


if __name__ == "__main__":
    unittest.main(verbosity=2)