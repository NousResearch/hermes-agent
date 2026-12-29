"""The memory provider collector's ctx forwards the MCP plugin surface.

A provider that reads from an MCP server used to build its own ``PluginContext`` out of
private core imports (flagged by ``hermes plugins validate`` rule 9). The collector now
forwards ``call_mcp`` — with the per-server allowlist keyed to the PROVIDER's name, so
the forwarded path stays default-deny — and the ``get_portable_mcp_servers`` availability
read. ``__getattr__`` strictness is untouched: unknown attributes still raise.
"""

from unittest.mock import MagicMock

import pytest

from hermes_cli.plugins import PluginManifest
from hermes_cli.plugins_context import PluginContext
from plugins.memory import _ProviderCollector


def test_call_mcp_forwards_to_the_real_context_with_exact_arguments(monkeypatch):
    collector = _ProviderCollector(name="memtomem")
    forwarded = MagicMock()
    monkeypatch.setattr(collector, "_plugin_context", lambda: forwarded)

    collector.call_mcp("knowledge_rag", "query", {"q": "runbook"}, timeout=7)

    forwarded.call_mcp.assert_called_once_with(
        "knowledge_rag", "query", arguments={"q": "runbook"}, timeout=7)


def test_get_portable_mcp_servers_is_a_public_read_through_the_collector(monkeypatch):
    collector = _ProviderCollector(name="memtomem")
    forwarded = MagicMock()
    forwarded.get_portable_mcp_servers.return_value = {"knowledge_rag": {"command": "x"}}
    monkeypatch.setattr(collector, "_plugin_context", lambda: forwarded)

    assert collector.get_portable_mcp_servers() == {"knowledge_rag": {"command": "x"}}
    forwarded.get_portable_mcp_servers.assert_called_once_with()


def test_unknown_attribute_still_raises():
    collector = _ProviderCollector(name="memtomem")
    with pytest.raises(AttributeError):
        collector.not_a_registration_or_mcp_call


def test_plugin_context_get_portable_mcp_servers_delegates_to_the_manager():
    manager = MagicMock()
    manager.get_portable_mcp_servers.return_value = {"knowledge_rag": {"command": "x"}}
    ctx = PluginContext(PluginManifest(name="my-plugin"), manager)

    assert ctx.get_portable_mcp_servers() == {"knowledge_rag": {"command": "x"}}
    manager.get_portable_mcp_servers.assert_called_once_with()
