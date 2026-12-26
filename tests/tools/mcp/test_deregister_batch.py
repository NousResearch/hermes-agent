"""Disconnecting one server must not rescan all previously removed tools per removal."""

from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

from tools.mcp import handlers
from tools.mcp.connection import MCPServerTask
from tools.registry import registry


def test_disconnect_scans_once_and_keeps_same_named_peer_alias(monkeypatch):
    names = [f"echo_{i}" for i in range(40)]
    task = SimpleNamespace(name="echo", _registered_tool_names=names.copy())
    peer = SimpleNamespace(name="echo", _registered_tool_names=["other"])
    key, other = ("one", "echo"), ("two", "echo")
    store = SimpleNamespace(
        lock=RLock(),
        servers={key: task, other: peer},
        tool_scopes={key: {"one", "adopter"}, other: {"two"}},
        tool_server_names=dict.fromkeys(names, "echo"),
    )
    monkeypatch.setattr(handlers, "_store", store)
    live = {(name, scope) for name in names for scope in ("one", "adopter")}
    live.add(("other", "two"))
    lookup = Mock(side_effect=lambda name, scope: True if (name, scope) in live else None)
    alias = Mock()
    monkeypatch.setattr(registry, "deregister", lambda name, scope: live.remove((name, scope)))
    monkeypatch.setattr(registry, "snapshot_registration", lookup)
    monkeypatch.setattr(registry, "register_toolset_alias", alias)

    MCPServerTask._deregister_tools(task)

    assert live == {("other", "two")}
    assert not store.tool_server_names
    assert task._registered_tool_names == []
    assert lookup.call_count <= 2 * len(names) + 1
    alias.assert_called_once_with("echo", "mcp-echo")
