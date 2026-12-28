"""Preserve a locally reviewed import's exact restrictions through config and runtime."""
from types import SimpleNamespace

import pytest

from hermes_cli import mcp_config
from tools.mcp.handlers import _make_tool_filter, _select_utility_schemas
from tools.mcp.models import _resolve_tool_timeout


@pytest.mark.parametrize(("tools", "allowed"), [
    ({"include": []}, ()),
    ({"include": ["one"]}, ("one",)),
    ({"exclude": ["two"]}, ("one", "three")),
])
def test_reviewed_import_policy_persists_without_expanding_tools(monkeypatch, tools, allowed):
    disk = {}
    monkeypatch.setattr(mcp_config, "_get_mcp_servers", lambda: disk.get("mcp_servers", {}))
    monkeypatch.setattr(mcp_config, "load_config", lambda: dict(disk))
    monkeypatch.setattr(mcp_config, "save_config", lambda cfg: disk.update(cfg))
    entry = {
        "url": "http://localhost:1234/mcp",
        "tools": {**tools, "resources": False, "prompts": False},
        "connect_timeout": 1.5,
        "timeout": 2,
    }
    assert mcp_config._replace_mcp_servers({"fixture": entry}) == (True, [])
    assert disk["mcp_servers"]["fixture"] == entry
    persisted = disk["mcp_servers"]["fixture"]
    predicate = _make_tool_filter("fixture", persisted)
    assert tuple(name for name in ("one", "two", "three") if predicate(name)) == allowed
    server = SimpleNamespace(
        initialize_result=SimpleNamespace(capabilities=SimpleNamespace(resources={}, prompts={})),
        session=SimpleNamespace(),
    )
    assert _select_utility_schemas("fixture", server, persisted) == []
    assert _resolve_tool_timeout(persisted) == 2
