"""Application requirements compose with live, recycled, and lazy MCP connections."""

from __future__ import annotations
from tools.mcp.models import get_runtime_store

import sys
from types import SimpleNamespace

import pytest

from hermes_platform import declaration


@pytest.mark.parametrize("connection", ["live", "recycled", "lazy", "absent"])
def test_check_fn_composes_connection_and_registered_requirement(tmp_path, monkeypatch, connection):
    from tools.mcp import connection as mcp_tool, handlers as mcp_tool_handlers
    from tools.mcp.models import _resolve_server_key

    monkeypatch.setattr(declaration, "_REGISTRY", {})
    _st = get_runtime_store()
    monkeypatch.setattr(_st, "servers", {})
    monkeypatch.setattr(_st, "lazy_configs", {})
    monkeypatch.setattr(_st, "tool_scopes", {})
    name = "declaration-test-server"
    key = _resolve_server_key(name)
    if connection == "lazy":
        _st.lazy_configs[key] = {}
    elif connection != "absent":
        get_runtime_store().servers[key] = SimpleNamespace(
            session=object() if connection == "live" else None,
            _is_recycled_stdio=lambda: connection == "recycled",
        )
    check = mcp_tool_handlers._make_check_fn(name)
    connected = connection != "absent"
    assert check() is connected

    location = tmp_path / "application.exe"
    decl = declaration.parse_declaration(
        name, {sys.platform: {"presence": "executable", "location": str(location)}},
        {"app": True}, where="test-plugin/plugin.yaml",
    )
    declaration.register(name, decl)
    assert check() is False
    location.write_text("presence fixture", encoding="utf-8")
    assert check() is connected
    location.unlink()
    assert check() is False
    declaration.clear()
    assert check() is connected
