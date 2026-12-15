"""An administrator's managed MCP tool exclusion survives a user ``include`` list.

The managed overlay deep-merges leaf by leaf, so a user ``tools.include`` sits beside the pinned
``tools.exclude``; include winning used to re-register the excluded tool on every config shape.
"""
from __future__ import annotations

import pytest

from hermes_cli import config as hc_config
from hermes_cli.config import load_config
from hermes_cli.mcp_config import apply_portable_server_overrides
from tools.mcp.handlers import _make_tool_filter
from tui_gateway.mcp_rpc_helpers import summarize_server

_MANAGED = "delete_x"


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home, managed = tmp_path / "home", tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.setattr(hc_config, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(hc_config, "_RAW_CONFIG_CACHE", {})
    return home, managed


@pytest.mark.parametrize(
    ("managed_yaml", "user_yaml", "effective"),
    [
        (  # plugin-provided server: the per-profile override lives under plugins.mcp_tools
            "plugins:\n  mcp_tools:\n    srv:\n      exclude: [delete_x]\n",
            "plugins:\n  mcp_tools:\n    srv:\n      include: [read_x, delete_x]\n",
            lambda: apply_portable_server_overrides("srv", {"command": "srv-bin"}, load_config()),
        ),
        (  # config-owned server
            "mcp_servers:\n  srv:\n    tools:\n      exclude: [delete_x]\n",
            "mcp_servers:\n  srv:\n    command: srv-bin\n    tools:\n      include: [read_x, delete_x]\n",
            lambda: load_config()["mcp_servers"]["srv"],
        ),
    ],
    ids=["plugin-override", "config-server"],
)
def test_user_include_cannot_reenable_a_managed_exclusion(homes, managed_yaml, user_yaml, effective):
    home, managed = homes
    (managed / "config.yaml").write_text(managed_yaml, encoding="utf-8")
    (home / "config.yaml").write_text(user_yaml, encoding="utf-8")

    cfg = effective()
    registers = _make_tool_filter("srv", cfg)

    assert registers("read_x") is True
    assert registers(_MANAGED) is False
    assert summarize_server("srv", cfg, "srv-plugin")["managed_exclude"] == [_MANAGED]

def test_managed_exclusion_written_as_an_env_reference_still_wins(homes, monkeypatch):
    home, managed = homes
    monkeypatch.setenv("BLOCKED_TOOL", _MANAGED)
    (managed / "config.yaml").write_text(
        "plugins:\n  mcp_tools:\n    srv:\n      exclude: ['${BLOCKED_TOOL}']\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "plugins:\n  mcp_tools:\n    srv:\n      include: [read_x, delete_x]\n", encoding="utf-8")

    cfg = apply_portable_server_overrides("srv", {"command": "srv-bin"}, load_config())
    registers = _make_tool_filter("srv", cfg)

    assert registers("read_x") is True
    assert registers(_MANAGED) is False
    assert summarize_server("srv", cfg, "srv-plugin")["managed_exclude"] == [_MANAGED]
