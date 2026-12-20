"""Computer use stays directly callable only in its dedicated tool selection."""

import json
import shutil
from types import SimpleNamespace

import pytest

from tools.computer_use import program
from tools.deferral import dispatch_tool_describe
from tools.schemas import get_tool_definitions
from tools.toolsets import agent_tool_surface


@pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")
def test_program_surface_is_direct_without_changing_mixed_discovery(monkeypatch):
    if driver := shutil.which("cua-driver"):
        monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", driver)

    def definitions(toolsets, raw=False):
        return {t["function"]["name"]: t["function"] for t in get_tool_definitions(
            enabled_toolsets=toolsets, quiet_mode=True, skip_tool_search_assembly=raw)}

    only, mixed = ["computer_use"], ["computer_use", "file"]
    if not definitions(only, raw=True):
        pytest.skip("requires computer use backend")
    assert "computer_use" not in definitions(mixed)
    def surface(device):
        agent = SimpleNamespace(enabled_toolsets=only, user_device=device)
        tools = agent_tool_surface(agent, get_tool_definitions(enabled_toolsets=only, quiet_mode=True))
        return next(t["function"] for t in tools if t["function"]["name"] == "computer_use")

    connected = surface({"computer_use": True, "os": "Windows"})["parameters"]["properties"]
    assert "device" in connected and "click" in connected["action"]["enum"]
    direct = surface(None)
    actions = direct["parameters"]["properties"]["action"]["enum"]
    assert actions == ["program"]
    assert set(direct["parameters"]["properties"]) == {"action", "code"}
    assert "computer_use" not in definitions(mixed)
    raw = get_tool_definitions(enabled_toolsets=mixed, quiet_mode=True, skip_tool_search_assembly=True)
    described = json.loads(dispatch_tool_describe({"names": only}, current_tool_defs=raw))
    mixed_actions = described["tools"]["computer_use"]["parameters"]["properties"]["action"]["enum"]
    assert {"program", "click", "run_steps", "capture"} <= set(mixed_actions)


def test_notebook_wait_is_private_to_the_prepared_driver(monkeypatch):
    from tools.computer_use.cua_backend import CuaDriverBackend

    key = "CUA_DRIVER_WINDOW_CHANGE_TIMEOUT_MS"
    monkeypatch.delenv(key, raising=False)
    ordinary, dedicated = (CuaDriverBackend("unrestricted") for _ in range(2))
    dedicated.prepare_notebook()
    assert key not in ordinary._embedded_daemon.child_env()
    assert dedicated._embedded_daemon.child_env()[key] == "0"
    monkeypatch.setenv(key, "350")
    assert dedicated._embedded_daemon.child_env()[key] == "350"
