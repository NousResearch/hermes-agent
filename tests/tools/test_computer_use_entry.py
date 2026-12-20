"""Computer use stays directly callable only in its dedicated tool selection."""

import json
import shutil

import pytest

from tools.computer_use import program
from tools.deferral import dispatch_tool_describe
from tools.schemas import get_tool_definitions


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
    direct = definitions(only)["computer_use"]
    actions = direct["parameters"]["properties"]["action"]["enum"]
    assert actions == ["program"]
    assert "code" in direct["parameters"]["properties"]
    assert "computer_use" not in definitions(mixed)
    raw = get_tool_definitions(enabled_toolsets=mixed, quiet_mode=True, skip_tool_search_assembly=True)
    described = json.loads(dispatch_tool_describe({"names": only}, current_tool_defs=raw))
    mixed_actions = described["tools"]["computer_use"]["parameters"]["properties"]["action"]["enum"]
    assert {"program", "click", "run_steps", "capture"} <= set(mixed_actions)
