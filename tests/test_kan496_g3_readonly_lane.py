#!/usr/bin/env python3
"""Wave 2A (KAN-496 / G3): Readonly Lane Advertised-Tool Filter & Denial Counter Tests."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.tool_executor import (  # noqa: E402
    _readonly_lane_tool_block,
    filter_advertised_tools_for_readonly,
    get_readonly_denial_count,
    reset_readonly_denial_count,
)


def test_advertised_tool_list_filter_strips_write_tools() -> None:
    tools = [
        {"type": "function", "function": {"name": "read_file"}},
        {"type": "function", "function": {"name": "web_search"}},
        {"type": "function", "function": {"name": "write_file"}},
        {"type": "function", "function": {"name": "patch"}},
        {"type": "function", "function": {"name": "terminal"}},
        {"type": "function", "function": {"name": "run_command"}},
        {"type": "function", "function": {"name": "delegate_task"}},
    ]
    filtered = filter_advertised_tools_for_readonly(tools, readonly_lane=True)
    names = [t["function"]["name"] for t in filtered]
    assert names == ["read_file", "web_search"]

    unfiltered = filter_advertised_tools_for_readonly(tools, readonly_lane=False)
    assert len(unfiltered) == len(tools)


def test_readonly_lane_dispatcher_block_and_denial_counter() -> None:
    reset_readonly_denial_count()
    assert get_readonly_denial_count() == 0

    ro_agent = SimpleNamespace(readonly_lane=True, execution_lane="readonly_lane")
    normal_agent = SimpleNamespace(readonly_lane=False, execution_lane="standard")

    # Read tool allowed in readonly_lane
    assert _readonly_lane_tool_block(ro_agent, "read_file") is None
    assert get_readonly_denial_count() == 0

    # Write tool blocked + denial counter incremented
    res = _readonly_lane_tool_block(ro_agent, "write_file")
    assert res is not None
    assert "READONLY_LANE_DENIED" in res["reason"]
    assert res["exit"] == 3
    assert get_readonly_denial_count() == 1

    # Normal agent unaffected
    assert _readonly_lane_tool_block(normal_agent, "write_file") is None
    assert get_readonly_denial_count() == 1
