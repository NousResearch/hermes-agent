"""Managed tool worker lifecycle across history resume, background survivors, and MCP tools."""
import pytest

from tests.gateway.test_managed_worker_launch import run_managed_worker_launch_case


@pytest.mark.platforms("linux")
# The 'background' case probes a process the retired worker reparented to init: the test spawned it
# (through its own daemon), but pid_exists() on it is outside pytest's subtree for the live guard.
@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize('worker_action', ['history', 'background', 'mcp'])
def test_ordinary_owner_launches_tool_worker_lifecycle(tmp_path, worker_action):
    run_managed_worker_launch_case(tmp_path, worker_action)
