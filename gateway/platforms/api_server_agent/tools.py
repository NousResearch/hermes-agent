"""Resolve API execution limits and prepare the selected profile's MCP tool surface."""

from typing import Any

from gateway.hosted_room_execution_policy import RoomExecutionPolicy
from gateway.session_mcp_tools import prepare_scoped_mcp_tools
from tools.toolsets import _get_platform_tools


def prepare_agent_tools(
    config: dict[str, Any], max_iterations: int, *, room_dispatch: dict[str, Any] | None = None,
    room_execution_policy: dict[str, Any] | None = None,
) -> tuple[list[str], int]:
    """Run in the turn's scoped worker thread, before AIAgent snapshots tool schemas."""
    enabled_toolsets = sorted(_get_platform_tools(config, "api_server"))
    if room_dispatch is not None:
        policy = RoomExecutionPolicy.from_mapping(room_execution_policy or {})
        enabled_toolsets = list(policy.enabled_toolsets)
        max_iterations = policy.max_iterations
    # Gateway boot may have connected these servers outside the session registry scope.
    # Discovery adopts matching live connections into this scope without changing old turns.
    prepare_scoped_mcp_tools(enabled_toolsets)
    return enabled_toolsets, max_iterations
