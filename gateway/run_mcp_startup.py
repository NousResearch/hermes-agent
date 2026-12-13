"""Bound concurrent startup discovery while preserving per-profile context."""

import asyncio
import time


async def discover_profile_tools(homes, profile_scope, discover_mcp_tools, logger):
    """Wait for all homes, logging each failure without skipping the remaining profiles."""
    from hermes_startup_watchdog import report_startup_progress
    from tools.mcp.runtime import discovery_pass_lease_seconds

    lease_s = discovery_pass_lease_seconds()
    # Only the event loop advances this iterator. Bind and reset each
    # profile inside its own copied context, including on discovery failure.
    pending = iter(homes)

    def discover(home):
        with profile_scope(home):
            discover_mcp_tools()

    async def worker():
        for profile_name, profile_home in pending:
            report_startup_progress(lease_s, phase=f"mcp_discovery:{profile_name}")
            started = time.monotonic()
            logger.info("MCP tool discovery starting for profile '%s'", profile_name)
            try:
                await asyncio.to_thread(discover, profile_home)
            except Exception:
                logger.warning("MCP tool discovery failed for profile '%s' after %.2fs", profile_name, time.monotonic() - started, exc_info=True)
            else:
                logger.info("MCP tool discovery finished for profile '%s' in %.2fs", profile_name, time.monotonic() - started)

    async with asyncio.TaskGroup() as group:
        for _ in range(4):
            group.create_task(worker())
