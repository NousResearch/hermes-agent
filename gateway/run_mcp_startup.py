"""MCP discovery for the profiles a gateway starts to serve, off the readiness path.

Discovery never holds up platforms or READY: a dead server takes its whole connect timeout. The
profiles connect side by side, a few at a time, and an agent built before its own profile is done
waits for that profile alone, a few seconds at most (``hermes_cli.mcp_startup.wait_for_boot_mcp_discovery``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Coroutine, Iterable
from concurrent.futures import CancelledError
from functools import partial
from pathlib import Path
from typing import Any, Optional

from hermes_cli import mcp_startup
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import hermes_home_key

logger = logging.getLogger("gateway.run")

# Every profile may spawn several stdio servers: bound the profiles connecting at once.
_CONCURRENT_PROFILES = 4


def _discover(name: str, home: Optional[Path]) -> None:
    """Connect one profile's servers inside its own scope (none: a single-profile gateway)."""
    from gateway.run import _profile_runtime_scope
    started = time.monotonic()
    logger.info("MCP tool discovery starting for profile '%s'", name)
    try:
        with _profile_runtime_scope(home) if home is not None else contextlib.nullcontext():
            if home is not None:
                from gateway.run_catalog_recovery import refresh_recalls_before_load
                refresh_recalls_before_load(home)  # reading the servers loads the profile's plugins
                # Boot still runs discovery for plugin and catalog reconciliation.
                mcp_startup.profile_mcp_configured(logger=logger)
            mcp_startup._discover_mcp_tools_without_interactive_oauth()
    except (CancelledError, InterruptedError):  # shutdown, or the profile's removal, ended it
        logger.info("MCP tool discovery stopped for profile '%s'", name)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- one profile's servers are optional
        logger.warning("MCP tool discovery failed for profile '%s' after %.2fs", name,
                       time.monotonic() - started, exc_info=True)
    else:
        logger.info("MCP tool discovery finished for profile '%s' in %.2fs", name, time.monotonic() - started)


async def _run_queued(queued: dict[str, mcp_startup.BootDiscovery]) -> None:
    from gateway.run import _async_profile_runtime_scope, _await_thread_exit
    limit = asyncio.Semaphore(_CONCURRENT_PROFILES)

    async def run_one(key: str, boot: mcp_startup.BootDiscovery) -> None:
        home = boot.home
        async with limit:
            if home is not None:
                # Leaves the profile's scope prepared for its first message (#152902).
                with contextlib.suppress(Exception, ConfigBackendUnavailable):
                    async with _async_profile_runtime_scope(home):
                        pass
            await _await_thread_exit(mcp_startup.start_boot_mcp_discovery(key, boot), timeout=float("inf"))

    try:
        await asyncio.gather(*(run_one(key, boot) for key, boot in queued.items()))
    except asyncio.CancelledError:  # the gateway is stopping, with or without turns to interrupt:
        mcp_startup.interrupt_boot_mcp_discovery()  # one still waiting for a lock must not connect after teardown
        raise
    finally:
        mcp_startup.drop_boot_mcp_discovery(queued)


def queue_mcp_discovery(profile_homes: Iterable[tuple[str, Optional[Path]]]) -> dict[str, mcp_startup.BootDiscovery]:
    """Owe these profiles a discovery: from here on their agent builds wait for it, and start it if
    nothing has. Before anything can run a turn for them."""
    return mcp_startup.queue_boot_mcp_discovery({
        hermes_home_key(home): mcp_startup.BootDiscovery(partial(_discover, name, home), home)
        for name, home in profile_homes
    })


def _discover_gateway_mcp_tools(
    config: Any, profile_homes: Optional[Iterable[tuple[str, Path]]] = None,
) -> Coroutine[Any, Any, None]:
    """Queue *profile_homes* (default: every profile *config* serves) and return the coroutine that runs
    their discoveries. Cancelled at shutdown: profiles that have not started never do, and the MCP
    teardown ends the ones still connecting."""
    from gateway.run import _multiplex_profile_homes
    if profile_homes is None and not getattr(config, "multiplex_profiles", False):
        return _run_queued(queue_mcp_discovery([("default", None)]))
    served = _multiplex_profile_homes(config) if profile_homes is None else profile_homes
    return _run_queued(queue_mcp_discovery([(name, Path(home)) for name, home in served]))


def start_mcp_discovery(runner: Any, profile_homes: Optional[Iterable[tuple[str, Path]]] = None) -> None:
    """``_discover_gateway_mcp_tools`` in a task the runner's stop cancels."""
    from gateway.run_adapters import GatewayAdapterLifecycleMixin
    GatewayAdapterLifecycleMixin._retain_background_task(runner, asyncio.create_task(
        _discover_gateway_mcp_tools(runner.config, profile_homes), name="gateway-mcp-discovery"))
