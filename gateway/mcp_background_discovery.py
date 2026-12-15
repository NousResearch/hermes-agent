"""Split multiplex MCP discovery so the canonical default profile becomes ready immediately.

Under profile multiplexing, awaiting MCP discovery sequentially across 30+ profiles before
``runner.start()`` blocks the default profile (and session relay) for minutes
(``gateway_starting:deadline``). This module partitions discovery into:
  1. **Canonical ``default`` profile first** — awaited before ``runner.start()`` so the
     default profile becomes ready immediately.
  2. **Secondary profiles in the background** — started after ``runner.start()`` inside a
     concurrency-bounded, shutdown-cancellable task, each under its own ``_profile_runtime_scope``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextvars import copy_context
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_SECONDARY_MCP_CONCURRENCY = 2


def partition_multiplex_profiles(
    profiles: Sequence[tuple[str, Path]],
    *,
    primary_name: Optional[str] = None,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Split *profiles* into ``(primary, secondary)`` with canonical ``default`` always first when present."""
    items = list(profiles)
    if not items:
        return [], []
    # Always prioritize canonical "default" whenever it exists in the multiplex list;
    # only fall back to primary_name (or first entry) when "default" is not in the set.
    has_default = any(name == "default" for name, _ in items)
    wanted = "default" if has_default else ((primary_name or "").strip() or items[0][0])
    primary: list[tuple[str, Path]] = []
    secondary: list[tuple[str, Path]] = []
    for entry in items:
        if entry[0] == wanted and not primary:
            primary.append(entry)
        else:
            secondary.append(entry)
    if not primary:
        primary.append(secondary.pop(0))
    return primary, secondary


async def _discover_one_profile(
    profile_name: str,
    profile_home: Path,
    *,
    report_progress: bool,
    lease_s: float,
    cancel_event: Optional[threading.Event] = None,
) -> bool:
    """Discover MCP tools for one profile. Returns True on clean completion, False on failure/cancel."""
    if cancel_event is not None and cancel_event.is_set():
        return False

    from gateway.run import _profile_runtime_scope
    from hermes_startup_watchdog import report_startup_progress
    from tools.mcp.auth import suppress_interactive_oauth
    from tools.mcp.manager import discover_mcp_tools

    loop = asyncio.get_running_loop()
    if report_progress:
        report_startup_progress(lease_s, phase=f"mcp_discovery:{profile_name}")
    started = time.monotonic()
    logger.info("MCP tool discovery starting for profile '%s'", profile_name)
    try:
        with suppress_interactive_oauth():
            with _profile_runtime_scope(Path(profile_home)):
                if cancel_event is not None and cancel_event.is_set():
                    return False
                await loop.run_in_executor(None, copy_context().run, discover_mcp_tools)
    except asyncio.CancelledError:
        logger.info("MCP tool discovery cancelled for profile '%s' after %.2fs", profile_name, time.monotonic() - started)
        raise
    except Exception:
        logger.warning(
            "MCP tool discovery failed for profile '%s' after %.2fs",
            profile_name,
            time.monotonic() - started,
            exc_info=True,
        )
        return False
    else:
        logger.info("MCP tool discovery finished for profile '%s' in %.2fs", profile_name, time.monotonic() - started)
        return True


async def discover_primary_mcp_tools(
    config: object,
    *,
    primary_name: Optional[str] = None,
) -> list[tuple[str, Path]]:
    """Run startup MCP discovery for the canonical default profile only; return deferred secondaries.

    Single-profile gateways keep the exact unscoped ``discover_mcp_tools()`` call and return ``[]``.
    """
    from gateway.run import _multiplex_profile_homes
    from tools.mcp.auth import suppress_interactive_oauth
    from tools.mcp.manager import discover_mcp_tools
    from tools.mcp.runtime import discovery_pass_lease_seconds

    loop = asyncio.get_running_loop()
    if not getattr(config, "multiplex_profiles", False):
        with suppress_interactive_oauth():
            await loop.run_in_executor(None, copy_context().run, discover_mcp_tools)
        return []

    primary, secondary = partition_multiplex_profiles(
        _multiplex_profile_homes(config),
        primary_name=primary_name,
    )
    lease_s = discovery_pass_lease_seconds()
    for profile_name, profile_home in primary:
        await _discover_one_profile(
            profile_name,
            Path(profile_home),
            report_progress=True,
            lease_s=lease_s,
        )
    if secondary:
        logger.info(
            "Primary profile MCP discovery done; deferring %d secondary profile(s) to background",
            len(secondary),
        )
    return secondary


def start_secondary_mcp_discovery_background(
    runner: Any,
    secondary_profiles: Sequence[tuple[str, Path]],
    *,
    max_concurrency: int = DEFAULT_SECONDARY_MCP_CONCURRENCY,
) -> Optional[asyncio.Task]:
    """Launch background MCP discovery for *secondary_profiles*, tracked on *runner* for shutdown."""
    items = list(secondary_profiles)
    if not items:
        return None

    ready_events: dict[str, asyncio.Event] = getattr(runner, "_profile_mcp_ready", None) or {}
    status_map: dict[str, str] = getattr(runner, "_profile_mcp_status", None) or {}
    for name, _home in items:
        ready_events.setdefault(name, asyncio.Event())
        status_map[name] = "pending"
    runner._profile_mcp_ready = ready_events
    runner._profile_mcp_status = status_map

    cancel_event = threading.Event()
    runner._secondary_mcp_cancel_event = cancel_event
    sem = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def _run_one(profile_name: str, profile_home: Path) -> None:
        try:
            async with sem:
                if cancel_event.is_set() or getattr(runner, "should_exit_cleanly", False):
                    status_map[profile_name] = "cancelled"
                    return
                ok = await _discover_one_profile(
                    profile_name,
                    Path(profile_home),
                    report_progress=False,
                    lease_s=0.0,
                    cancel_event=cancel_event,
                )
                if cancel_event.is_set():
                    status_map[profile_name] = "cancelled"
                    return
                if ok:
                    status_map[profile_name] = "ready"
                    ev = ready_events.get(profile_name)
                    if ev is not None:
                        ev.set()
                else:
                    status_map[profile_name] = "failed"
        except asyncio.CancelledError:
            cancel_event.set()
            status_map[profile_name] = "cancelled"
            raise

    async def _run_all() -> None:
        tasks = [asyncio.create_task(_run_one(name, Path(home)), name=f"mcp-discovery-{name}") for name, home in items]
        try:
            await asyncio.gather(*tasks, return_exceptions=False)
        except asyncio.CancelledError:
            cancel_event.set()
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    task = asyncio.create_task(_run_all(), name="secondary-mcp-discovery")
    runner._secondary_mcp_discovery_task = task
    retain = getattr(runner, "_retain_background_task", None)
    if callable(retain):
        retain(task)
    return task
