"""Restart an s6-supervised gateway, when idle, that pins a superseded dependency generation.

A gateway leases the dependency generation it boots on and, after an in-process adoption, the one it
adopted too (``pm.environments_adopt``). The container's gateway slots run for the life of the
container, so every later rebuild (a plugin install, a lazy extra) leaves this process pinning a
generation the install no longer selects, and the collector can never reclaim it (#137116). The
auto-started gateway already retires after a lazy install it cannot load (``gateway.run_idle_exit``);
a supervised one never did.

This watcher runs only in an s6 gateway slot (``HERMES_S6_SUPERVISED_CHILD``, set by
``S6ServiceManager._render_run_script``), whose finish script restarts any exit except 0 and 78. Once
the pin is confirmed on two consecutive polls (never while an update or a publication owns the
install), it waits for a moment when nothing is live: no open WebSocket of any kind (session,
terminal, console; native, browser, Webapp, mobile or worker, counted from the moment it reaches
``gateway.run_api``, so a terminal request still resolving its command counts) or attaching
client, no chat or host
terminal in the dashboard it mounts (even one retained after its socket closed), no agent,
API, cron or managed-worker turn, no background delegation, process or queued notice, no pending
approval, admission or hosted-room task, no profile mid-start, no handoff, heartbeat or loop. Then it
closes admission and stops with the service-restart code (75), so s6 boots the gateway again on the
selected generation. Messaging adapters do not hold it: the restarted gateway reconnects them, as a
``hermes gateway restart`` does. Every probe that cannot answer keeps the gateway up.

systemd and launchd gateways are not armed yet: their restart policies differ per install kind.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Callable, Optional

from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE
from gateway.restart_when_idle import background_units
from gateway.run_idle_exit import _attaching, _ledger_busy, _profile_start_busy, _served_homes, _store_gates_busy
from gateway.runtime_downgrade_exit import _stop_or_exit
from gateway.run_watchers_idle import any_buffered_input
from hermes_cli._startup_fast import project_root_str
from pm.generation_retirement import superseded_reason

logger = logging.getLogger("gateway.run")

POLL_S = 30.0
_CONFIRMATIONS = 2
_TRUTHY = ("1", "true", "yes", "on")


def _cron_running() -> Optional[str]:
    from cron.scheduler import get_running_job_ids
    return "cron job running" if get_running_job_ids() else None


def _dashboard_mount_busy() -> Optional[str]:
    """Work in the dashboard this gateway mounts (``gateway.run_api``): admitted console commands, RPCs
    and terminal starts, and every chat or Webapp host terminal it keeps, including one retained for
    a reattach after its socket closed. Read from ``sys.modules``: a gateway that never mounted the
    dashboard has none, and importing it here would load the whole dashboard."""
    retirement = sys.modules.get("hermes_cli.backend_retirement")
    if retirement is not None and retirement.retirement.active_count():
        return "dashboard work admitted"
    chat = sys.modules.get("hermes_cli.web_server_chat")
    if chat is not None and chat.PTY_REGISTRY.open_count():
        return "chat terminal open"
    web = sys.modules.get("hermes_cli.web_server")
    registries = getattr(web.app.state, "_host_terminal_registries", ()) if web is not None else ()
    if any(registry.open_count() for registry in list(registries)):
        return "host terminal open"
    mcp = sys.modules.get("hermes_cli.web_server_mcp")
    if mcp is not None and mcp.pending_oauth_flow_count():
        return "MCP sign-in in progress"
    return None


def _approval_pending() -> Optional[str]:
    from tools.approval import pending_gateway_approval_count
    return "approval pending" if pending_gateway_approval_count() else None


def restart_blocker(runner) -> Optional[str]:
    """What still needs this process, or None when a restart interrupts nothing. Fails closed."""
    try:
        if sockets := getattr(runner, "_live_websockets", 0):
            return f"{sockets} WebSocket(s) open"
        if clients := getattr(runner, "_idle_exit_clients", 0):
            return f"{clients} client(s) attached"
        if _attaching(runner):
            return "client attaching"
        if runner._draining or not runner._running:
            return "already stopping"
        if runner._active_work_count() or runner._active_api_worker_count():
            return "agent work in flight"
        if any_buffered_input(runner):
            return "message waiting for a turn"
        if background_units(runner) or runner._scale_to_zero_has_live_background_work():
            return "background work in flight"
        return (_dashboard_mount_busy() or _approval_pending() or _cron_running() or _ledger_busy(runner)
                or _profile_start_busy(runner) or _store_gates_busy(_served_homes(runner)))
    except Exception as exc:  # health: allow BLE001 -- any unreadable probe keeps the gateway up
        logger.debug("dependency-generation restart probe failed; staying up", exc_info=True)
        return f"probe failed ({type(exc).__name__})"


def _begin_restart(runner, reason: str) -> None:
    """Withdraw admission synchronously (no await since the last blocker check), then stop for a restart."""
    runner._draining = True
    runner.session_runtime_descriptor.update(state="draining", capabilities=[])
    runner._exit_reason = reason
    runner._exit_code = GATEWAY_SERVICE_RESTART_EXIT_CODE
    logger.warning("Restarting: %s", reason)
    # Detached, strongly held: stop() cancels every background task, this watcher included. A stop
    # that raises exits hard (code 1, which s6 also restarts) instead of idling on half-stopped.
    runner._dependency_generation_stop = asyncio.get_running_loop().create_task(_stop_or_exit(runner))


async def dependency_generation_watcher(runner, *, project_root: Optional[Path] = None, poll_s: float = POLL_S,
                                        reason_fn: Callable[[Path], Optional[str]] = superseded_reason,
                                        blocker_fn: Callable[[object], Optional[str]] = restart_blocker,
                                        max_polls: Optional[int] = None) -> None:
    """Stop for a restart once the pin is confirmed and nothing is live. ``max_polls`` bounds tests."""
    root = project_root or Path(project_root_str())
    seen = polls = 0
    waiting_on = None
    while getattr(runner, "_running", False) and not runner._draining and (max_polls is None or polls < max_polls):
        polls += 1
        reason = await asyncio.to_thread(reason_fn, root)
        seen = seen + 1 if reason else 0
        if seen >= _CONFIRMATIONS:
            # Disk-reading ledgers off the loop, then the loop-only facts again right before acting.
            blocker = await asyncio.to_thread(blocker_fn, runner) or blocker_fn(runner)
            # The pin is read again on the loop too: an update or publication that started during
            # the idle check owns the install now, and stopping would race it.
            if blocker is None:
                if reason_fn(root) is not None:
                    _begin_restart(runner, f"Gateway: {reason}")
                    return
                seen = 0
            elif blocker != waiting_on:
                logger.info("Gateway restart for a new dependency generation waits: %s", blocker)
            waiting_on = blocker
        await asyncio.sleep(poll_s)


def arm_dependency_generation_watcher(runner) -> bool:
    """Start the watcher in an s6 gateway slot only. Returns whether it armed."""
    if os.environ.get("HERMES_S6_SUPERVISED_CHILD", "").strip().lower() not in _TRUTHY:
        return False
    runner._spawn_supervised(lambda: dependency_generation_watcher(runner), "dependency_generation_watcher")
    return True
