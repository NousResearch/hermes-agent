"""Restart, when idle, a gateway whose Windows app package was deleted under it.

The Store and App Installer update Hermes by registering a new package and deleting the old folder.
A gateway that keeps running from the deleted one fails every later lazy import, so no turn finishes,
until somebody restarts it (#168592). ``/restart`` already knows how to relaunch from the installed
sibling package (``gateway.restart_launch``); this watcher asks for that same restart once the
folder is confirmed gone. Like ``/restart`` it waits for idle, and it stops nothing unless a runnable
newer package is on disk. Everything it needs is imported at arm time: the files are gone later.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import sys
from typing import Callable, Optional

from gateway.restart import is_gateway_supervisor_process
from gateway.restart_launch import plan_detached_restart
from hermes_cli._startup_fast import project_root_str
from hermes_cli.gateway_owner_install import install_gone
from hermes_platform.resolver.windows_package import package_full_name

logger = logging.getLogger("gateway.run")

POLL_S = 30.0
_CONFIRMATIONS = 2


def _can_relaunch() -> bool:
    from gateway.run import _resolve_hermes_bin

    return plan_detached_restart(_resolve_hermes_bin(), windows=sys.platform == "win32") is not None


async def package_gone_watcher(runner, root: Path, *, poll_s: float = POLL_S,
                               can_relaunch: Callable[[], bool] = _can_relaunch,
                               max_polls: Optional[int] = None) -> None:
    """Request one restart-when-idle after ``_CONFIRMATIONS`` consecutive reads. ``max_polls`` bounds tests.
    A restart that could not launch its helper clears the request, and the next poll asks again. A
    supervisor that restarts this process gets the restart, as with ``/restart``: no second copy."""
    via_service = is_gateway_supervisor_process()
    seen = polls = 0
    while getattr(runner, "_running", False) and (max_polls is None or polls < max_polls):
        polls += 1
        seen = seen + 1 if await asyncio.to_thread(install_gone, root) else 0
        if (seen >= _CONFIRMATIONS and not runner._draining and not runner._restart_requested
                and await asyncio.to_thread(can_relaunch)):
            logger.error("The app package this gateway runs from was deleted by an update; restarting from "
                         "the installed version once idle")
            runner.request_restart(detached=not via_service, via_service=via_service)
        await asyncio.sleep(poll_s)


def arm_package_gone_watcher(runner) -> bool:
    """Start the watcher when this gateway runs from an app package. Returns whether it armed."""
    root = Path(project_root_str())
    if package_full_name(str(root), os.environ) is None:
        return False
    runner._spawn_supervised(lambda: package_gone_watcher(runner, root), "package_gone_watcher")
    return True
