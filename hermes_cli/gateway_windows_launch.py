"""The ONE way an explicit Windows gateway start launches this profile's gateway (#173403).

``start``, ``restart``, ``install --start-now`` and the post-update cold start all land here. With an
enabled Scheduled Task the task is run (``schtasks /Run``): its console-less launcher waits on the
gateway and returns its exit code, so Task Scheduler's RestartOnFailure supervises it. Without one
(Startup-folder fallback, unmanaged install, disabled task) the console-less ``_spawn_detached()`` is
used. A refused ``/Run``, or a task that brings no gateway up (session 0 with nobody signed in), falls
back to the direct spawn rather than leaving the gateway down.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

logger = logging.getLogger(__name__)

# /Run returns once the task is queued; wscript + python then need to boot, so allow more than a spawn's poll.
_TASK_RUN_READY_TIMEOUT_S = 15.0
VIA_TASK = "Scheduled Task"
VIA_SPAWN = "direct spawn"


class GatewayLaunch(NamedTuple):
    """``ready_pids``: the verified (stable) gateway PIDs, empty when nothing came up. ``pid``: the
    direct spawn's PID (None via the task)."""
    via: str
    pid: int | None
    ready_pids: list[int]


def _w():
    from hermes_cli import gateway_windows  # facade binding is the seam for tests

    return gateway_windows


def _task_launch_usable() -> bool:
    """The task is registered and not disabled. A disabled task means "don't run" (#169146); an
    unreadable state fails open (a refused ``/Run`` then falls back to the direct spawn)."""
    w = _w()
    return w.is_task_registered() and w.is_task_enabled() is not False


def _run_gateway_task() -> list[int]:
    """``schtasks /Run`` the task and wait for a stable gateway; ``[]`` when refused or nothing came up."""
    w = _w()
    task_name = w.get_task_name()
    code, out, err = w._exec_schtasks(["/Run", "/TN", task_name])
    if code != 0:
        logger.warning("schtasks /Run %s failed (code %s): %s", task_name, code, (err or out).strip())
        return []
    return w._wait_for_gateway_ready(timeout_s=_TASK_RUN_READY_TIMEOUT_S)


def launch_gateway() -> GatewayLaunch:
    """Launch the gateway and wait until it is stable (see the module docstring). A gateway that
    appeared while the task was failing is reported, never doubled with a second spawn."""
    w = _w()
    if _task_launch_usable():
        pids = _run_gateway_task() or w._live_gateway_pids()
        if pids:
            return GatewayLaunch(VIA_TASK, None, pids)
        print("⚠ The Scheduled Task did not bring the gateway up; starting it directly instead.")
    pid = w._spawn_detached()
    return GatewayLaunch(VIA_SPAWN, pid, w._wait_for_gateway_ready())


def launch_and_report_gateway() -> None:
    """``launch_gateway`` plus the ✓/✗ line and start attestation every CLI start prints."""
    launch = launch_gateway()
    _w()._report_gateway_start(launch.via, launch.ready_pids)
