"""``hermes gateway restart`` for a gateway whose supervisor Hermes did not install.

A custom launchd agent / systemd unit / any KeepAlive-style manager running ``gateway run
--external-supervisor`` owns the respawn. The manual fallback in ``_cmd_restart`` (SIGTERM, then a
foreground ``run_gateway`` inside the restart CLI) stamps the CLI's own PID as the gateway, so every
supervisor respawn refuses with "Gateway already running (PID <restart>)" and the gateway stays
down until the restart process is killed (#110637). The gateway must instead exit back to its
supervisor (SIGUSR1 drain), and success is a fresh supervised PID — never the bare exit.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from agent.deadline import poll_until

# A custom KeepAlive supervisor keeps its own respawn interval (launchd's is ~once per 10s,
# per LAUNCHD_SUPERVISION_VERIFY_TIMEOUT); 15s matches _wait_for_launchd_service_pid's budget.
SUPERVISED_REPLACEMENT_VERIFY_TIMEOUT = 15.0


def gateway_declares_external_supervisor(pid: int, home: Path | None = None) -> bool:
    """True when the running gateway ``pid`` was launched for an external supervisor.

    The supervisor is SELF-declared by the gateway from its launch context: the control socket
    ``identify`` answer (any launch supervisor other than ``"manual"`` — a custom systemd unit or
    launchd agent sets INVOCATION_ID / the XPC name, so the gateway answers ``systemd``/``launchd``
    even though ``_installed_service_kind_for`` saw no canonical unit, and the same supervisor owns
    the respawn), OR the ``--external-supervisor`` argv marker read live (same marker
    ``_prepare_profile_gateway_update_restart`` trusts), else the argv the gateway stamped into
    ``gateway_state.json`` when psutil cannot read the live command line.
    """
    if not pid or pid <= 1:
        return False
    from gateway.control_socket import identify_gateway, launch_supervisor
    from gateway.status import _get_process_hermes_home, read_runtime_status
    from hermes_cli.gateway import _capture_gateway_argv

    home = home or _get_process_hermes_home()
    identity = identify_gateway(home) or {}
    # Not ``identity["supervisor"]``: the runtime protocol reports a manual gateway as "none".
    if identity.get("pid") == pid and launch_supervisor(identity) not in (None, "manual"):
        return True
    argv = _capture_gateway_argv(pid)
    if argv is None:
        record = read_runtime_status(home / "gateway_state.json") or {}
        argv = record.get("argv") if record.get("pid") == pid else None
    return bool(argv) and "--external-supervisor" in argv


def _wait_for_supervised_gateway_replacement(
    old_pid: int, timeout: float | None = None, *, poll_interval: float = 0.5
) -> int | None:
    """Poll the pidfile until the supervisor's replacement gateway registers a fresh PID.

    A graceful SIGUSR1 exit only proves the old process left — an unloaded, broken, or
    stopped-retrying supervisor leaves the gateway down. Custom-supervisor counterpart of
    ``_wait_for_launchd_service_pid``: the label is invisible to launchctl queries, so identity
    comes from ``get_running_pid``'s lock+PID liveness verification and freshness from ``!= old_pid``.
    Returns the fresh PID, or None once ``timeout`` passes.
    """
    from gateway.status import get_running_pid

    if timeout is None:
        timeout = SUPERVISED_REPLACEMENT_VERIFY_TIMEOUT
    def _fresh_pid() -> int | None:
        pid = get_running_pid()
        return pid if pid is not None and pid > 0 and pid != old_pid else None

    return poll_until(_fresh_pid, max(timeout, 0.5), poll_interval)


def restart_externally_supervised_gateway(supervised_pid: int) -> None:
    """Hand ``supervised_pid`` back to its supervisor (SIGUSR1 drain) and report the fresh PID.

    Never falls through to SIGTERM + foreground run on either failure branch: that would
    SIGTERM a KeepAlive-armed process and stamp this CLI's PID, recreating the competing-owner
    wedge (#110637). A broken/unloaded supervisor surfaces as exit 1, not a success printed over
    a dead gateway (the contract ``launchd_restart`` enforces via ``_wait_for_launchd_service_pid``).
    """
    from hermes_cli.gateway import _get_restart_exit_wait_budget, _graceful_restart_via_sigusr1, _print_lines

    from gateway.status import get_process_start_time
    wait_budget = _get_restart_exit_wait_budget()
    born = get_process_start_time(supervised_pid)  # the identity signalled
    print(f"→ Restarting externally-supervised gateway (PID {supervised_pid}) — "
          f"draining in-flight runs (up to {wait_budget:.0f}s)...")
    if _graceful_restart_via_sigusr1(supervised_pid, wait_budget):
        replacement_pid = _wait_for_supervised_gateway_replacement(supervised_pid)
        if replacement_pid is not None:
            print()
            print(f"✓ Gateway relaunched by its supervisor (PID {replacement_pid})")
            return
        print("⚠ Supervisor did not relaunch the gateway after its graceful exit")
    else:
        from hermes_cli.update_cmd_drain_report import leave_restart_pending
        if leave_restart_pending(supervised_pid, f"Gateway PID {supervised_pid}", start_time=born):
            return  # still working: its supervisor relaunches it once it is idle
        print(f"⚠ Gateway did not exit within {wait_budget:.0f}s of SIGUSR1 (or the signal could not be sent)")
    _print_lines(
        "",
        "✗ Not stopping or foreground-running a supervisor-owned gateway.",
        "  Check the supervisor (it may be unloaded, wedged, or stopped retrying),",
        "  then rerun once it is healthy: hermes gateway restart",
    )
    sys.exit(1)


# First release whose gateway answers SIGUSR1 by waiting until idle. Older ones interrupt background
# delegations at once and running turns after 30 minutes.
_IDLE_RESTART_SINCE = (0, 23, 2)


def _waits_until_idle(identity: dict) -> bool:
    """Whether the running gateway's own release is known to finish its live work before a SIGUSR1 restart."""
    from hermes_cli.plugins_manifest import _version_tuple

    version = _version_tuple(identity.get("code_version") or "")
    return version is not None and version >= _IDLE_RESTART_SINCE


def _relaunch_is_armed(pid: int, home: Path) -> bool:
    """Whether something starts the gateway of ``home`` again once ``pid`` exits: the supervisor it declares,
    else the updater's detached watcher, armed here (or by the earlier request the gateway still holds)."""
    from gateway.control_socket import identify_gateway, launch_supervisor
    from gateway.status import read_runtime_status
    from hermes_cli.gateway import _capture_gateway_argv, _prepare_profile_gateway_update_restart
    from hermes_constants import profile_name_for_home

    if (launch_supervisor(identify_gateway(home) or {}) in {"systemd", "launchd", "external"}
            or "--external-supervisor" in (_capture_gateway_argv(pid) or ())):
        return True
    record = read_runtime_status(home / "gateway_state.json") or {}
    if record.get("pid") == pid and record.get("restart_requested"):
        return True
    profile = profile_name_for_home(home)
    return profile is not None and _prepare_profile_gateway_update_restart(profile, pid) is not None


def request_restart_once_idle(home: Path) -> bool:
    """Ask the busy gateway of ``home`` to finish its work, then restart. True once it holds the request.

    SIGUSR1 is that request (``gateway/restart_when_idle.py``). Gateways since v0.23.2 understand it, so
    one that outlived an update can be asked too. It keeps serving and exits at its first idle moment.
    The relaunch is armed before the signal, because a gateway that just went idle exits at once.
    False leaves the gateway as it was: an older or unknown release would cut its work off, Windows has
    no such signal, a wedged loop never handles it, and under s6 the slot's own restart applies."""
    from gateway.control_socket import identify_gateway
    from hermes_cli.gateway import GATEWAY_LOOP_WEDGED, probe_gateway_loop_liveness
    from hermes_cli.service_manager import detect_service_manager

    identity = identify_gateway(home) or {}
    pid = identity.get("pid")
    if not hasattr(signal, "SIGUSR1") or not isinstance(pid, int) or pid <= 1 or not _waits_until_idle(identity):
        return False
    if (detect_service_manager() == "s6" or probe_gateway_loop_liveness(pid, home=home) == GATEWAY_LOOP_WEDGED
            or not _relaunch_is_armed(pid, home)):
        return False
    try:
        os.kill(pid, signal.SIGUSR1)  # windows-footgun: ok — POSIX signal, guarded by hasattr(signal, 'SIGUSR1') above
    except OSError:
        return False
    print(f"✓ Gateway (PID {pid}) finishes its live work, then restarts")
    return True


def refuse_restart_of_service_managed_gateway(pid: int | None) -> None:
    """Refuse the manual restart fallback when systemd owns the gateway under ANY unit name.

    Canonical-unit checks miss pre-convention installs (``hermes.service``), so the fallback's
    stop + in-process ``run_gateway`` SIGKILLed a live service-managed gateway and spawned an
    unsupervised orphan in the caller's cgroup while the unit flapped against the stolen lock
    (#126474). Reuses the dashboard's MainPID-verified lookup: a bare ``.service`` cgroup alone
    (the caller itself started under some unit) never proves ownership.
    """
    if not pid or pid <= 1:
        return
    from hermes_cli import main_dashboard as _dash

    owner = _dash._systemd_owner_for_pid(pid)
    if owner is None:
        return
    unit, scope = owner
    cmds = _dash._systemd_restart_commands(unit, scope)
    from hermes_cli.gateway import _print_lines
    _print_lines(
        "",
        f"✗ Gateway (PID {pid}) is managed by systemd unit {unit}.",
        "  `hermes gateway restart` cannot restart it from here: the fallback would",
        "  kill a live gateway and spawn an unsupervised replacement in this shell's",
        "  cgroup while the unit keeps failing against the stolen lock.",
        "  Restart it through its unit instead:",
        *(f"    {c}" for c in cmds),
        "  (Pre-convention `hermes.service` installs: `hermes gateway migrate-legacy`",
        "  removes the legacy unit so the canonical one can own the gateway.)",
    )
    sys.exit(1)


def start_restart_replacement(args, *, force: bool) -> None:
    """Start the manual fallback's replacement once the old owner is gone.

    ``--detach`` (Desktop's bounded, piped client; the updater's recovery call) starts it the way
    ``gateway ensure`` starts an absent owner. In the foreground that caller became the long-lived
    gateway it only meant to restart: a child its own timeout killed, holding the app's quit open.
    """
    from hermes_cli import gateway as gw
    if getattr(args, "detach", False):
        from hermes_cli.gateway_runtime_start import start_detached_replacement
        sys.exit(start_detached_replacement(gw.get_hermes_home(), force=force))
    gw.run_gateway(verbose=0, force=force)
