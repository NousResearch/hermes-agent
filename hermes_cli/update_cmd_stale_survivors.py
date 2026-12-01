"""Post-update escalation for gateways the fleet matrix proved stale.

``_verify_fleet_after_update`` compares every live gateway's stamped ``code_sha`` against the
fresh checkout. A ``stale`` row once only failed the update (exit 1) and left the process
running pre-update modules: its cron ticker then yields every tick to the "fresh gateway" it
assumes exists, and nothing ever restarts it (#117275). A proven-stale survivor is now handed to
the same drain-first ``request_restart`` path (SIGUSR1) the restart phase uses — a supervised
gateway respawns on the new code, a bare ``gateway run`` stops and is listed for a manual restart.

Before the drain, a non-root update checks its own home's system unit: when the installed
``ExecStart`` differs from the command this install generates, restarting it (sudo, or a SIGUSR1
drain plus ``Restart=always``) can boot the previous interpreter against the new dependency
environment while the update reports success (#151375). This update cannot rewrite /etc, so the
restart phase leaves that unit running, reports it with the root command that refreshes it, and
this escalation does not signal it. Drift outside ``ExecStart``, a unit the check cannot read and
a unit the commit-point pause already restarted restart as before.
"""

from __future__ import annotations

import logging
import os
import shlex

logger = logging.getLogger(__name__)


def _expected_exec_start(unit_path) -> list[str]:
    from hermes_cli.gateway import _read_systemd_user_from_unit, generate_systemd_unit
    from hermes_cli.update_fleet_scope import systemd_exec_start_argv

    return systemd_exec_start_argv(
        generate_systemd_unit(system=True, run_as_user=_read_systemd_user_from_unit(unit_path)))


def stale_system_unit_home(svc_name: str, scope: str) -> str | None:
    """The home to pin in the root repair when *svc_name* is this home's system unit and its
    installed ``ExecStart`` differs from the generated one; None otherwise, including past the
    commit point (the generator would load the new tree's plugins into this process) and when the
    comparison fails (logged; the unit then restarts as before). ``os.environ`` is left as found."""
    if scope != "system":
        return None
    launch_home = os.environ.get("HERMES_HOME")
    try:
        return _stale_own_system_unit_home(svc_name)
    except Exception:  # advisory: one unreadable unit must not abort the rest of the fleet restart
        logger.warning("Could not compare %s with the generated unit; restarting it as before",
                       svc_name, exc_info=True)
        return None
    finally:
        if launch_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = launch_home


def _stale_own_system_unit_home(svc_name: str) -> str | None:
    from hermes_cli.gateway import get_service_name, get_systemd_unit_path, systemd_unit_is_current
    from hermes_cli.update_cmd_commit import past_commit_point
    from hermes_cli.update_fleet_scope import _definition_command

    if svc_name != get_service_name() or past_commit_point():
        return None
    unit_path = get_systemd_unit_path(system=True)
    if not unit_path.exists():
        return None
    installed = _definition_command(unit_path)
    # The unit file has no ExecStart line: nothing to compare.
    if not installed or systemd_unit_is_current(system=True):
        return None
    # systemd_unit_is_current adopted the unit's HERMES_HOME, if it pins one.
    unit_home = os.environ.get("HERMES_HOME", "")
    return unit_home if installed != _expected_exec_start(unit_path) else None


def warn_stale_system_unit_left_running(svc_name: str, unit_home: str) -> None:
    # sudo resets HERMES_HOME, and the home names the unit (hashed service names), so pin it.
    home_arg = f"env HERMES_HOME={shlex.quote(unit_home)} " if unit_home else ""
    print(
        f"  ⚠ {svc_name} launches a different command than this Hermes install generates, and this\n"
        f"    non-root update cannot rewrite /etc/systemd/system. Restarting it could boot the previous\n"
        f"    interpreter against the new dependencies, so this update did not restart it.\n"
        f"    Refresh and restart it as root:\n"
        f"      sudo {home_arg}hermes gateway restart --system"
    )


def _left_running_pids(restart) -> set[int] | None:
    """MainPIDs of the units left running, re-read in case systemd respawned one; None when one
    cannot be read."""
    from hermes_cli.update_cmd_fleet import _unit_main_pid

    pids: set[int] = set()
    for unit, recorded in restart.left_running_units.items():
        pid = _unit_main_pid(["systemctl"], unit) or recorded
        if pid <= 0:
            return None
        pids.add(pid)
    return pids


def stale_fleet_survivor_pids(fleet: list, already_signalled: set) -> list[int]:
    """Live PIDs the fleet matrix stamped ``stale`` that the restart phase never touched."""
    pids: list[int] = []
    for row in fleet or []:
        pid = row.get("pid") if isinstance(row, dict) else None
        if row.get("state") == "stale" and isinstance(pid, int) and pid > 0 and pid not in already_signalled:
            pids.append(pid)
    return pids


def signal_stale_fleet_survivors(fleet: list, restart, drain_budget: float) -> list[int]:
    """Drain-first restart every proven-stale gateway except the units the restart phase left
    running on purpose; returns the PIDs signalled.

    Bookkeeping lands in ``restart.killed_pids`` so the receipt and the survivor sweep see them.
    Never raises: verification must still finalize the receipt (with an owed restart).
    """
    from hermes_cli.update_cmd_fleet import _drain_or_signal_gateway_for_update, _restart_left_pending, _signalled_identity

    pids = stale_fleet_survivor_pids(fleet, set(restart.killed_pids))
    if not pids:
        return []
    left_running = _left_running_pids(restart)
    if left_running is None:
        # Any stale row may be that unit's gateway, and a drain respawns its old ExecStart.
        print("  ⚠ Not restarting stale gateways: the MainPID of a unit left on its old command could not be read.\n"
              "    Restart them once that unit is refreshed (root command above).")
        return []
    pids = [pid for pid in pids if pid not in left_running]
    if not pids:
        return []
    try:
        from hermes_cli.gateway import _get_service_pids
        service_pids = set(_get_service_pids(all_profiles=True))
    except Exception:
        service_pids = set()
    labels = {row.get("pid"): str(row.get("profile") or "gateway") for row in fleet if isinstance(row, dict)}
    print()
    print(f"  ⚠ {len(pids)} gateway process(es) still run the pre-update code — requesting a restart")
    signalled: list[int] = []
    manual: list[int] = []
    for pid in pids:
        label = f"{labels.get(pid, 'gateway')} (PID {pid})"
        try:
            born = _signalled_identity(pid)
            if _drain_or_signal_gateway_for_update(pid, drain_budget, label):
                signalled.append(pid)
                restart.killed_pids.add(pid)
                if pid not in service_pids:
                    manual.append(pid)
            else:
                # Still running live work past the wait: it restarts itself once idle; never stopped.
                _restart_left_pending(pid, label, None, born, supervised=pid in service_pids)
        except Exception as exc:
            logger.warning("Could not signal stale gateway PID %s: %s", pid, exc)
            print(f"  ⚠ {label}: could not be signalled ({exc}) — restart it by hand")
    if manual:
        # No successor: the receipt's gateway_restart follow-up names them and the fleet
        # obligation stays armed, so the stop is never silent (codemap §6 V7).
        stopped = getattr(restart, "stopped_unmapped_pids", None)
        if isinstance(stopped, set):
            stopped.update(manual)
        print(f"  → Stopped {len(manual)} manual gateway process(es) that had no supervisor to respawn them")
        print("    Restart manually: hermes gateway run")
        if len(manual) > 1:
            print("    (or: hermes -p <profile> gateway run  for each profile)")
    return signalled
