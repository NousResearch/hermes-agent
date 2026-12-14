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
restart phase leaves that unit running and reports it with the root command that refreshes it,
and this escalation skips the gateways in that unit's cgroup. Drift outside ``ExecStart`` and a
unit the check cannot read restart as before; a unit the commit-point pause already restarted
never reaches the check.
"""

from __future__ import annotations

import logging
import os
import shlex

logger = logging.getLogger(__name__)


def _expected_exec_start(unit_path) -> list[str]:
    from hermes_cli.gateway import generate_systemd_unit
    from hermes_cli.gateway_systemd_unit_text import installed_unit_account
    from hermes_cli.update_fleet_scope import systemd_exec_start_argv

    if (account := installed_unit_account(unit_path)) is None:
        raise ValueError(f"{unit_path}: its [Service] User= could not be read")
    return systemd_exec_start_argv(generate_systemd_unit(system=True, run_as_user=account))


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
    # No ExecStart command in the unit file: nothing to compare.
    if not installed or systemd_unit_is_current(system=True):
        return None
    # systemd_unit_is_current adopted the unit's HERMES_HOME, if it pins one.
    unit_home = os.environ.get("HERMES_HOME", "")
    return unit_home if installed != _expected_exec_start(unit_path) else None


def warn_stale_system_unit_left_running(svc_name: str, unit_home: str) -> None:
    # sudo normally drops HERMES_HOME, and the home names the unit (hashed service names): pin it.
    home_arg = f"env HERMES_HOME={shlex.quote(unit_home)} " if unit_home else ""
    print(
        f"  ⚠ {svc_name} launches a different command than this Hermes install generates, and this\n"
        f"    non-root update cannot rewrite /etc/systemd/system. Restarting it could boot the previous\n"
        f"    interpreter against the new dependencies, so this update did not restart it.\n"
        f"    Refresh and restart it as root:\n"
        f"      sudo {home_arg}hermes gateway restart --system"
    )


def _in_left_running_unit(pid: int, units) -> bool:
    """Whether *pid* runs in the cgroup of a system unit left on its old command. The cgroup, not
    a MainPID, so a respawn cannot hide it; an unreadable cgroup counts as inside."""
    if not units:
        return False
    from hermes_cli.update_cmd_posix_pause import _pid_cgroup

    cgroup = _pid_cgroup(pid)
    if cgroup is None:
        return True
    return "/user@" not in cgroup and any(f"{unit}.service" in cgroup.split("/") for unit in units)


def stale_fleet_survivor_pids(fleet: list, already_signalled: set) -> list[int]:
    """Live PIDs the fleet matrix stamped ``stale`` that the restart phase never touched."""
    pids: list[int] = []
    seen: set[int] = set(already_signalled)
    for row in fleet or []:
        pid = row.get("pid") if isinstance(row, dict) else None
        if row.get("state") == "stale" and isinstance(pid, int) and pid > 0 and pid not in seen:
            seen.add(pid)
            pids.append(pid)
    return pids


def _has_identified_profile(profile: object) -> bool:
    return isinstance(profile, str) and bool(profile.strip()) and profile != "unknown"


def _profile_home_for_name(profile: object):
    if not _has_identified_profile(profile):
        return None
    target = str(profile).strip()
    try:
        from hermes_cli.update_receipt import _profile_homes
        for name, home in _profile_homes():
            if name == target:
                return home
    except (OSError, ValueError, RuntimeError):
        logger.debug("Could not resolve profile home for %r", target, exc_info=True)
    return None


def _is_supervised_stale_gateway(pid: int, service_pids: set[int], *, profile: object = None) -> bool:
    """True when *pid* is owned by a service manager or external supervisor that will respawn it.

    On macOS launchd runs ``osascript -> stderr_timestamp -> gateway run``, so ``launchctl`` reports
    the wrapper PID rather than the Python gateway PID; ``pid_in_service_tree`` catches the
    wrapped child (same idiom as ``main_dashboard._launchd_job_owning_backend``, #116503), and
    ``gateway_declares_external_supervisor`` catches custom KeepAlive supervisors (#110637) and
    launchd's ``--external-supervisor`` flag.
    """
    from hermes_cli.gateway_supervised_restart import gateway_declares_external_supervisor, pid_in_service_tree
    from hermes_cli.update_cmd_fleet import _gateway_home_for_pid

    if pid_in_service_tree(pid, service_pids):
        return True
    try:
        home = _profile_home_for_name(profile) or _gateway_home_for_pid(pid)
        return gateway_declares_external_supervisor(pid, home=home)
    except (OSError, ValueError, RuntimeError):
        logger.debug("Could not probe external supervisor for stale gateway PID %s", pid, exc_info=True)
        return False


def signal_stale_fleet_survivors(fleet: list, restart, drain_budget: float) -> list[int]:
    """Drain-first restart every proven-stale gateway, skipping those in a unit the restart phase
    left running on purpose (or whose cgroup cannot be read while such a unit exists); returns the
    PIDs signalled.

    Bookkeeping lands in ``restart.killed_pids`` so the receipt and the survivor sweep see them.
    Never raises: verification must still finalize the receipt (with an owed restart).
    """
    from hermes_cli.update_cmd_fleet import _drain_or_signal_gateway_for_update, _restart_left_pending, _signalled_identity
    from hermes_cli.update_cmd_posix_pause import is_isolated_kept_live

    left_running = restart.left_running_units
    self_pending = getattr(restart, "self_restart_pending_pids", None)
    already_handled = set(restart.killed_pids) | (set(self_pending) if isinstance(self_pending, set) else set())
    pids = [pid for pid in stale_fleet_survivor_pids(fleet, already_handled)
            if not _in_left_running_unit(pid, left_running) and not is_isolated_kept_live(pid)]
    if not pids:
        return []
    try:
        from hermes_cli.gateway import _get_service_pids
        service_pids = set(_get_service_pids(all_profiles=True))
    except Exception:
        service_pids = set()
    profile_by_pid: dict[int, object] = {}
    for row in fleet:
        if not isinstance(row, dict):
            continue
        row_pid = row.get("pid")
        if not (isinstance(row_pid, int) and row_pid > 0):
            continue
        # Multiplexed gateways can emit multiple rows per PID: prefer an identified profile.
        if row_pid not in profile_by_pid or (
            not _has_identified_profile(profile_by_pid[row_pid]) and _has_identified_profile(row.get("profile"))
        ):
            profile_by_pid[row_pid] = row.get("profile")
    labels = {pid: str(profile or "gateway") for pid, profile in profile_by_pid.items()}
    print()
    print(f"  ⚠ {len(pids)} gateway process(es) still run the pre-update code — requesting a restart")
    signalled: list[int] = []
    manual: list[int] = []
    mapped_manual: dict[int, str] = {}
    unmapped_manual: list[int] = []
    for pid in pids:
        profile = profile_by_pid.get(pid)
        label = f"{labels.get(pid, 'gateway')} (PID {pid})"
        supervised = _is_supervised_stale_gateway(pid, service_pids, profile=profile)
        try:
            born = _signalled_identity(pid)
            if _drain_or_signal_gateway_for_update(
                pid, drain_budget, label, self_restart_pending=self_pending,
            ):
                signalled.append(pid)
                if isinstance(self_pending, set) and pid in self_pending:
                    # Ancestor gateway draining itself asynchronously (#100179/#119597): still live
                    # until this updater exits, so never count it as a stopped manual process.
                    continue
                restart.killed_pids.add(pid)
                if not supervised:
                    manual.append(pid)
                    if _has_identified_profile(profile):
                        mapped_manual[pid] = str(profile).strip()
                    else:
                        unmapped_manual.append(pid)
            else:
                # Still running live work past the wait: it restarts itself once idle; never stopped.
                _restart_left_pending(pid, label, self_pending, born, supervised=supervised)
        except Exception as exc:
            logger.warning("Could not signal stale gateway PID %s: %s", pid, exc)
            print(f"  ⚠ {label}: could not be signalled ({exc}) — restart it by hand")
    if manual:
        # No successor: profile-mapped stops stay named by profile (never duplicated as unmapped,
        # which deadlocks single-profile hosts); only profile-less stops join stopped_unmapped_pids.
        stopped_mapped = getattr(restart, "stopped_mapped_gateways", None)
        if isinstance(stopped_mapped, dict) and mapped_manual:
            stopped_mapped.update(mapped_manual)
        stopped = getattr(restart, "stopped_unmapped_pids", None)
        if isinstance(stopped, set) and unmapped_manual:
            stopped.update(unmapped_manual)
        print(f"  → Stopped {len(manual)} manual gateway process(es) that had no supervisor to respawn them")
        print("    Restart manually: hermes gateway run")
        if len(manual) > 1:
            print("    (or: hermes -p <profile> gateway run  for each profile)")
    return signalled
