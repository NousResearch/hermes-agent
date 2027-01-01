"""Named-profile lifecycle inside the host gateway, never a service-manager action."""
from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from hermes_constants import get_hermes_home, get_default_hermes_root
from hermes_cli import gateway_service_owner, gateway_service_writes
from hermes_cli.profiles import parked_marker_path, profile_is_parked, profile_is_standalone, profiles_to_serve


logger = logging.getLogger(__name__)


def ack_confirmed(answer, key, name):
    return isinstance(answer, dict) and answer.get(key) == name and not answer.get("error")


def ack_failure(answer):
    if isinstance(answer, dict):
        return answer.get("error") or "host operation is still pending"
    return "host control socket did not answer"


#: How long a caller follows a ``pending`` answer: the rescan horizon the not-confirmed messages name.
SETTLE_SECONDS = 30.0


def _settle_pending(request, name: str, *, settle: float):
    """Send ``request`` and follow a ``pending`` answer to the host operation's own outcome.

    The verbs answer within 5 s and keep working after that, so ``pending`` is a slow operation (a
    loaded host took 5.75 s to serve a profile back), not a refused one. A host that says ``follow``
    keeps the operation's result until it is read: each follow-up blocks up to 5 s on the host and
    returns ``served``/``unserved`` once the teardown or adapter setup really finished, or the error
    that ended it (parked during startup). Never the served list: it changes mid-operation. An older
    host (no ``follow``), ``settle`` passing, or a host that stops answering keeps the pending answer,
    which callers report as not confirmed.
    """
    answer = request(name)
    deadline = time.monotonic() + settle
    while (isinstance(answer, dict) and answer.get("pending") and answer.get("follow")
           and not answer.get("error") and time.monotonic() < deadline):
        followed = request(name, follow=True)
        if followed is None:
            break
        answer = followed
    return answer


def serve_profile_hot(host_home, name, *, settle: float = SETTLE_SECONDS):
    """``serve-profile`` for ``name``, with a ``pending`` answer followed to its outcome."""
    from gateway.control_socket import request_serve_profile_hot
    return _settle_pending(lambda n, **kw: request_serve_profile_hot(host_home, n, **kw), name,
                           settle=settle)


def unserve_profile(host_home, name, *, settle: float = SETTLE_SECONDS):
    """``unserve-profile`` for ``name``, with a ``pending`` answer followed to its outcome."""
    from gateway.control_socket import request_unserve_profile
    return _settle_pending(lambda n, **kw: request_unserve_profile(host_home, n, **kw), name,
                           settle=settle)


def _planned_stop_note() -> str:
    """What to do instead of root writing the planned-stop marker into another account's home. The
    reinstall command keeps this unit's home selected after ``sudo`` (``repair_command``) and names the
    account the service runs as, so it does not fall back to ``SUDO_USER``; ``--run-as-user`` takes a
    name, so an account known only by uid (or not known) is left for the operator to supply."""
    from hermes_cli import gateway as gw
    from hermes_cli.gateway_systemd_unit_text import repair_command

    account = gateway_service_writes.write_account_here()
    command = None if not account or account == gateway_service_writes.UNKNOWN_ACCOUNT or account.isdigit() else (
        repair_command(gw.get_systemd_unit_path(system=True), "install", "--system", "--force", "--run-as-user", account))
    hook = (f"`{command}` adds it" if command
            else "reinstalling it with `--system --force --run-as-user <account>` from its home adds it")
    return ("No step needed: the unit's ExecStop= writes it as {account}. A unit without that hook has no safe "
            "manual equivalent; " + hook.replace("{", "{{").replace("}", "}}") + ".")


def mark_planned_stop(pid: int | None = None, *, restart: bool = False) -> None:
    """Best-effort planned-stop marker for ``pid`` (default: the recorded gateway PID)."""
    if gateway_service_writes.skips_write("the planned-stop marker", _planned_stop_note()):
        return
    try:
        from gateway.status import get_running_pid, write_planned_stop_marker
        if pid is None:
            pid = get_running_pid(cleanup_stale=False)
        if pid is not None:
            write_planned_stop_marker(pid, restart=restart)
    except Exception:
        pass


def host_needs_start(owner) -> bool:
    """``start --all`` must still start the full host gateway: none runs, or the one running is the
    dashboard's ``--sessions-only`` gateway AND a full start can take over (an installed service, or
    Windows' direct spawn). Read-only: the start then retires that one gateway, right before the start.
    With no replacement it says so and the running gateway is left alone."""
    if owner is None:
        return True
    from gateway.run_sessions_only import running_gateway_is_sessions_only
    if not running_gateway_is_sessions_only(owner.home, owner.pid):
        return False
    if _direct_spawn_host() or _host_service_installed(owner.home):
        return True
    print("ℹ The running host gateway serves dashboard sessions only, and no gateway service is installed "
          "to replace it. Install one (hermes gateway install) or run the full gateway (hermes gateway run).")
    return False


def clear_host_for_all_start(owner) -> bool:
    """Right before ``start --all`` starts the host gateway. With an owner (``host_needs_start`` admitted
    the dashboard's sessions-only gateway) retire that one gateway, leaving every other profile's gateway
    running; False when it stays (live work, or it would not stop). With none, sweep stale gateways."""
    if owner is not None:
        from gateway.status import get_running_pid
        from hermes_cli.gateway_runtime_replace import retire_sessions_only_owner
        # An owner that idle-exited meanwhile is gone too: start the host gateway all the same.
        return retire_sessions_only_owner(owner.home, owner.pid) or get_running_pid(
            Path(owner.home) / "gateway.pid", cleanup_stale=False) != owner.pid
    from hermes_cli import gateway as gw
    killed = gw.kill_gateway_processes(all_profiles=True)
    if killed:
        print(f"✓ Killed {killed} stale gateway process(es) across all profiles")
        gw._wait_for_gateway_exit(timeout=10.0, force_after=5.0)
        gw._wait_for_api_server_port_free()
    return True


def _direct_spawn_host() -> bool:
    """Windows' ``gateway start`` spawns the gateway itself when no task is installed."""
    return sys.platform == "win32"


def _host_service_installed(home) -> bool:
    from hermes_cli.gateway_runtime_service import RuntimeStartError, discover_existing_gateway_service
    try:
        return discover_existing_gateway_service(Path(home), deadline=time.monotonic() + 10.0) is not None
    except (RuntimeStartError, TimeoutError, OSError):
        return False


def host_scope_for_all_verb(owner):
    """Home a ``--all`` verb acts as: the live host owner's, else the default root.

    ``--all`` names the ONE host gateway, whichever profile invoked the CLI — but the active home
    decides the service name, the Windows task/launcher and the detached child's ``--profile``, so
    with the host DOWN ``-p X gateway start|restart --all`` re-launched X's own gateway, which the
    named-profile guard then refused (exit 78): the host stayed down after a Desktop update.
    """
    from hermes_cli.gateway_migrate import _home_env
    return _home_env(owner.home if owner is not None else get_default_hermes_root())


@contextmanager
def restart_all_verb_scope(owner):
    """``host_scope_for_all_verb`` plus the owed online notice: ``restart --all`` restarts the host.

    The verb stops the host with a service call or a SIGTERM, so the old process never runs the
    in-band restart path that stamps the planned-restart marker; without it the next boot reads a
    plain stop and every home channel stays silent — #142515's gap, on every OS. Yields the stamp
    for the caller to run once the old host is gone and before the start: a marker written while the
    old host still drains can be replayed and unlinked by it, and the new host then boots silent.
    """
    from gateway.restart_notice import write_planned_restart_marker
    with host_scope_for_all_verb(owner):
        yield lambda: gateway_service_writes.skips_write(
            "the restart notice marker", "There is no safe manual equivalent: {account}'s gateway starts "
            "without its online notice to home channels.") or write_planned_restart_marker()


def _replace_listener(args) -> None:
    from hermes_cli.update_listener_switch import replace_isolated_listener

    if any(getattr(args, flag, False) for flag in ("system", "all", "force", "interrupt", "detach", "platform")):
        raise SystemExit("--listener-only cannot be combined with service restart options")
    expected_pid = owned_gateway_pid()
    if not expected_pid:
        raise SystemExit("No isolated listener owned by this profile. Check webapp.isolate_listener and gateway status.")
    outcome = replace_isolated_listener(get_hermes_home(), expected_pid=expected_pid, require_ready=False, timeout=10.0)
    if outcome.status == "unsupported":
        raise SystemExit("No isolated listener owned by this profile. Check webapp.isolate_listener and gateway status.")
    if outcome.status != "replaced":
        raise SystemExit(
            f"Listener replacement not confirmed ({outcome.reason}). No service restart requested; check gateway status."
        )
    print(f"Webapp listener {outcome.old_listener_pid} → {outcome.new_listener_pid}; gateway {outcome.gateway_pid} kept running.")


def profile_lifecycle(command: str, args) -> bool:
    """True when a command was handled without a service-manager action."""
    from hermes_cli import gateway as gw

    if command == "restart" and getattr(args, "listener_only", False):
        _replace_listener(args)
        return True
    name = gw._current_profile_name()
    if not name or name == "default" or getattr(args, "all", False) or getattr(args, "force", False):
        return False
    home = get_hermes_home()
    if profile_is_standalone(home):
        # gateway.standalone wins: the host never serves (or parks) an opted-out profile, so its
        # verbs keep addressing its own gateway process even while a stale host record lists it.
        return False
    marker = parked_marker_path(home)
    if command == "restart" and profile_is_parked(home) and not gw.find_gateway_pids():
        # `stop` parked the profile AND dropped it from the host's served set, so the unserve/serve
        # path below finds no host serving it and would fall through to a standalone restart.
        # Unpark like `start` does; a live --force gateway keeps its own restart (pids non-empty).
        command = "start"
    if command == "start":
        if not profile_is_parked(home):
            return False
        marker.unlink()
        owner = gw._host_multiplexer_for_all_verb()
        if owner is None:
            from hermes_cli.gateway_multiplex_served import live_default_gateway_pid
            if live_default_gateway_pid() is None:
                return False  # Unpark even when today's normal start path must start the host first.
        host_home = owner.home if owner is not None else get_default_hermes_root()
        answer = serve_profile_hot(host_home, name)
        if ack_confirmed(answer, "served", name):
            print(f"Profile '{name}' served by the host gateway.")
        else:
            print(f"Profile '{name}' unparked, but serving was not confirmed: {ack_failure(answer)}.")
            print("The host retries on its next rescan (within 30s). Check gateway status.")
        return True

    # A separate --force gateway still owns its normal process/service lifecycle.
    if gw.find_gateway_pids():
        return False
    owner = gw._served_by_another_host_gateway()
    if owner is None and not gw.named_profile_served_by_running_multiplexer():
        return False
    host_home = owner.home if owner is not None else get_default_hermes_root()
    # Unserving stops this profile's executing turns: the live-work policy applies before the teardown.
    from hermes_cli.gateway_lifecycle_guards import refuse_while_sessions_live
    refuse_while_sessions_live(command, args, host_home=host_home, profile=name)
    if command == "stop":
        # Persist intent BEFORE teardown: the periodic rescan must not re-add this profile.
        marker.touch()
        answer = unserve_profile(host_home, name)
        if ack_confirmed(answer, "unserved", name):
            print(f"Profile '{name}' parked; its bots and cron are stopped. "
                  f"Start again with: hermes -p {name} gateway start")
        else:
            print(f"Profile '{name}' parked, but immediate stop was not confirmed: {ack_failure(answer)}.")
            print("The host drops it on its next rescan (within 30s).")
        return True

    answer = unserve_profile(host_home, name)
    if not ack_confirmed(answer, "unserved", name):
        print(f"Profile '{name}' restart was not confirmed: {ack_failure(answer)}.")
        return True
    answer = serve_profile_hot(host_home, name)
    if ack_confirmed(answer, "served", name):
        print(f"Profile '{name}' restarted by the host gateway.")
        # The verb's name promises a process restart; under the multiplexer it
        # is a serving recycle inside the running host. Say what did NOT change,
        # or a sticky-profile shell reads "restarted" and believes the gateway
        # process cycled (observed 2026-12-17: bare restart verb under sticky
        # active_profile left MainPID unchanged and was reported done by its
        # operator; the recycle is traceable in the gateway log, the unit's
        # journal shows no cycle at that hour).
        print(
            "  Note: the gateway process itself was not restarted — only this "
            "profile's serving was recycled inside the running host. To cycle "
            "the process, run the verb from the default profile: "
            "hermes -p default gateway restart (or restart this host's gateway "
            "service unit)."
        )
    else:
        print(f"Profile '{name}' stopped, but serving was not confirmed: {ack_failure(answer)}.")
        print("The host retries on its next rescan (within 30s). Check gateway status.")
    return True


def print_parked_status() -> bool:
    """A parked satellite is still installed, but is not a running gateway."""
    from hermes_cli import gateway as gw
    name = gw._current_profile_name()
    if name and name != "default" and profile_is_parked(get_hermes_home()):
        print(f"Profile '{name}': parked (hermes -p {name} gateway start)")
        return True
    if not name or name == "default":
        parked = [profile for profile, home in profiles_to_serve(True, include_parked=True)
                  if profile != "default" and profile_is_parked(home)]
        if parked:
            owner = gw.host_multiplexer_serving()
            if owner is not None:
                print(f"Served profiles: {', '.join(owner.profiles)}")
            for profile in parked:
                print(f"Profile '{profile}': parked (hermes -p {profile} gateway start)")
    return False


def owned_gateway_pid() -> int | None:
    """This profile's own gateway pid, only on positive, fresh ownership evidence; else None.

    A served profile's runtime record carries the host multiplexer's pid (#141133), so the recorded
    pid alone never authorizes a stop. Every ``find_gateway_pids()`` caller (stop, uninstall's kill,
    ``service_manager.is_running``, cron readiness, Windows start polls) reads it through here.
    """
    from gateway.status import get_running_pid, _get_process_hermes_home

    try:
        pid = get_running_pid()
        if pid is None or not _pid_owned_by_home(pid, _get_process_hermes_home()):
            return None
        # The runtime may have switched owners while the OS/control probes ran.
        return pid if get_running_pid() == pid else None
    except Exception:
        # An inaccessible rendezvous or process is never permission to kill it.
        logger.debug("Could not prove gateway process ownership", exc_info=True)
        return None


def _pid_owned_by_home(pid: int, home) -> bool:
    """Ownership ladder, cheapest proof first; the control socket is dialled only for the host's pid.

    ``gateway status`` asks once per profile and every served profile's record names the host, so the
    host record (a file read plus an incarnation check) settles those without a dial.
    """
    from gateway import host_attach, host_rendezvous as hr
    from gateway.status import _same_hermes_home
    from hermes_cli.dashboard_procs import _hermes_home_for_pid

    # Launch-home gateway.pid pins this exact incarnation to *home* (a host never writes gateway.pid
    # into a served profile), so accept it even if host-gateway.json carries a stale home (#164491).
    if _launch_record_owns(pid, home):
        return True
    record = hr.read_record(hr.ROLE_GATEWAY)
    is_host = record is not None and record.pid == pid and hr.record_names_live_owner(record)
    if is_host and not _same_hermes_home(host_attach.record_home(record), home):
        return False  # the live host, launched from another home
    if is_host:
        host_attach.invalidate_host_gateway_cache()
        owner = host_attach.host_gateway()
        # A verified identity answer from the host's own home needs no argv profile (bare launch).
        if owner is not None and owner.pid == pid and owner.served_known:
            return _same_hermes_home(owner.home, home)
    process_home = _hermes_home_for_pid(pid, require_launch_identity=True)
    return process_home is not None and _same_hermes_home(process_home, home)


def _launch_record_owns(pid: int, home) -> bool:
    """``<home>/gateway.pid`` names *pid*'s exact incarnation as launched from *home*.

    A gateway writes that file once, about its own launch home (the host never writes one into a
    served profile), so it pins the profile resolved at launch: a ``gateway run --force`` that relied
    on the sticky ``active_profile`` stays stoppable after the sticky choice changes, which argv and
    environment alone cannot prove.
    """
    from gateway.status import (
        _GATEWAY_KIND, _get_process_start_time, _pid_from_record, _read_pid_record, _same_hermes_home)

    record = _read_pid_record() or {}
    started, recorded_home = record.get("start_time"), record.get("hermes_home")
    return (record.get("kind") == _GATEWAY_KIND and _pid_from_record(record) == pid
            and started is not None and started == _get_process_start_time(pid)
            and isinstance(recorded_home, str) and _same_hermes_home(recorded_home, home))


def report_profile_stop_failure() -> None:
    """Do not report absence when a live PID was refused or the probe failed."""
    from gateway.status import get_running_pid
    from hermes_cli import gateway as gw

    try:
        absent = get_running_pid() is None and not gw.find_gateway_pids()
    except Exception:
        logger.debug("Could not confirm gateway absence after stop", exc_info=True)
        absent = False
    if absent:
        print("✗ No gateway running for this profile")
        return
    gw.print_error("Gateway stop was not confirmed; a gateway may still be running. "
                   "Check gateway status and process ownership.")
    _print_host_hint()
    raise SystemExit(1)


def _print_host_hint() -> None:
    """Name the refused pid when it is the host gateway serving this profile (#141133)."""
    from gateway import host_rendezvous as hr
    from gateway.status import get_running_pid

    try:
        pid, record = get_running_pid(), hr.read_record(hr.ROLE_GATEWAY)
    except Exception:
        logger.debug("Could not read the host record for the stop hint", exc_info=True)
        return
    if pid is not None and record is not None and record.pid == pid:
        print(f"  PID {pid} is the host gateway serving this profile; stopping it would take every "
              f"served profile offline. Stop the host instead: hermes gateway stop --all")
