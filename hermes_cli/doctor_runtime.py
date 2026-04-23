"""``hermes doctor``'s Gateway Runtime rows: is the gateway that serves THIS profile alive, are the profile's
messaging platforms connected, does a scheduler fire its cron jobs, and is the gateway restarting over and over.

Read-only: it interprets the records ``hermes gateway status``, ``/api/status`` and ``hermes cron status`` already
use. Every problem is a manual issue, so ``--fix`` never starts, stops or restarts a gateway.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Optional

from agent.runtime_scope import bind_profile_scope
from gateway import status
from gateway.host_topology import HostGatewayTopology, host_gateway_topology
from hermes_cli.doctor_report import Finding, _fail_and_issue, check_info, check_ok, check_warn, doctor_check
from hermes_constants import get_default_hermes_root, get_hermes_home

logger = logging.getLogger(__name__)

_CONNECTED = frozenset({"connected", "running", "ok"})


def _owns_gateway(home: Path) -> bool:
    """Whether ``home`` is meant to run a gateway of its own. Any other named profile is served by the host
    gateway, and a runtime record it still has belongs to a retired one: old news, not intent or failure."""
    from hermes_cli.gateway import _is_service_installed
    from hermes_cli.profiles import profile_is_standalone

    return status.profile_name_for_home(home) in (None, "default") or _is_service_installed() or profile_is_standalone(home)


def _stopped_on_purpose(home: Path, owns: bool, own_record: Optional[dict[str, Any]]) -> bool:
    from hermes_cli.profiles import profile_is_parked
    return (own_record or {}).get("desired_state") == "stopped" if owns else profile_is_parked(home)


@dataclass(frozen=True)
class _Serving:
    """The gateway answering for one profile. ``owner``: the home it was launched from, which holds its start
    ledger; ``record``: that process's runtime record with *this* profile's platforms under bare names, None if
    unreadable (with no ``pid``: the profile's own retained record); ``host``: the live host gateway, if any."""

    home: Path
    name: str
    owns: bool
    stopped_on_purpose: bool
    host: Optional[HostGatewayTopology]
    owner: Path
    pid: Optional[int] = None
    record: Optional[dict[str, Any]] = None
    probe_error: bool = False

    @property
    def command(self) -> str:
        """``hermes … gateway`` aimed at the process that serves this profile."""
        owner = status.profile_name_for_home(self.owner) or "default"
        return "hermes gateway" if owner == self.name == "default" else f"hermes --profile {owner} gateway"


def _resolve_serving(home: Path) -> _Serving:
    from gateway.status_served import served_profile_runtime

    name = status.profile_name_for_home(home) or "default"
    own = status.read_runtime_status(home / "gateway_state.json")
    owns = _owns_gateway(home)
    gw = _Serving(home, name, owns, _stopped_on_purpose(home, owns, own), host_gateway_topology(), home)
    live = status.resolve_gateway_liveness(
        profile_dir=home, runtime=own, pid_probe=partial(status.get_running_pid, cleanup_stale=False))
    if not live.running:
        return replace(gw, record=own, probe_error=live.probe_error)
    record = served_profile_runtime(home, own, gateway_pid=live.pid)
    if record is None and own is not None:
        record = own
        if name != "default" and "default" in (own.get("served_profiles") or ()):
            # A host launched from a named profile keeps default's adapters under the bare names.
            record = {**own, "platforms": status.profile_platforms_from_multiplexer(own, name)}
    # A record outlives its process, whose PID the live one may have been given: it must be the live one's.
    if record is not None and not (record.get("pid") == live.pid and status.runtime_status_pid_is_live(record)):
        record = None
    shared = gw.host is not None and gw.host.pid == live.pid
    return replace(gw, pid=live.pid, record=record,
                   owner=(gw.host.home or get_default_hermes_root()) if shared else home)


def _configured_platforms() -> list[str]:
    from gateway.config import load_gateway_config
    return [platform.value for platform in load_gateway_config().get_connected_platforms()]


def _start_remedy(gw: _Serving) -> str:
    """How to get this profile served. One host gateway serves every profile, so a named profile is sent to it
    unless it runs a gateway of its own (the rule ``hermes gateway start`` applies)."""
    from hermes_cli.gateway import _is_service_installed, _running_under_s6

    if gw.owns:
        return (f"start it with '{gw.command} start'" if _is_service_installed() or _running_under_s6()
                else f"start it with '{gw.command} install' (service) or '{gw.command} run' (foreground)")
    if (host := gw.host) is None:
        return "start the host gateway, which serves every profile: 'hermes --profile default gateway install'"
    host_home = host.home or get_default_hermes_root()
    record = status.read_runtime_status(host_home / "gateway_state.json") or {}
    reason = (record.get("parked_profiles") or {}).get(gw.name) or record.get("multiplex_standalone_reason")
    return (f"{host.describe()} does not serve it{f' ({reason})' if reason else ''}; once that is resolved run "
            f"'hermes --profile {status.profile_name_for_home(host_home) or 'default'} gateway restart'")


def _systemd_problem() -> tuple[str, bool]:
    """``(what systemd says is wrong with this home's unit or "", whether it is about to relaunch it)``."""
    from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE
    from hermes_cli import gateway as cli

    if not cli._systemd_unit_installed():
        return "", False
    props = cli._read_systemd_unit_properties(system=cli._select_systemd_scope())
    result = props.get("Result") or "unknown"
    if cli._systemd_unit_is_start_limited(props):
        return "systemd stopped relaunching the service after repeated exits (start-limit-hit)", False
    if props.get("ActiveState") == "activating" and props.get("SubState") == "auto-restart":
        return f"the service exited and systemd is waiting to relaunch it (Result={result})", True
    if props.get("ActiveState") != "failed":
        return "", False
    if props.get("ExecMainStatus") == str(GATEWAY_SERVICE_RESTART_EXIT_CODE):
        return "a planned restart is stuck: the systemd service is in the failed state (exit 75)", False
    return f"the systemd service failed (Result={result})", False


def _exit_problem(record: dict[str, Any]) -> str:
    """Why a gateway that is no longer running stopped, when its retained record names a failure."""
    from hermes_cli.gateway import _WATCHDOG_EXIT_REASONS

    state, reason = status.retained_gateway_state(record), record.get("exit_reason")
    if state == "startup_failed":
        return f"last start failed: {reason or 'no reason recorded'}"
    return f"it exited degraded: {_WATCHDOG_EXIT_REASONS.get(reason, reason)}" if state == "degraded" else ""


def _check_down(f: Finding, gw: _Serving, platforms: list[str]) -> None:
    record = (gw.record or {}) if gw.owns else {}
    unit, relaunching = _systemd_problem()
    if relaunching and record.get("restart_requested"):
        return check_info("Gateway is restarting as requested; systemd is about to relaunch it")
    failure = "; ".join(filter(None, (_exit_problem(record), unit)))
    if not platforms and not failure:
        return check_info("No gateway serves this profile, and it has no messaging platform that needs one")
    if not failure and record.get("gateway_state") in {"starting", "running", "degraded", "draining"}:
        failure = (f"its last recorded state is '{record['gateway_state']}' but that process is gone, "
                   "likely an ungraceful shutdown")
    detail = "; ".join(filter(None, (f"configured: {', '.join(platforms)}" if platforms else "", failure)))
    title = "Gateway state could not be determined" if gw.probe_error else (
        "Gateway is not running" if gw.owns else f"No running gateway serves profile '{gw.name}'")
    _fail_and_issue(title, f"({detail})", f"{title}{f': {failure}' if failure else ''}; {_start_remedy(gw)}",
                    f.manual_issues)


def _check_platform(f: Finding, gw: _Serving, platform: str, entry: Any, starting: bool) -> None:
    entry = entry if isinstance(entry, dict) else {}
    # Entries outlive the process that wrote them: one stamped by an earlier gateway says nothing about now.
    if entry.get("writer_pid") not in (None, gw.pid) or status._start_times_conflict(
            entry.get("writer_start_time"), (gw.record or {}).get("start_time")):
        entry = {}
    state = entry.get("state")
    error = entry.get("error_message") or entry.get("error_code")
    if state in _CONNECTED:
        return check_ok(f"{platform} connected")
    # In progress, or switched off on purpose. A failed attempt or a refusal carries its error.
    quiet = {"connecting": True, "paused": True, "retrying": not (error or entry.get("needs_attention")),
             "disabled": not entry.get("error_code"), None: starting}
    if quiet.get(state, False):
        return check_info(f"{platform} {state or 'has not reported yet'}" + (f" ({error})" if error else ""))
    title = f"{platform} is {state}" if state else f"{platform} is configured but the running gateway does not report it"
    _fail_and_issue(title, f"({error})" if error else "",
                    f"{title}: fix the cause shown above, then run '{gw.command} restart'", f.manual_issues)


def _check_running(f: Finding, gw: _Serving, platforms: list[str]) -> None:
    from gateway.run_sessions_only import running_gateway_is_sessions_only
    from hermes_cli.gateway import _WATCHDOG_EXIT_REASONS

    restart = f"'{gw.command} restart'"
    if running_gateway_is_sessions_only(gw.owner, gw.pid):
        if not platforms:
            return check_ok(f"Gateway is running (PID {gw.pid}, sessions only)")
        return _fail_and_issue(
            "Gateway runs sessions only", f"(messaging is off; configured: {', '.join(platforms)})",
            f"The running gateway serves sessions only, so {', '.join(platforms)} cannot receive messages; "
            f"run '{gw.command} install' (service) or '{gw.command} run' (foreground)", f.manual_issues)
    record = gw.record
    if record is None:
        if not platforms:
            return check_info(f"Gateway is running (PID {gw.pid}) but has no readable runtime status")
        return _fail_and_issue(
            "Gateway runtime status is unavailable", f"(PID {gw.pid}; {gw.owner / 'gateway_state.json'})",
            f"Could not verify {', '.join(platforms)}: the running gateway has no readable runtime status; "
            f"run {restart} if this persists", f.manual_issues)
    state, reason = record.get("gateway_state"), record.get("exit_reason")
    if state == "draining":
        return check_info(f"Gateway is draining before a {'restart' if record.get('restart_requested') else 'shutdown'}")
    if state == "startup_failed" or (state == "degraded" and reason):
        title = "Gateway startup failed" if state == "startup_failed" else "Gateway is exiting degraded"
        why = _WATCHDOG_EXIT_REASONS.get(reason, reason) or "no reason recorded"
        return _fail_and_issue(title, f"({why})", f"{title}: {why}; fix the cause, then run {restart}", f.manual_issues)
    if status.runtime_status_is_stale(record):
        # Platform states are as old as the heartbeat, so none of them is worth reporting.
        age = status.runtime_status_heartbeat_age_s(record)
        since = "at an unknown time" if age is None else f"{age} s ago"
        return _fail_and_issue(
            "Gateway heartbeat is stale", f"(PID {gw.pid} is alive but last reported {since})",
            f"The gateway process is alive but looks wedged (last heartbeat {since}); run {restart}", f.manual_issues)
    if state not in {"running", "degraded", "starting"}:
        # Stopped, missing or unknown: its platform entries are what it last had, not what works now.
        title = f"Gateway process is alive but its recorded state is {state or 'missing'}"
        if not platforms:
            return check_info(f"{title} (PID {gw.pid})")
        return _fail_and_issue(title, f"(PID {gw.pid}{f'; {reason}' if reason else ''})",
                               f"{title}, so {', '.join(platforms)} could not be verified; run {restart} if this "
                               "persists", f.manual_issues)
    (check_info if state == "starting" else check_ok)(
        f"Gateway is {'starting' if state == 'starting' else 'running'} "
        f"(PID {gw.pid}{'' if gw.owner == gw.home else ', shared host gateway'})")
    entries = record.get("platforms")
    for platform in platforms:
        _check_platform(f, gw, platform, entries.get(platform) if isinstance(entries, dict) else None,
                        state == "starting")


def _check_service_mismatch(gw: _Serving) -> None:
    """The gateway works but not under its installed service: worth a warning, not a failing exit status."""
    from hermes_cli.gateway import _is_service_installed, get_gateway_runtime_snapshot

    if gw.owner == gw.home and _is_service_installed() and get_gateway_runtime_snapshot().has_process_service_mismatch:
        check_warn("Gateway is running outside its installed service",
                   "(it will not come back after a crash or reboot; see 'hermes gateway status')")


def _check_restart_burst(f: Finding, gw: _Serving) -> None:
    """The respawn-storm breaker's own ledger and limits, judged at the latest start while that is recent."""
    from hermes_cli.gateway import _respawn_storm_limits

    with bind_profile_scope(gw.owner, hydrate_secrets=False):  # the limits that gateway itself applies
        max_starts, window = _respawn_storm_limits()
    now = time.time()
    starts = [ts for ts in status.read_gateway_starts(gw.owner) if ts <= now]
    latest = max(starts, default=0.0)
    count = sum(latest - ts <= window for ts in starts)
    if max_starts <= 0 or now - latest > window or count <= max_starts:
        return
    title = f"Gateway started {count} times within {window:.0f} s"
    _fail_and_issue(title, "(possible restart loop)", f"{title}, a possible restart loop unless you restarted it "
                    f"yourself; look for the cause in {gw.owner / 'logs'}", f.manual_issues)


def _check_gateway(f: Finding, home: Path) -> None:
    gw = _resolve_serving(home)
    if gw.pid is None and gw.stopped_on_purpose:
        return check_info("Gateway is stopped on purpose for this profile; its bots and cron jobs stay off")
    platforms = _configured_platforms()
    if gw.pid is None:
        _check_down(f, gw, platforms)
    else:
        _check_running(f, gw, platforms)
        _check_service_mismatch(gw)
    _check_restart_burst(f, gw)


def _runnable_jobs(jobs_file: Path) -> int:
    """How many jobs the scheduler may fire. ``load_jobs`` rewrites the shapes it repairs (bare list, id-keyed
    map, control characters); a diagnostic only counts through them. Raises when it could not repair the store."""
    from cron.jobs import _parse_jobs_file, is_job_runnable

    if not jobs_file.exists():
        return 0
    data, _ = _parse_jobs_file(jobs_file)
    jobs = data.get("jobs", []) if isinstance(data, dict) else data
    jobs = list(jobs.values()) if isinstance(jobs, dict) else jobs
    if not isinstance(jobs, list):
        raise ValueError("it holds no list of jobs")
    return sum(isinstance(job, dict) and is_job_runnable(job) for job in jobs)


def _check_scheduler(f: Finding, home: Path) -> None:
    """Scheduler readiness is its own question: Desktop or ``hermes serve`` ticks without a gateway, a
    sessions-only gateway does not tick, and an external provider needs neither."""
    from hermes_cli.cron import _active_cron_provider_name, _builtin_gateway_liveness

    jobs_file = home / "cron" / "jobs.json"
    try:
        jobs = _runnable_jobs(jobs_file)
    except (OSError, ValueError) as e:
        return _fail_and_issue("Cron jobs cannot be read", f"({e})", f"Cron jobs cannot be read, so none can fire: "
                               f"repair or restore {jobs_file} ({e})", f.manual_issues)
    if not jobs:
        return
    if (provider := _active_cron_provider_name()) != "builtin":
        return check_ok(f"{jobs} active cron job(s) fire through the '{provider}' scheduler")
    ready = _builtin_gateway_liveness()
    if ready:
        return check_ok(f"A scheduler serves this profile's {jobs} active cron job(s)")
    if _stopped_on_purpose(home, _owns_gateway(home), status.read_runtime_status(home / "gateway_state.json")):
        return check_info(f"{jobs} active cron job(s) will not fire while the gateway is stopped")
    title = "Cron scheduler is not ready" if ready is False else "Cron scheduler state could not be determined"
    _fail_and_issue(title, f"({jobs} active job(s))", f"{title}, so {jobs} active cron job(s) may not fire; "
                    "run 'hermes cron status' for the cause and the command to run", f.manual_issues)


@doctor_check()
def _check_gateway_runtime(should_fix: bool, f: Finding) -> None:
    home = get_hermes_home()
    for what, check in (("Gateway runtime", _check_gateway), ("Cron scheduler", _check_scheduler)):
        try:
            check(f, home)
        except Exception as e:  # an unverified runtime must never read as an all-clear
            logger.warning("doctor: %s check failed", what, exc_info=True)
            _fail_and_issue(f"{what} could not be checked", f"({e})", f"{what} could not be checked: {e}",
                            f.manual_issues)
