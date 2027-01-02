"""Idle exit for an auto-started (unmanaged) gateway.

A client that finds no gateway for its home starts a detached ``gateway run --idle-exit``
(``hermes_cli.gateway_runtime_start``). Nothing else ever stops that process, so every throwaway home
(scripts, tests, one-shot ``chat -q``) used to leave a ~270 MB daemon behind. This watcher ends it once
it has served nobody and has nothing to do for ``gateway.unmanaged_idle_exit_seconds`` (default 600,
``0`` disables):

- no attached client (live ticketed WebSocket, outstanding ticket, or recent HTTP/WS activity);
- no messaging adapter configured, connected or reconnecting (any profile);
- no runnable cron job and no kanban task the dispatcher must act on;
- no queued/started admission, live managed worker, in-flight agent/cron/API run, background
  process or async delegation, active heartbeat/loop, a goal parked on a wait barrier (its wake is
  due here, not on the next start), pending handoff or hosted-room task;
- no trigger on a connected app that this gateway receives events for;
- no stopped subagent still owed an automatic resume or its give-up report (``delegation.auto_resume``).

Every probe fails CLOSED: an unreadable source counts as work, so the gateway stays up. A gateway with
a supervisor (systemd/launchd/Desktop/external) or started without ``--idle-exit`` (installed services,
``hermes gateway run`` by hand, ``hermes gateway ensure`` from Desktop) never arms this. The exit
publishes ``draining`` with ``drain_reason: idle_exit`` before anything else, so a client that races it
waits for the process to go and starts a fresh one instead of failing.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from pathlib import Path

from sqlite_support import read_only_db_uri

logger = logging.getLogger("gateway.run")

DEFAULT_IDLE_EXIT_SECONDS = 600.0
IDLE_EXIT_REASON = "idle_exit"
_REPORT_HOLD_SECONDS = 300.0
# Head of the ``exit_reason`` persisted with ``stopped``: a reconnecting client's ``--recover``
# (ui-tui/scripts/gateway_bootstrap.py) tells this self-ended exit from an operator stop by it.
IDLE_EXIT_STOP_PREFIX = "auto-started gateway idle"
# Kanban statuses the embedded dispatcher acts on without a human (promotion, spawn, reclaim).
_KANBAN_DUE_STATUSES = ("scheduled", "ready", "running", "review")


def idle_exit_seconds(runner) -> float:
    """``gateway.unmanaged_idle_exit_seconds`` from the launch home; 0 disables, junk keeps the default."""
    from gateway.run import _load_gateway_config
    section = (_load_gateway_config() or {}).get("gateway")
    value = section.get("unmanaged_idle_exit_seconds") if isinstance(section, dict) else None
    if value is None:
        return DEFAULT_IDLE_EXIT_SECONDS
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        logger.warning("gateway.unmanaged_idle_exit_seconds=%r is not a number; using %.0f", value,
                       DEFAULT_IDLE_EXIT_SECONDS)
        return DEFAULT_IDLE_EXIT_SECONDS
    return max(0.0, seconds)


def note_client_activity(runner) -> None:
    runner._idle_exit_last_activity = time.monotonic()


@contextlib.contextmanager
def attached_client(runner):
    """Count one live client connection for the idle check (and stamp activity on both ends)."""
    note_client_activity(runner)
    runner._idle_exit_clients = getattr(runner, "_idle_exit_clients", 0) + 1
    try:
        yield
    finally:
        runner._idle_exit_clients -= 1
        note_client_activity(runner)


def _messaging_busy(runner) -> str | None:
    from gateway.config import Platform
    live = list(getattr(runner, "adapters", None) or {})
    for adapters in (getattr(runner, "_profile_adapters", None) or {}).values():
        live.extend(adapters)
    for pending in (getattr(runner, "_profile_failed_platforms", None) or {}).values():
        live.extend(pending or {})
    live.extend(getattr(runner, "_failed_platforms", None) or {})
    config = getattr(runner, "config", None)
    from gateway.run_sessions_only import runner_sessions_only
    if config is not None and not runner_sessions_only(runner):  # sessions only: configured is never connected
        live.extend(p for p, cfg in config.platforms.items() if getattr(cfg, "enabled", False))
    live = {getattr(p, 'value', str(p)) for p in live if p != Platform.LOCAL}  # LOCAL never holds the gateway
    return f"messaging {sorted(live)}" if live else None


def _served_homes(runner) -> list[Path]:
    """Every served profile, plus the cron homes this process's ticker visits. The ticker stands down
    each cycle for a home whose own gateway ticks it (``_cron_profile_gate``); that home's scheduled
    jobs are the other gateway's work and never hold this one."""
    from gateway.run import _cron_profile_gate, _cron_tick_profile_homes
    from gateway.session_authorities import all_authorities
    homes = {Path(a.profile_id) for a in all_authorities(runner)}
    homes.update(Path(h) for name, h in _cron_tick_profile_homes(runner.config) if _cron_profile_gate(name, Path(h)))
    return sorted(homes)


def _polled_homes(runner) -> list[Path]:
    """The homes whose stores this process's heartbeat, loop and handoff pollers read: the launch home
    and the profiles it serves, and the whole served set only under multiplex (``_watched_homes``,
    ``_handoff_watch_scopes``). A home it only ticks cron for is polled by nobody here, so staying up
    runs nothing that waits there."""
    from gateway.run import _multiplex_profile_homes
    from gateway.session_authorities import all_authorities
    homes = {Path(a.profile_id) for a in all_authorities(runner)}
    if (registry := getattr(runner, "session_authorities", None)) is not None:
        homes.add(Path(registry.launch_key))  # polled whether or not its authority is built yet
    if getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        homes.update(Path(h) for _name, h in _multiplex_profile_homes(runner.config))
    return sorted(homes)


def _cron_busy(homes) -> str | None:
    """A running job (a manual Run now included) always holds the gateway; the scheduled jobs of *homes*
    hold one whose ticker would fire them (a ``--sessions-only`` gateway, which runs none, passes no homes)."""
    from cron.jobs import is_job_runnable, is_terminal_job, load_jobs, use_cron_store
    from cron.scheduler import get_running_job_ids
    if get_running_job_ids():
        return "cron job running"
    for home in homes:
        if not (home / "cron" / "jobs.json").exists():
            continue
        with use_cron_store(home):
            jobs = load_jobs()
        if any(is_job_runnable(job) and not is_terminal_job(job) for job in jobs):
            return f"cron jobs scheduled in {home}"
    return None


def _kanban_busy() -> str | None:
    from hermes_cli import kanban_db
    marks = ",".join("?" * len(_KANBAN_DUE_STATUSES))
    for meta in kanban_db.list_boards(include_archived=False):
        path = kanban_db.kanban_db_path(board=meta.get("slug"))
        if not path.exists():
            continue
        with contextlib.closing(sqlite3.connect(read_only_db_uri(path), uri=True, timeout=2)) as conn:
            if conn.execute(f"SELECT 1 FROM tasks WHERE status IN ({marks}) LIMIT 1",
                            _KANBAN_DUE_STATUSES).fetchone():
                return f"kanban work on board {meta.get('slug')}"
    return None


def _ledger_busy(runner) -> str | None:
    from gateway.session_authorities import all_authorities
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import StoreUnavailable
    for authority in all_authorities(runner):
        if (store := authority_persistence(authority)) is None:
            raise StoreUnavailable(f"no storage handle for {authority.profile_id}")
        if store.admissions.has_pending(statuses=frozenset({"queued", "started"})):
            return f"admissions pending in {authority.profile_id}"
        if store.worker_executions.has_live_worker():
            return f"managed worker live in {authority.profile_id}"
        service = getattr(authority, "hosted_room_service", None)
        if service is not None:
            status = service.status()
            if status.get("current_tasks") or status.get("leased_rooms"):
                return f"hosted-room work in {authority.profile_id}"
    return None


def _subagent_resume_busy(runner) -> str | None:
    """A stopped subagent was promised an automatic resume (gateway/run_auto_resume.py), or its failure report has just
    been queued. The scheduler resumes a promise or gives it up at ``delegation.auto_resume_deadline_minutes``; it does
    that only for the profiles still served, so a retiring one never holds the gateway."""
    from gateway.restart_when_idle import queued_notice_units
    from gateway.session_authorities import serving_authorities
    from gateway.session_persistence import authority_persistence
    for authority in serving_authorities(runner):
        if (store := authority_persistence(authority)) is not None and store.coordination.has_owed_subagents():
            return f"subagent resume owed in {authority.profile_id}"
    # Read after the ledger: the pass claims a promise (no longer owed) before the child it starts counts as live.
    if getattr(runner, "_auto_resume_pass_running", False):
        return "subagent resume starting"
    # Bounded: a report nobody takes stays saved and goes out on the next start.
    if queued_notice_units(runner, since=time.time() - _REPORT_HOLD_SECONDS):
        return "subagent report waiting for delivery"
    return None


def _profile_start_busy(runner) -> str | None:
    """A profile hot-serve is still building has no authority to walk yet, but its queued admissions
    are recovered once it starts; exiting now would cancel that start. A filled or failed start
    leaves the registry's starting set, so the hold ends with it."""
    registry = getattr(runner, "session_authorities", None)
    starting = registry.starting_homes() if registry is not None else ()
    return f"profile starting in {starting[0]}" if starting else None


def _store_gates_busy(homes) -> str | None:
    from gateway.run_idle_gates import (
        profile_has_active_heartbeat, profile_has_active_loop, profile_has_live_parked_goal,
        profile_has_pending_handoff)
    # A parked goal holds this process only while its session is open: an ended chat's saved goal waits for a
    # manual /goal resume, which a fresh gateway does not owe it.
    for home in homes:
        for label, gate in (("heartbeat", profile_has_active_heartbeat), ("loop", profile_has_active_loop),
                            ("goal", profile_has_live_parked_goal), ("handoff", profile_has_pending_handoff)):
            if gate(home):
                return f"active {label} in {home}"
    return None


def _attaching(runner) -> bool:
    tickets = getattr(runner, "session_ticket_store", None)
    return tickets is not None and tickets.outstanding()


def _client_busy(runner, window: float) -> str | None:
    clients = getattr(runner, "_idle_exit_clients", 0)
    if clients:
        return f"{clients} client(s) attached"
    if _attaching(runner):
        return "client attaching"
    quiet = time.monotonic() - getattr(runner, "_idle_exit_last_activity", 0.0)
    if quiet < window:
        return f"client activity {quiet:.0f}s ago"
    return None


def busy_reason(runner, *, window: float, count_clients: bool = True) -> str | None:
    """Why the gateway must stay up, or None when it may exit. Fails closed on any error.

    ``count_clients=False``: a restart is pending, and an attached or returning client is exactly who
    needs the fresh gateway; every duty nothing would restart (adapters, cron, admissions) still counts.
    A client mid-attach (unredeemed ticket) still holds it: its first connect would be refused with
    no rediscovery, while an attached client waits out the drain and starts the fresh gateway.
    """
    try:
        if count_clients and (reason := _client_busy(runner, window)):
            return reason
        if count_clients and getattr(runner, "_app_triggers_wanted", False):  # events wait out a restart
            return "an app trigger needs this gateway"
        if not count_clients and _attaching(runner):
            return "client attaching"
        if runner._draining or not runner._running:
            return "already stopping"
        if runner._active_work_count():
            return "agent work in flight"
        if runner._scale_to_zero_has_live_background_work():
            return "background work in flight"
        # A waiting promise is saved: a client still attached to a pending restart starts the gateway that keeps it.
        if (count_clients or not getattr(runner, "_idle_exit_clients", 0)) and (reason := _subagent_resume_busy(runner)):
            return reason
        homes = _served_homes(runner)
        from gateway.run_sessions_only import runner_sessions_only
        return (_messaging_busy(runner) or _ledger_busy(runner) or _profile_start_busy(runner)
                or _cron_busy(() if runner_sessions_only(runner) else homes) or _kanban_busy()
                or _store_gates_busy(_polled_homes(runner)))
    except Exception as exc:
        from storage_user_copy import error_type_name
        logger.debug("idle-exit probe failed; staying up", exc_info=True)
        return f"idle probe failed ({error_type_name(exc)})"


def _begin_idle_exit(runner, window: float, restart: str | None = None) -> None:
    """Withdraw admission synchronously (no await between the last idle check and here), then stop."""
    runner._draining = True
    runner.session_runtime_descriptor.update(state="draining", capabilities=[], drain_reason=IDLE_EXIT_REASON)
    runner._exit_reason = (f"{IDLE_EXIT_STOP_PREFIX}; restarting to load {restart}" if restart else
                           f"{IDLE_EXIT_STOP_PREFIX} for {window:.0f}s (gateway.unmanaged_idle_exit_seconds)")
    logger.info("Exiting: %s; the next client starts a fresh gateway", runner._exit_reason)
    runner._idle_exit_stop_task = asyncio.ensure_future(runner.stop())


async def _sleep_unless_restart_pending(interval: float) -> None:
    """Sleep ``interval``, waking within a second of a pending restart: a user retrying right after
    the failed turn must reach a fresh gateway, not this one. Always sleeps at least one slice, so a
    pending restart held up by other work is re-probed once a second, never in a spin."""
    from pm.environments_adopt import restart_pending
    deadline = time.monotonic() + interval
    while True:
        await asyncio.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        if restart_pending() or time.monotonic() >= deadline:
            return


async def _retired_for_restart(runner, window: float) -> bool:
    """Retire as soon as nothing but clients holds the gateway when a dependency install this process
    ran can only load in a new one (``pm.environments_adopt.restart_pending``). Its clients wait out the
    ``idle_exit`` drain and start a fresh gateway, which boots the new generation."""
    from pm.environments_adopt import restart_pending
    if not (restart := restart_pending()):
        return False
    if await asyncio.to_thread(busy_reason, runner, window=window, count_clients=False) is not None:
        return False
    if busy_reason(runner, window=window, count_clients=False) is not None:
        return False
    _begin_idle_exit(runner, window, restart=restart)
    return True


async def unmanaged_idle_exit_watcher(runner) -> None:
    window = idle_exit_seconds(runner)
    if window <= 0:
        logger.info("Auto-started gateway idle exit disabled (gateway.unmanaged_idle_exit_seconds=0)")
        return
    logger.info("Auto-started gateway: exits after %.0fs with no clients, adapters, cron/kanban work or "
                "admissions (gateway.unmanaged_idle_exit_seconds)", window)
    interval = min(30.0, max(0.5, window / 4))
    idle_since = None
    while runner._running and not runner._draining:
        await _sleep_unless_restart_pending(interval)
        window = idle_exit_seconds(runner)
        if window <= 0:
            idle_since = None
            continue
        if await _retired_for_restart(runner, window):
            return
        # The store/cron/kanban reads touch disk; keep them off the loop, then re-check the
        # loop-only facts (clients, tickets, draining) synchronously right before acting.
        reason = await asyncio.to_thread(busy_reason, runner, window=window)
        if reason is not None:
            idle_since = None
            continue
        idle_since = idle_since or time.monotonic()
        if time.monotonic() - idle_since < interval and window > interval:
            continue  # two consecutive idle readings, so one racing write cannot slip between them
        if busy_reason(runner, window=window) is None:
            _begin_idle_exit(runner, window)
            return


def arm_unmanaged_idle_exit(runner) -> bool:
    """Start the watcher for an ``--idle-exit`` launch that no supervisor owns. Returns whether it armed."""
    from gateway.control_socket import _detect_supervisor
    supervisor = _detect_supervisor()
    if supervisor != "manual":
        logger.info("Auto-started gateway idle exit not armed: supervised by %s", supervisor)
        return False
    note_client_activity(runner)
    runner._spawn_supervised(lambda: unmanaged_idle_exit_watcher(runner), "unmanaged_idle_exit_watcher")
    return True
