"""Process-context checks shared by gateway lifecycle callers."""

import logging
import os
import time
from pathlib import Path

from gateway import status, systemd_scope

logger = logging.getLogger(__name__)
_STOP_RECORD_FILE = "gateway-stop.record.json"


def _gateway_lifecycle_guard_pid() -> int | None:
    """The supervised gateway itself or the active profile's validated gateway ancestor."""
    try:
        if systemd_scope._is_supervised_gateway_process():
            return os.getpid()
        gateway_pid = status.get_running_pid(cleanup_stale=False)
        if gateway_pid is None or gateway_pid == os.getpid():
            return None
        # The CLI facade calls this helper; defer its import to avoid a cycle.
        from hermes_cli.gateway import _is_pid_ancestor_of_current_process

        return gateway_pid if _is_pid_ancestor_of_current_process(gateway_pid) else None
    except Exception:
        # Unreadable identity metadata must not turn a lifecycle CLI call into a crash.
        logger.debug("Could not verify gateway process ancestry", exc_info=True)
        return None


def record_dashboard_stop(pid: int, log_dir: Path, target_home: str | None) -> None:
    """A stop has no successor and must never publish or supersede a restart record."""
    from gateway.action_handoff import _process_identity
    from gateway.runtime_ownership import canonical_home, process_ownership
    from utils import atomic_json_write

    try:
        if (target_home is None or canonical_home(Path(target_home)) != canonical_home(log_dir.parent)
                or not process_ownership.owns(log_dir.parent)):
            return
        action, spawner = _process_identity(pid), _process_identity(os.getpid())
        if action is not None and spawner is not None:
            atomic_json_write(log_dir / _STOP_RECORD_FILE, {
                "verb": "stop", "action": action, "spawner": spawner, "spawned_at": time.time(),
            })
    except OSError:
        # Already spawned: leave the child guarded and let the usual dashboard reaper collect it.
        logger.warning("Could not record gateway stop pid %s", pid, exc_info=True)


def _is_dashboard_action_child(gateway_pid: int, verb: str) -> bool:
    """Only the same-home action recorded by the gateway that spawned this CLI."""
    if os.getppid() != gateway_pid:
        return False
    from agent.deadline import poll_until
    from gateway import action_handoff as handoff
    from hermes_constants import get_process_hermes_home

    filename = _STOP_RECORD_FILE if verb == "stop" else handoff._RESTART_RECORD_FILE
    path = get_process_hermes_home() / "logs" / filename
    child = handoff._process_identity(os.getpid())
    parent = handoff._process_identity(gateway_pid)
    if child is None or parent is None:
        return False

    def recorded() -> bool:
        record = handoff._read_restart_record(path)
        return (record is not None and record.get("successor") is None
                and record.get("verb", "restart") == verb
                and record["action"] == child and record["spawner"] == parent
                and 0 <= time.time() - record["spawned_at"] <= handoff._RESTART_RECORD_TTL_SECONDS)

    # The dashboard publishes the action *after* Popen; the child can win that race.
    return poll_until(recorded, timeout=1.0, interval=0.05)


def stop_all_host_pid(owner):
    """A served profile may have no PID of its own; check the host before dispatch."""
    if owner is not None:
        return owner.pid
    from hermes_cli.gateway_multiplex_served import live_default_gateway_pid
    try:
        return live_default_gateway_pid()
    except Exception:
        logger.debug("Could not verify default gateway process identity", exc_info=True)
        return None


def lifecycle_refused(verb: str, host_pid: int | None, systemd_autostart_only: bool, *,
                      all_profiles: bool = False) -> bool:
    from hermes_cli.gateway import _is_pid_ancestor_of_current_process

    pid = _gateway_lifecycle_guard_pid()
    if pid is not None and pid != os.getpid():
        if systemd_autostart_only:
            return False
        if (not all_profiles and host_pid is None and verb in {"stop", "restart"}
                and _is_dashboard_action_child(pid, verb)):
            return False
    return pid is not None or (
        host_pid is not None and host_pid != os.getpid() and _is_pid_ancestor_of_current_process(host_pid)
    )


def refuse_from_inside_gateway(verb: str, reason: str, host_pid: int | None = None, *,
                               systemd_autostart_only: bool = False, all_profiles: bool = False) -> None:
    from hermes_cli.gateway import print_error

    if lifecycle_refused(verb, host_pid, systemd_autostart_only, all_profiles=all_profiles):
        print_error(
            f"Refusing to {verb} the gateway from inside the gateway process.\n"
            f"This command was blocked to prevent {reason}.\n"
            f"Use `hermes gateway {verb}` from a shell outside the running gateway."
        )
        raise SystemExit(1)
