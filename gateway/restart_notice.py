"""Gateway restart handoffs: the planned-restart notice and the dashboard action status.

The gateway writes a planned-restart marker itself only when the restart is in-band (SIGUSR1 / pause-for-update). A CLI
``stop`` + ``start`` — always on Windows, which has no SIGUSR1 — is otherwise indistinguishable from
a plain stop, and the boot pass skips the "Gateway online" home-channel notice
(``gateway/run_notifications.py::_send_home_channel_startup_notifications``).

The reader is ``gateway/run.py::_planned_restart_notification_path``; the roundtrip test in
``tests/gateway/test_planned_restart_marker_cli.py`` pins the two together.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from gateway.runtime_ownership import canonical_home, process_ownership
from gateway.status import _pid_exists, get_process_start_time
from hermes_constants import get_process_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)

PLANNED_RESTART_MARKER_FILENAME = ".restart_pending.json"


def planned_restart_marker_path(home: Path | None = None) -> Path:
    return (home or get_process_hermes_home()) / PLANNED_RESTART_MARKER_FILENAME


def write_planned_restart_marker(*, via_service: bool = False, detached: bool = False) -> None:
    """Record that the running gateway is going down FOR A RESTART; never blocks the restart.

    One writer for both restart kinds: the gateway's own in-band shutdown (``via_service`` /
    ``detached`` from its shutdown context) and the CLI, which has no in-band path of its own.

    Best-effort like ``gateway.status.write_planned_stop_marker``: an unwritable home costs the
    notice, not the restart. Wider than ``OSError`` on purpose — a marker write that raises for any
    other reason must still not leave the caller's ``stop()`` un-run.
    """
    try:
        atomic_json_write(
            planned_restart_marker_path(),
            {
                "requested_at": time.time(),
                "via_service": bool(via_service),
                "detached": bool(detached),
            },
            indent=None,
        )
    except Exception:
        logger.debug(
            "Could not record the planned restart; home channels get no online notice", exc_info=True
        )


# The dashboard's in-memory action handles die with the gateway when it restarts itself.
# Keep the handoff separate from the planned-restart marker: a notice is not proof of an action.
_RESTART_RECORD_FILE = "gateway-restart.record.json"
# Longer than any client polls across a restart; past it the record certifies nothing.
_RESTART_RECORD_TTL_SECONDS = 600.0


def _process_identity(pid: int) -> list[int] | None:
    start = get_process_start_time(pid)
    return None if start is None else [pid, start]


# A value past these names no process or moment, and arithmetic on it can overflow: a pid_t, a
# start-time fingerprint, a Unix time a float holds exactly.
_MAX_PID, _MAX_START_TIME, _MAX_TIMESTAMP = 2**31 - 1, 2**63 - 1, 2.0**53


def _is_identity(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)
            and 0 < value[0] <= _MAX_PID and 0 <= value[1] <= _MAX_START_TIME)


def _read_restart_record(path: Path) -> dict[str, Any] | None:
    """The record, or None when missing, unreadable or malformed (never raises)."""
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    if not (isinstance(record, dict) and _is_identity(record.get("action")) and _is_identity(record.get("spawner"))):
        return None
    successor, exit_code = record.get("successor"), record.get("exit_code")
    if not (successor is None or _is_identity(successor)) or not (exit_code is None or type(exit_code) is int):
        return None
    spawned_at = record.get("spawned_at")
    # NaN fails both comparisons; infinities and huge ints fail the bound.
    return record if type(spawned_at) in (int, float) and 0 <= spawned_at <= _MAX_TIMESTAMP else None


@contextmanager
def _record_lock(path: Path):
    """Serialize a late reaper with the next spawn and the successor's startup claim."""
    from pm.filesystem import lock_path

    fd = lock_path(path.with_suffix(".lock"), timeout=1)
    if fd is None:
        raise TimeoutError("Restart record busy")
    try:
        yield
    finally:
        os.close(fd)


def _reap_restart(proc: subprocess.Popen, path: Path, action: list[int]) -> None:
    # Nobody may poll the old gateway before it exits. Only its Popen can prove a failure.
    try:
        code = proc.wait(timeout=_RESTART_RECORD_TTL_SECONDS)
    except subprocess.TimeoutExpired:
        # The handoff has expired, but the child can itself be a long-lived gateway.
        from hermes_cli._subprocess_compat import reap_in_background
        reap_in_background(proc)
        return
    if code == 0:
        return
    try:
        with _record_lock(path):
            record = _read_restart_record(path)
            if record is not None and record["action"] == action:
                path.unlink()
    except OSError:
        logger.warning("Could not invalidate failed restart pid %s", proc.pid, exc_info=True)


def track_restart(proc: subprocess.Popen, log_dir: Path, target_home: str | None) -> bool:
    """Record and reap a self-restart. False leaves reaping to the usual dashboard reaper."""
    path = log_dir / _RESTART_RECORD_FILE
    try:
        own = (target_home is not None and canonical_home(Path(target_home)) == canonical_home(log_dir.parent)
               and process_ownership.owns(log_dir.parent))
        if not own and not path.exists():
            return False
        with _record_lock(path):
            # A newer restart supersedes the previous one even if it targets another home.
            path.unlink(missing_ok=True)
            if not own:
                return False
            action, spawner = _process_identity(proc.pid), _process_identity(os.getpid())
            if action is None or spawner is None:
                return False
            from agent.memory_provider import spawn_context_thread

            atomic_json_write(path, {"action": action, "spawner": spawner, "spawned_at": time.time(),
                                     "successor": None, "exit_code": None})
            try:
                spawn_context_thread(_reap_restart, args=(proc, path, action), name=f"reap-restart-{proc.pid}").start()
            except RuntimeError:
                path.unlink(missing_ok=True)
                return False
            return True
    except OSError:
        # The child is already running. Losing the handoff must not fail the POST.
        logger.warning("Could not record gateway restart pid %s", proc.pid, exc_info=True)
        return False


def _may_succeed(record: dict[str, Any], me: list[int]) -> bool:
    """The child itself or a gateway started no earlier than the child, inside the polling window."""
    return (me != record["spawner"] and record.get("exit_code") in (None, 0)
            and 0 <= time.time() - record["spawned_at"] <= _RESTART_RECORD_TTL_SECONDS
            and me[1] >= record["action"][1])


def bind_restart_record() -> None:
    """The first gateway to win the home after the spawner claims or voids the record.
    Bind before serving requests: even an unpolled successor must not leave it for a later boot.
    """
    home = get_process_hermes_home()
    path = home / "logs" / _RESTART_RECORD_FILE
    try:
        if not path.is_file() or not process_ownership.owns(home):
            return
        with _record_lock(path):
            record = _read_restart_record(path)
            if record is None:
                return
            me = _process_identity(os.getpid())
            if me is not None and record.get("successor") is None and _may_succeed(record, me):
                try:
                    atomic_json_write(path, {**record, "successor": me})
                    return
                except OSError:
                    logger.warning("Could not claim gateway restart record", exc_info=True)
            path.unlink()
    except OSError:
        logger.warning("Could not bind gateway restart record", exc_info=True)


def restart_successor_result(log_dir: Path) -> dict[str, Any] | None:
    """A read never claims. The child may itself be the new gateway, or a service-manager
    command waiting for that gateway. Only the latter can still be running as an action.
    """
    record = _read_restart_record(log_dir / _RESTART_RECORD_FILE)
    if record is None or not process_ownership.owns(log_dir.parent):
        return None
    me = _process_identity(os.getpid())
    if me is None or record.get("successor") != me or not _may_succeed(record, me):
        return None
    action = record["action"]
    pid = action[0]
    # A zombie still has its original start time. Require both identity and liveness.
    if me != action and _process_identity(pid) == action and _pid_exists(pid):
        return {"pid": pid, "exit_code": None, "running": True}
    return {"pid": pid, "exit_code": 0}
