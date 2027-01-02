"""Replace a gateway left running by an older Hermes on this install's own home.

After an upgrade the old daemon keeps answering the home's control socket, but its ``identify`` has
no ``runtime_protocol`` (it predates the session-authority runtime). Every client of this version
ensures through :func:`hermes_cli.gateway_runtime.ensure_gateway_runtime` (the TUI bootstrap,
Desktop's ``hermes gateway ensure``, ``hermes chat``), so ensure replaces that owner once, exactly as
``hermes gateway stop`` would stop it (a planned-stop marker in the owner's home, then SIGTERM; a
bounded wait; a start-time-guarded force kill), and then starts the current one the normal way.

A gateway older than the control socket (releases up to v2026.8.19) answers nothing at all;
``gateway_runtime_presocket`` reads the same facts from the records beside the runtime lock it holds.

Refused, never stopped:
- a gateway that speaks a NEWER runtime protocol than this client (a downgrade must not kill it);
- a gateway of another install: its home resolves outside this install's root (a profile symlinked
  into another HERMES root), or the process serves another home than the socket that answered;
- anything whose ``identify`` cannot be pinned to one live process (pid/start time disagree, our
  own process, not a gateway);
- a gateway that is working: ``hermes gateway stop`` asks before it ends live work, and nobody can be
  asked here;
- one without a control socket (``presocket_refusal``): it runs work that shows nowhere outside its process
  (an asynchronous API run, a ``/background`` task), so only the user can say that it may end.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from hermes_cli.sqlite_safe_read import connect_tracked

# Graceful drain before the guarded force kill; an idle old gateway exits in well under a second.
_GRACEFUL_STOP_SECONDS = 10.0
_FORCED_STOP_SECONDS = 5.0

# One line each, short enough for the TUI's activity row after its "gateway incompatible: " prefix.
REFUSAL_DETAIL = {
    "owner_newer": "a newer Hermes's gateway owns this profile; update Hermes or run: hermes gateway stop",
    "foreign_install": "another Hermes install's gateway owns this profile; stop it there: hermes gateway stop",
    "owner_unverified": "an older Hermes gateway owns this profile and was not verified; run: hermes gateway stop",
    "owner_working": "an older Hermes gateway is still working; retry once it is done, or run: hermes gateway stop",
    "owner_not_folded": "an older Hermes gateway serves only this profile; update Hermes and run: "
                        "hermes gateway migrate --multiplex",
    "owner_presocket": "an older Hermes gateway is still running; once its work is done, run: hermes gateway stop, "
                       "then try again",
    "owner_service_older": "an older Hermes gateway is running as a service; once its work is done, run: "
                           "hermes gateway uninstall, then try again",
    "owner_did_not_exit": "an older Hermes gateway owns this profile and did not stop; run: hermes gateway stop",
    "owner_unreachable": "an older Hermes gateway owns this profile; run: hermes gateway stop",
}


def _install_root() -> Path:
    from hermes_constants import get_default_hermes_root
    return Path(get_default_hermes_root()).resolve()


def _identify(home: Path, timeout: float) -> tuple[Path, dict] | None:
    """``(control_home, identify payload)`` of the process answering for *home*: its own socket, or
    the default multiplexer's for a served named profile (the same order discovery uses). An owner
    without a socket is described by its records."""
    from hermes_cli.gateway_runtime_discovery import query_identify
    from hermes_cli.gateway_runtime_multiplex import multiplexer_root_for
    from hermes_cli.gateway_runtime_presocket import presocket_owner
    for control in (home, multiplexer_root_for(home)):
        if control is None:
            continue
        try:
            return control, query_identify(control, timeout=timeout)
        except (FileNotFoundError, ConnectionRefusedError):
            if (payload := presocket_owner(control)) is not None:
                return control, payload
    return None


def _same(a: Any, b: Path) -> bool:
    try:
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(b.resolve()))
    except (OSError, TypeError, ValueError):
        return False


def _within_install(home: Path, root: Path) -> bool:
    home = home.resolve()
    return home == root or (home.parent == root / "profiles")


def _verified_owner(control: Path, payload: dict) -> tuple[int, Any] | str:
    from gateway.status import _GATEWAY_KIND, _pid_exists, get_process_start_time, start_time_fingerprints_match
    protocol = payload.get("runtime_protocol")
    if type(protocol) is int and protocol > 1:
        return "owner_newer"
    if not _within_install(control, _install_root()) or not _same(payload.get("hermes_home"), control):
        return "foreign_install"
    pid, recorded = payload.get("pid"), payload.get("start_time")
    if (payload.get("kind") != _GATEWAY_KIND or type(pid) is not int or pid <= 1
            or pid in {os.getpid(), os.getppid()} or recorded is None or not _pid_exists(pid)):
        return "owner_unverified"
    current = get_process_start_time(pid)
    try:
        if current is None or not start_time_fingerprints_match(recorded, current):
            return "owner_unverified"
    except (TypeError, ValueError):
        return "owner_unverified"
    return pid, current


def _runs_cron(control: Path, pid: int) -> bool:
    """Whether *pid* is in a cron run: a row of the run ledgers of its home and the agents it serves."""
    for db in (control / "cron/executions.db", *control.glob("profiles/*/cron/executions.db")):
        try:
            with closing(connect_tracked(f"{db.as_uri()}?mode=ro", tracking_path=db, uri=True, timeout=1.0)) as conn:
                if conn.execute("SELECT 1 FROM executions WHERE pid = ? AND status IN ('claimed', 'running')",
                                (pid,)).fetchone():
                    return True
        except sqlite3.Error:
            continue  # no such file or table
    return False


def _serves_a_client(pid: int) -> bool:
    """Whether a client is connected to a port *pid* listens on: an API server run is in no record of these releases."""
    import psutil
    try:
        conns = psutil.Process(pid).net_connections("tcp")
    except psutil.Error:
        return False
    ports = {conn.laddr.port for conn in conns if conn.status == psutil.CONN_LISTEN}
    return any(conn.status == psutil.CONN_ESTABLISHED and conn.laddr.port in ports for conn in conns)


def _working(control: Path, pid: int) -> bool:
    """Whether the verified owner *pid* runs live work: its own answer, or before v0.23.0 what it leaves to see."""
    from gateway.control_socket import query_gateway_control
    from gateway.status import parse_active_agents, read_runtime_status
    work = query_gateway_control(control, "active-work")
    if work is None:
        status = read_runtime_status(control / "gateway_state.json") or {}
        work = status if status.get("pid") == pid else {}
        if _runs_cron(control, pid) or _serves_a_client(pid):
            return True
    return bool(parse_active_agents(work.get("active_agents")) or work.get("active_work"))


def _write_planned_stop(control: Path, pid: int, start_time: Any) -> None:
    """The marker ``hermes gateway stop`` writes, in the OWNER's home (it reads its own), so the old
    gateway exits as a planned stop: clean exit, ``stopped`` persisted, no supervisor revival."""
    from gateway.status import _PLANNED_STOP_MARKER_FILENAME, _utc_now_iso, _write_marker
    _write_marker(control / _PLANNED_STOP_MARKER_FILENAME, {
        "target_pid": pid, "target_start_time": start_time,
        "stopper_pid": os.getpid(), "written_at": _utc_now_iso(),
    })


def _wait_gone(pid: int, seconds: float) -> bool:
    from gateway.status import _pid_exists
    end = time.monotonic() + max(seconds, 0.0)
    while _pid_exists(pid):
        if time.monotonic() >= end:
            return False
        time.sleep(0.1)
    return True


def sessions_only_owner_replaceable(home: Path | None = None, pid: int | None = None) -> bool:
    """*home*'s gateway (*pid*, else the live one) runs ``--sessions-only`` and is idle, so a full start may
    end it. One with live work (a dashboard turn, a manual Run now), or one that cannot say, is left
    running, as ``gateway stop`` would not end it without asking: this says so and answers False."""
    from gateway.run_sessions_only import running_gateway_is_sessions_only
    from hermes_constants import get_hermes_home
    target = Path(home) if home is not None else Path(get_hermes_home())
    if not running_gateway_is_sessions_only(target, pid):
        return False
    from hermes_cli.gateway_runtime import _owner_has_live_work
    if _owner_has_live_work(target):
        print("ℹ The dashboard's sessions-only gateway has live work (a chat turn or a job), so it was left "
              "running. Start the full gateway once that work ends, or end it first: hermes gateway stop")
        return False
    return True


def retire_sessions_only_owner(home: Path | None = None, pid: int | None = None, *, seconds: float = 20.0) -> bool:
    """A full start found *home*'s gateway (*pid*, else the live one) running ``--sessions-only`` (the
    dashboard's): end it through the planned stop so the full gateway takes over. True once it is gone;
    False when no such idle gateway runs or it would not stop (the caller then reports it as running)."""
    from hermes_constants import get_hermes_home
    target = Path(home) if home is not None else Path(get_hermes_home())
    if not sessions_only_owner_replaceable(target, pid):
        return False
    print("↻ Replacing the dashboard's sessions-only gateway with the full gateway")
    return replace_incompatible_owner(target, deadline=time.monotonic() + seconds) is None


def _older_same_package(owner_exe: str | None, own_exe: str, environ: Mapping[str, str]) -> bool:
    """True when *owner_exe* runs from an older version of *own_exe*'s MSIX package family."""
    from hermes_platform.resolver.windows_package import (
        _version_key, package_full_name, same_family_packages,
    )
    own_pkg = package_full_name(own_exe, environ)
    owner_pkg = package_full_name(owner_exe, environ) if owner_exe else None
    if not own_pkg or not owner_pkg or own_pkg.casefold() == owner_pkg.casefold():
        return False
    if not same_family_packages(own_pkg, [owner_pkg]):
        return False
    own_ver = _version_key(own_pkg.split("_")[1])
    owner_ver = _version_key(owner_pkg.split("_")[1])
    return bool(own_ver and owner_ver and owner_ver < own_ver)


def owner_runs_older_package(control: Path, *, deadline: float, own_exe: str | None = None) -> bool:
    """True when the verified gateway answering *control* runs from an older version of this
    install's MSIX package family (so its bundled interpreter and tools point at an old package)."""
    from hermes_platform.resolver.windows_package import package_full_name
    exe = sys.executable if own_exe is None else own_exe
    if package_full_name(exe, os.environ) is None:
        return False
    budget = deadline - time.monotonic()
    if budget <= 0:
        return False
    try:
        found = _identify(control, timeout=min(2.0, budget))
    except (OSError, ValueError, TypeError):
        return False
    if found is None:
        return False
    resolved_control, payload = found
    verdict = _verified_owner(resolved_control, payload)
    if isinstance(verdict, str):
        return False
    pid, _start_time = verdict
    from hermes_cli.windows_package_update_gateways import _process_exe
    return _older_same_package(_process_exe(pid), exe, os.environ)


def replace_incompatible_owner(home: Path, *, deadline: float) -> str | None:
    """Stop the older-Hermes gateway answering for *home*; None once it is gone, else a refusal code
    (see :data:`REFUSAL_DETAIL`). Never starts anything: the caller's ensure loop does that."""
    from gateway.status import _PLANNED_STOP_MARKER_FILENAME, terminate_pid
    from hermes_cli.gateway_runtime_presocket import older_launchd_job, presocket_refusal, unload_launchd_job
    from hermes_cli.gateway_runtime_service import RuntimeStartError
    budget = deadline - time.monotonic()
    if budget <= 0:
        return "owner_unreachable"
    try:
        found = _identify(home, timeout=min(2.0, budget))
    except (OSError, ValueError, TypeError):  # timeout, refused/denied peer, malformed reply
        return "owner_unreachable"
    if found is None:
        return None  # it is already gone: nothing to replace
    control, payload = found
    verdict = _verified_owner(control, payload)
    if isinstance(verdict, str):
        return verdict
    pid, start_time = verdict
    if payload.get("presocket"):
        return presocket_refusal(control, payload, deadline=deadline)
    if _working(control, pid):
        return "owner_working"
    job = older_launchd_job(control, deadline=deadline)
    _write_planned_stop(control, pid, start_time)
    graceful = min(_GRACEFUL_STOP_SECONDS, max(deadline - time.monotonic() - _FORCED_STOP_SECONDS, 1.0))
    try:
        # One SIGTERM, right after the marker: an owner that has taken the marker reads a later one as unplanned.
        if not unload_launchd_job(job, pid, deadline=deadline) and os.name != "nt":
            # Windows has no SIGTERM for an asyncio loop: the marker watcher IS its graceful stop.
            terminate_pid(pid, expected_start_time=start_time)
        if _wait_gone(pid, graceful):
            return None
        terminate_pid(pid, force=True, expected_start_time=start_time)
    except RuntimeStartError:  # launchd kept its job, which would bring the owner back: leave it running
        (control / _PLANNED_STOP_MARKER_FILENAME).unlink(missing_ok=True)
        return "owner_service_older"
    except ProcessLookupError:
        return None
    except (PermissionError, OSError):
        return "owner_did_not_exit" if not _wait_gone(pid, 0) else None
    return None if _wait_gone(pid, _FORCED_STOP_SECONDS) else "owner_did_not_exit"
