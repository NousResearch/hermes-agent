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
- one without a control socket that nothing of this version would replace (``presocket_refusal``).
"""
from __future__ import annotations

from contextlib import closing
import os
import sqlite3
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
    "owner_service_older": "an older Hermes gateway's service would start it again; run: hermes gateway uninstall",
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


# The run ledger of releases since v2026.7.20 names the process of each cron run.
_RUNS_NOW = "SELECT COUNT(*) FROM executions WHERE pid = ? AND status IN ('claimed', 'running')"
_RAN_AT = """SELECT COUNT(*) FROM executions
             WHERE pid = ? AND julianday(?) BETWEEN julianday(claimed_at) AND julianday(finished_at)"""
# An older one shows only the runs that have an agent: the session is open, and gets its title as the run ends.
_OPEN_CRON_SESSIONS = r"""SELECT COUNT(*) FROM sessions
                          WHERE started_at > ? AND id LIKE 'cron\_%' ESCAPE '\' AND ended_at IS NULL AND title IS NULL"""


def _count(db: Path, query: str, *values: Any) -> int:
    try:
        with closing(connect_tracked(f"{db.as_uri()}?mode=ro", tracking_path=db, uri=True, timeout=1.0)) as conn:
            return conn.execute(query, values).fetchone()[0]
    except sqlite3.Error:
        return 0  # no such file or table


def _count_cron_runs(control: Path, query: str, *values: Any) -> int:
    """Over the ledgers of the gateway's own home and of the agents it serves."""
    ledgers = control / "cron/executions.db", *control.glob("profiles/*/cron/executions.db")
    return sum(_count(ledger, query, *values) for ledger in ledgers)


def _open_cron_sessions(control: Path) -> int:
    try:
        booted = (control / "gateway.pid").stat().st_mtime
    except OSError:
        return 0
    return _count(control / "state.db", _OPEN_CRON_SESSIONS, booted)  # one opened earlier is a crash's


def _working(control: Path, pid: int) -> bool:
    """Whether the verified owner *pid* runs live work. Releases before v0.23.0 cannot be asked, so their records
    answer. The count in the status record is written only when a chat turn starts or ends: its age says nothing,
    and the cron jobs of that moment are in it (since v2026.7.20) while later ones are not."""
    from gateway.control_socket import query_gateway_control
    from gateway.status import parse_active_agents, read_runtime_status
    work = query_gateway_control(control, "active-work")
    if work is not None:
        return bool(parse_active_agents(work.get("active_agents")) or work.get("active_work"))
    if _count_cron_runs(control, _RUNS_NOW, pid) or _open_cron_sessions(control):
        return True
    status = read_runtime_status(control / "gateway_state.json") or {}
    if status.get("pid") != pid:
        return False
    over = _count_cron_runs(control, _RAN_AT, pid, status.get("updated_at"))
    return parse_active_agents(status.get("active_agents")) > over or bool(status.get("active_work"))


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


def replace_incompatible_owner(home: Path, *, deadline: float) -> str | None:
    """Stop the older-Hermes gateway answering for *home*; None once it is gone, else a refusal code
    (see :data:`REFUSAL_DETAIL`). Never starts anything: the caller's ensure loop does that. Raises
    ``RuntimeStartError`` when the service of an owner without a control socket would refuse that start."""
    from gateway.status import terminate_pid
    from hermes_cli.gateway_runtime_presocket import older_launchd_job, presocket_refusal, unload_launchd_job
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
    if _working(control, pid):
        return "owner_working"
    marked = start_time
    if payload.get("presocket"):
        if refusal := presocket_refusal(control, payload, deadline=deadline):
            return refusal
        # It compares the marker's start time with its own reading exactly, and on macOS that reading moves
        # when the wall clock is stepped: a mismatch turns the planned stop into a crash (exit 1). Without
        # one, the PID and the marker's short TTL decide (releases since v2026.6.5).
        marked = None
    job = older_launchd_job(control, deadline=deadline)
    _write_planned_stop(control, pid, marked)
    graceful = min(_GRACEFUL_STOP_SECONDS, max(deadline - time.monotonic() - _FORCED_STOP_SECONDS, 1.0))
    try:
        # One SIGTERM, right after the marker: an owner that has taken the marker reads a later one as unplanned.
        if not unload_launchd_job(job, pid, deadline=deadline) and os.name != "nt":
            # Windows has no SIGTERM for an asyncio loop: the marker watcher IS its graceful stop.
            terminate_pid(pid, expected_start_time=start_time)
        if _wait_gone(pid, graceful):
            return None
        terminate_pid(pid, force=True, expected_start_time=start_time)
    except ProcessLookupError:
        return None
    except (PermissionError, OSError):
        return "owner_did_not_exit" if not _wait_gone(pid, 0) else None
    return None if _wait_gone(pid, _FORCED_STOP_SECONDS) else "owner_did_not_exit"
