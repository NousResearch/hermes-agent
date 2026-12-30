"""Persistence spines: how a mission's supervisor stays alive.

* systemd (default) — user unit, ``Restart=on-failure``; survives reboots
  when lingering is enabled; sleep leaves the unit inactive.
* daemon — detached process with an identity-verified pidfile.
* tmux — supervisor inside an attachable tmux session; live view, no
  reboot survival.

All spines run the same entry point: ``hermes mission supervise <dir>``.
The successfully activated spine (and the arguments that launched it) is
recorded in ``run/spine.json``; ``wake`` only ever restarts that exact
configuration, and ``stop`` knows what to stop.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import subprocess
import time
from pathlib import Path

from hermes_cli.mission.store import MissionStore

RESTART_SEC = 10


def supervise_argv(store: MissionStore, extra: list[str]) -> list[str]:
    """The installation-aware argv that runs this mission's supervisor."""
    from hermes_cli.chat_launch import hermes_command

    return hermes_command(["mission", "supervise", str(store.root), *extra])


def unit_name(store: MissionStore) -> str:
    """Unit name unique to this mission directory (not just its basename)."""
    import hashlib

    digest = hashlib.sha256(str(store.root).encode()).hexdigest()[:8]
    return f"hermes-mission-{store.root.name}-{digest}.service"


def tmux_session_name(store: MissionStore) -> str:
    import hashlib

    digest = hashlib.sha256(str(store.root).encode()).hexdigest()[:8]
    return f"hermes-mission-{store.root.name}-{digest}"


# --- spine.json ------------------------------------------------------------
def spine_record(store: MissionStore) -> dict | None:
    try:
        return json.loads((store.run / "spine.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _save_spine(store: MissionStore, spine: str, extra: list[str], handle: str) -> None:
    (store.run / "spine.json").write_text(
        json.dumps(
            {
                "spine": spine,
                "extra": extra,
                "handle": handle,  # unit name / tmux session
                "mission_dir": str(store.root),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _clear_spine(store: MissionStore) -> None:
    (store.run / "spine.json").unlink(missing_ok=True)


def _run_checked(argv: list[str], what: str) -> None:
    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{what} failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:400]} — fix the reported cause and retry"
        )


# --- systemd ---------------------------------------------------------------
def write_systemd_unit(store: MissionStore, extra: list[str]) -> Path:
    unit_dir = store.user_units_dir()
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_path = unit_dir / unit_name(store)
    exec_start = shlex.join(supervise_argv(store, extra))
    unit_path.write_text(
        "[Unit]\n"
        f"Description=Hermes mission supervisor — {store.root.name}\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_start}\n"
        f"WorkingDirectory={store.root}\n"
        "Restart=on-failure\n"
        f"RestartSec={RESTART_SEC}\n"
        "TimeoutStopSec=30\n\n"
        "[Install]\n"
        "WantedBy=default.target\n",
        encoding="utf-8",
    )
    return unit_path


def start_systemd(store: MissionStore, extra: list[str]) -> str:
    write_systemd_unit(store, extra)
    _run_checked(["systemctl", "--user", "daemon-reload"], "systemctl daemon-reload")
    _run_checked(
        ["systemctl", "--user", "enable", unit_name(store)],
        "systemctl enable",
    )
    # restart (not enable --now) so a unit that is already running with
    # stale settings relaunches with the settings just written.
    _run_checked(
        ["systemctl", "--user", "restart", unit_name(store)],
        "systemctl restart",
    )
    # Persist the spine only after activation succeeded.
    _save_spine(store, "systemd", extra, unit_name(store))
    return unit_name(store)


def stop_systemd(store: MissionStore) -> bool:
    """Stop the unit; confirm it actually stopped (not just that the
    command returned)."""
    subprocess.run(
        ["systemctl", "--user", "stop", unit_name(store)],
        capture_output=True,
        timeout=60,
        check=False,
    )
    probe = subprocess.run(
        ["systemctl", "--user", "is-active", unit_name(store)],
        capture_output=True,
        timeout=30,
        check=False,
        text=True,
    )
    return probe.stdout.strip() in ("inactive", "failed") and probe.returncode != 0


def systemd_status(store: MissionStore) -> str:
    proc = subprocess.run(
        ["systemctl", "--user", "is-active", unit_name(store)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.stdout.strip() or proc.stderr.strip()


# --- daemon -----------------------------------------------------------------
def _pidfile_entry(store: MissionStore) -> dict | None:
    try:
        return json.loads((store.run / "pid").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _write_pidfile(store: MissionStore, pid: int, birth: float | None) -> None:
    (store.run / "pid").write_text(
        json.dumps({"pid": pid, "birth": birth}) + "\n", encoding="utf-8"
    )


def daemon_pid(store: MissionStore) -> int | None:
    """The live daemon supervisor's pid, verified by birth time and argv.

    A bare ``/proc/<pid>`` check mistakes recycled pids for the supervisor;
    identity is pid + process birth + the supervise argv marker.
    """
    entry = _pidfile_entry(store)
    if not entry:
        return None
    pid = entry.get("pid")
    if not isinstance(pid, int):
        return None
    try:
        import psutil
    except ImportError:
        return None
    birth = entry.get("birth")
    if not isinstance(birth, (int, float)):
        return None  # identity without a verified birth is not trustworthy
    try:
        proc = psutil.Process(pid)
        if not proc.is_running():
            return None
        if proc.create_time() != birth:
            return None  # recycled pid
        # exact argv-token match (never substrings: a foreign process must
        # not be mistaken for the supervisor) AND this mission's root: a
        # supervisor serving a different mission directory is foreign here.
        argv = proc.cmdline()
        if "mission" not in argv or "supervise" not in argv:
            return None
        if str(store.root) not in argv:
            return None
        return pid
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def start_daemon(store: MissionStore, extra: list[str]) -> int:
    live = daemon_pid(store)
    if live is not None:
        return live  # already running
    log_fh = (store.run / "supervisor.log").open("a", encoding="utf-8")
    proc = subprocess.Popen(
        supervise_argv(store, extra),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        # detached-spawn: ok — daemon spine: the supervisor must outlive the CLI launcher; lifecycle pinned by run/pid, stopped via `hermes mission stop`
        start_new_session=True,
    )
    birth = None
    with contextlib.suppress(Exception):
        import psutil

        birth = psutil.Process(proc.pid).create_time()
    _write_pidfile(store, proc.pid, birth)
    time.sleep(1)
    if proc.poll() is not None:
        (store.run / "pid").unlink(missing_ok=True)
        raise RuntimeError(
            f"mission supervisor exited immediately (rc={proc.returncode}) — "
            f"see {store.run / 'supervisor.log'} for the cause"
        )
    _save_spine(store, "daemon", extra, "")
    return proc.pid


def stop_daemon(store: MissionStore) -> bool:
    """Stop the daemon supervisor: TERM, verified wait, KILL fallback.

    The pidfile stays until the end, and signaling is gated on the SAME
    identity check ``daemon_pid`` uses (pid + birth + argv): an
    untrustworthy identity is never signaled, and the pidfile is kept with
    a reported failure when death cannot be confirmed.
    """
    entry = _pidfile_entry(store)
    birth = entry.get("birth") if entry else None
    pid = daemon_pid(store)  # full identity verification
    if pid is None:
        # not verifiably ours (dead, recycled, or unreachable): never
        # signal; keep the pidfile for inspection
        return False
    import os
    import signal as signal_module

    def status() -> str:
        """Three-way probe: "dead" (verifiably gone: no such process, or an
        exited zombie), "gone" (the pid lives but no longer carries OUR
        identity — recycled), or "ours" (still verifiably this supervisor).
        Unreachable state (AccessDenied) is "unknown" — never conflated
        with death."""
        import psutil

        try:
            proc = psutil.Process(pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                return "dead"
            # pid alive: is it still OUR process (birth + argv)?
            if birth is None or proc.create_time() != birth:
                return "gone"
            argv = proc.cmdline()
            if "mission" not in argv or "supervise" not in argv:
                return "gone"
            if str(store.root) not in argv:
                return "gone"
            return "ours"
        except psutil.NoSuchProcess:
            return "dead"
        except psutil.AccessDenied:
            return "unknown"

    stopped = False
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal_module.SIGTERM)
    for _ in range(30):
        probe = status()
        if probe in ("dead", "gone"):
            # verifiably gone, or the pid changed hands (recycled): either
            # way the supervisor we targeted is dead — never signal again
            stopped = True
            break
        if probe == "unknown":
            # unreachable identity (e.g. AccessDenied): death NOT confirmed
            break
        time.sleep(1)
    if not stopped:
        # only a process that is STILL verifiably ours may receive SIGKILL
        if status() == "ours":
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal_module.SIGKILL)
            for _ in range(10):
                probe = status()
                if probe in ("dead", "gone"):
                    stopped = True
                    break
                if probe == "unknown":
                    break
                time.sleep(1)
    if stopped:
        (store.run / "pid").unlink(missing_ok=True)
        return True
    # death unconfirmed: keep the pidfile so the operator can investigate
    return False


# --- tmux ---------------------------------------------------------------------
def start_tmux(store: MissionStore, extra: list[str]) -> str:
    from hermes_platform.resolver import locate_command

    tmux = locate_command("tmux").command
    if not tmux:
        raise RuntimeError(
            "tmux is not installed — install it or use the systemd/daemon spine instead"
        )
    name = tmux_session_name(store)
    proc = subprocess.run(
        [*tmux, "has-session", "-t", name],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode == 0:
        return name
    exec_cmd = shlex.join(supervise_argv(store, extra))
    _run_checked(
        [
            *tmux,
            "new-session",
            "-d",
            "-s",
            name,
            "-c",
            str(store.root),
            f"exec {exec_cmd}",
        ],
        "tmux new-session",
    )
    _save_spine(store, "tmux", extra, name)
    return name


def stop_tmux(store: MissionStore) -> bool:
    """Kill the session; confirm it is gone."""
    from hermes_platform.resolver import locate_command

    tmux = locate_command("tmux").command
    if not tmux:
        return False
    kill = subprocess.run(
        [*tmux, "kill-session", "-t", tmux_session_name(store)],
        capture_output=True,
        timeout=30,
        check=False,
        text=True,
    )
    if kill.returncode == 0:
        return True  # the kill itself succeeded
    probe = subprocess.run(
        [*tmux, "has-session", "-t", tmux_session_name(store)],
        capture_output=True,
        timeout=30,
        check=False,
        text=True,
    )
    # A failing probe proves absence only when it says so: "can't find
    # session". A permission error or a dead server is UNKNOWN, not gone.
    return probe.returncode != 0 and "can't find session" in (probe.stderr or "")


def stop(store: MissionStore) -> bool:
    """Stop whichever spine this mission runs (per run/spine.json).

    Returns True only for a confirmed stop. The spine record is cleared ONLY
    on success: a refused or unconfirmed daemon stop keeps it (and the
    pidfile) so the operator can investigate.
    """
    record = spine_record(store)
    spine = record.get("spine") if record else None
    if spine == "systemd":
        confirmed = stop_systemd(store)
    elif spine == "tmux":
        confirmed = stop_tmux(store)
    elif spine == "daemon":
        confirmed = stop_daemon(store)
    else:
        # Unknown/missing record: try each, best effort.
        confirmed = stop_systemd(store) and stop_tmux(store) and stop_daemon(store)
    if confirmed:
        _clear_spine(store)
    return confirmed
