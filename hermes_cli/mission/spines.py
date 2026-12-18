"""Persistence spines: how a mission's supervisor stays alive.

* systemd (default) — user unit, ``Restart=on-failure``; survives reboots
  when lingering is enabled; sleep leaves the unit inactive.
* daemon — detached process with a pidfile; simplest, no dependencies.
* tmux — supervisor inside an attachable tmux session; live view, no
  reboot survival.

All spines run the same entry point: ``hermes mission supervise <dir>``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

from hermes_cli.mission.store import MissionStore

RESTART_SEC = 10


def _hermes_bin() -> str:
    resolved = shutil.which("hermes")
    if resolved:
        return resolved
    return str(Path(sys.argv[0]).resolve())


def unit_name(store: MissionStore) -> str:
    return f"hermes-mission-{store.root.name}.service"


def supervise_argv(store: MissionStore, extra: list[str]) -> list[str]:
    return [_hermes_bin(), "mission", "supervise", str(store.root), *extra]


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
    exec_start = " ".join(supervise_argv(store, extra))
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
        ["systemctl", "--user", "enable", "--now", unit_name(store)],
        "systemctl enable --now",
    )
    return unit_name(store)


def stop_systemd(store: MissionStore) -> None:
    subprocess.run(
        ["systemctl", "--user", "stop", unit_name(store)],
        capture_output=True,
        timeout=60,
        check=False,
    )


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
def start_daemon(store: MissionStore, extra: list[str]) -> int:
    pidfile = store.run / "pid"
    if pidfile.exists():
        try:
            pid = int(pidfile.read_text(encoding="utf-8-sig").strip())
            if Path(f"/proc/{pid}").exists():
                return pid  # already running
        except (ValueError, OSError):
            pass
    log_fh = (store.run / "supervisor.log").open("a", encoding="utf-8")
    proc = subprocess.Popen(
        supervise_argv(store, extra),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        # detached-spawn: ok — daemon spine: the supervisor must outlive the CLI launcher; lifecycle pinned by run/pid, stopped via `hermes mission stop`
        start_new_session=True,
    )
    pidfile.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(1)
    if proc.poll() is not None:
        raise RuntimeError(
            f"mission supervisor exited immediately (rc={proc.returncode}) — "
            f"see {store.run / 'supervisor.log'} for the cause"
        )
    return proc.pid


def stop_daemon(store: MissionStore) -> bool:
    pidfile = store.run / "pid"
    if not pidfile.exists():
        return False
    try:
        pid = int(pidfile.read_text(encoding="utf-8-sig").strip())
    except ValueError:
        pidfile.unlink(missing_ok=True)
        return False
    try:
        proc_path = Path(f"/proc/{pid}")
        if proc_path.exists():
            import os

            os.kill(pid, 15)
            for _ in range(30):
                if not proc_path.exists():
                    break
                time.sleep(1)
            if proc_path.exists():
                os.kill(pid, 9)
    finally:
        pidfile.unlink(missing_ok=True)
    return True


# --- tmux ---------------------------------------------------------------------
def tmux_session_name(store: MissionStore) -> str:
    return f"hermes-mission-{store.root.name}"


def start_tmux(store: MissionStore, extra: list[str]) -> str:
    if shutil.which("tmux") is None:
        raise RuntimeError(
            "tmux is not installed — install it or use the systemd/daemon spine instead"
        )
    name = tmux_session_name(store)
    proc = subprocess.run(
        ["tmux", "has-session", "-t", name],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode == 0:
        return name
    exec_cmd = " ".join(supervise_argv(store, extra))
    _run_checked(
        [
            "tmux",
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
    return name


def stop_tmux(store: MissionStore) -> None:
    subprocess.run(
        ["tmux", "kill-session", "-t", tmux_session_name(store)],
        capture_output=True,
        timeout=30,
        check=False,
    )
