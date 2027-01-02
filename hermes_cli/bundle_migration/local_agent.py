"""Stop or move what runs from the agent Hermes Light downloaded (apps/desktop/electron/local-agent/).

``python -m hermes_cli.bundle_migration.local_agent retire|adopt --store DIR`` prints one JSON line:
``{"status": "ok" | "busy" | "in-use" | "failed", "detail": str}``. DIR holds one
``<build>/agent-payload`` per build. Only gateways and services that run from there are touched, and
no saved data is.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout, suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

from agent.deadline import poll_until
from gateway.control_socket import (
    UPDATE_PAUSE_CLIENT_TIMEOUT, cancel_gateway_update_pause, pause_gateway_for_update, query_gateway_control,
)
from gateway.status import _pid_exists, get_process_start_time, live_gateway_pid_for_home
from hermes_cli._startup_fast import project_root_str
from hermes_cli.bundle_migration._paths import _profile_homes
from hermes_cli.bundle_migration.local_agent_services import (
    PAYLOAD, Refused, ServiceManager, Status, Unit, service_manager,
)
from hermes_cli.bundle_migration.profile_wrappers import _inside, _parse_generated, _render, _replace_atomically
from hermes_cli.data_cleanup_holders import _refuse_cron_writers
from hermes_cli.update_cmd_drain_report import describe_active_work_unit
from hermes_constants import get_default_hermes_root, get_real_home
from terminal_backends.local import build_subprocess_env

_IDLE_WAIT_S = 10.0
_EXIT_WAIT_S = 60.0
# Children of a stopped gateway and short-lived CLI probes take a moment to go.
_SETTLE_S = 6.0


@dataclass(frozen=True)
class Gateway:
    profile: str
    home: Path
    pid: int
    born: int | None

    def gone(self) -> bool:
        return not _pid_exists(self.pid) or get_process_start_time(self.pid) != self.born


def _exe(pid: int) -> Path | None:
    with suppress(psutil.Error, OSError):
        return Path(psutil.Process(pid).exe().removesuffix(" (deleted)"))
    return None


def _gateways(root: Path, under: Path) -> list[Gateway]:
    found: dict[int, Gateway] = {}
    for profile, home in _profile_homes(root):
        pid = live_gateway_pid_for_home(home)
        exe = _exe(pid) if pid else None
        if pid and exe and pid not in found and _inside(exe, under):
            found[pid] = Gateway(profile, home, pid, get_process_start_time(pid))
    return list(found.values())


def _work(gateway: Gateway) -> list[str]:
    answer = query_gateway_control(gateway.home, "active-work", timeout=8.0)
    if not answer or answer.get("pid") != gateway.pid:
        if gateway.gone():
            return []
        raise Refused("busy", f"The gateway of {gateway.home} did not say whether it is working")
    units = [describe_active_work_unit(unit, gateway.home) for unit in answer.get("active_work") or []
             if isinstance(unit, dict)]
    count = int(answer.get("active_agents") or 0)
    return units or ([f"{count} active agent run(s)"] if count else [])


def _refuse_work(gateways: list[Gateway]) -> None:
    for gateway in gateways:
        if work := _work(gateway):
            raise Refused("busy", "; ".join(work))


def _refuse_cron(root: Path) -> None:
    for _profile, home in _profile_homes(root):
        try:
            _refuse_cron_writers(home)
        except RuntimeError as error:
            raise Refused("busy", str(error)) from error


def _own_processes(pid: int, store: Path) -> set[int]:
    """*pid*, what it started, and the launchers in *store* that wait for it (``hermes.exe`` on Windows)."""
    found = {pid}
    with suppress(psutil.Error):
        proc = psutil.Process(pid)
        found.update(child.pid for child in proc.children(recursive=True))
        for parent in proc.parents():
            exe = _exe(parent.pid)
            if not exe or not _inside(exe, store):
                break
            found.add(parent.pid)
    return found


def _holders(store: Path, gateways: list[Gateway]) -> list[str]:
    """Processes running from *store* that stopping *gateways* would not end."""
    expected = {os.getpid()}.union(*(_own_processes(pid, store) for pid in (os.getpid(), *(g.pid for g in gateways))))
    held = []
    for proc in psutil.process_iter():
        exe = None if proc.pid in expected else _exe(proc.pid)
        if exe and _inside(exe, store):
            held.append(f"{exe.name} (PID {proc.pid})")
    return held


def _refuse_holders(store: Path, root: Path | None = None) -> None:
    """*root*: spare its gateways, read afresh each time because one may still be starting."""
    held: list[str] = []

    def settled() -> bool:
        held[:] = _holders(store, _gateways(root, store) if root else [])
        return not held

    if not poll_until(settled, _SETTLE_S, 0.25):
        raise Refused("in-use", f"Still running from {store}: {', '.join(held)}")


def _exit_when_idle(gateway: Gateway) -> None:
    """The gateway itself closes admission at an idle moment, so no turn starts between check and stop."""
    if gateway.gone():
        return
    ack = pause_gateway_for_update(gateway.home, timeout=UPDATE_PAUSE_CLIENT_TIMEOUT)
    if not ack or ack.get("pid") != gateway.pid:
        if gateway.gone():
            return
        raise Refused("busy", f"The gateway of {gateway.home} did not agree to stop")
    if ack.get("waiting_on"):
        _withdraw(gateway)
    if poll_until(gateway.gone, _IDLE_WAIT_S, 0.1):
        return
    _withdraw(gateway)
    if not poll_until(gateway.gone, _EXIT_WAIT_S, 0.2):
        raise Refused("failed", f"The gateway of {gateway.home} did not exit")


def _withdraw(gateway: Gateway) -> None:
    """Take the request back and refuse, unless the gateway has already begun to exit."""
    answer = cancel_gateway_update_pause(gateway.home, timeout=UPDATE_PAUSE_CLIENT_TIMEOUT) or {}
    if answer.get("cancelled") or answer.get("plan_restored"):
        raise Refused("busy", "; ".join(_work(gateway)) or f"The gateway of {gateway.home} is still working")


def _wrappers(store: Path) -> list[tuple[Path, str, Path, str]]:
    """Generated profile aliases in ~/.local/bin that exec a launcher under *store*."""
    found = []
    directory = Path(get_real_home()) / ".local" / "bin"
    for path in sorted(directory.iterdir()) if directory.is_dir() else []:
        with suppress(OSError, UnicodeDecodeError):
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
                continue
            text = path.read_text(encoding="utf-8-sig")
            parsed = _parse_generated(text)
            if parsed and Path(parsed[0]).is_absolute() and _inside(Path(parsed[0]), store):
                found.append((path, text, Path(parsed[0]), parsed[1]))
    return found


def _remove_launchers(services: ServiceManager, units: list[Unit], store: Path) -> None:
    disabled: list[tuple[Unit, str]] = []
    removed: list[tuple[Path, bytes, int]] = []
    try:
        # Keep every service definition until all disables have succeeded. A failed
        # disable can itself have removed the links before systemd refused to reload.
        for unit in units:
            if login_start := services.login_start(unit):
                disabled.append((unit, login_start))
                services.disable(unit, login_start)
        paths = [path for unit in units for path in unit.files]
        paths.extend(path for path, *_ in _wrappers(store))
        for path in paths:
            content, mode = path.read_bytes(), path.stat().st_mode & 0o777
            path.unlink()
            removed.append((path, content, mode))
        if units:
            services.reload()
        # Commit removal here, while a read-only store can still trigger rollback.
        (store / "agent.json").unlink(missing_ok=True)
    except (Refused, OSError):
        for path, content, mode in removed:
            with suppress(OSError):
                with path.open("xb") as file:
                    file.write(content)
                path.chmod(mode)
        if removed and units:
            with suppress(Refused):
                services.reload()
        for unit, login_start in disabled:
            with suppress(Refused, OSError):
                services.enable(unit, login_start)
        raise


def retire(store: Path, root: Path) -> None:
    """Stop every gateway and remove every service that runs from *store*, or refuse and keep them."""
    services = service_manager()
    services.refuse_system_service(store, root)
    units = services.find(store, root)
    _refuse_holders(store, root)
    gateways = _gateways(root, store)
    _refuse_work(gateways)
    _refuse_cron(root)
    stopped: list[Gateway] = []
    try:
        for gateway in gateways:
            _exit_when_idle(gateway)
            stopped.append(gateway)
            for unit in units:
                if unit.serves(gateway.home, root):
                    services.stop(unit)  # before its manager relaunches the gateway
        for unit in units:
            if not any(unit.serves(gateway.home, root) for gateway in stopped):
                services.stop(unit)
        _refuse_holders(store)  # nothing is deleted yet
        _remove_launchers(services, units, store)
    except (Refused, OSError):
        for gateway in stopped:
            _start_again(services, gateway, units, root)
        raise


def _start_again(services: ServiceManager, gateway: Gateway, units: list[Unit], root: Path) -> None:
    """Bring back what a refused removal stopped. The refusal is what the user needs to hear."""
    started = False
    for unit in units:
        if unit.serves(gateway.home, root):
            with suppress(Refused):
                started = services.start(unit) or started
    with suppress(Refused, OSError):
        if not started and not live_gateway_pid_for_home(gateway.home):
            _ensure(gateway, root)


def _restart_when_idle(gateway: Gateway, root: Path) -> None:
    _gateway_cli(gateway, root, "restart", "--when-idle", "--detach")


def _ensure(gateway: Gateway, root: Path) -> None:
    _gateway_cli(gateway, root, "ensure", "--json", "--no-replace")


def _gateway_cli(gateway: Gateway, root: Path, *verb: str) -> None:
    env = build_subprocess_env(
        scrub_secrets=False, inherit_profile_home=False, extra={"HERMES_HOME": str(root)},
    )
    env.pop("HERMES_PROFILE", None)
    command = [sys.executable, "-P", "-m", "hermes_cli.main", "--profile", gateway.profile,
               "gateway", *verb]
    try:
        done = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=150, check=False)
    except subprocess.TimeoutExpired as error:
        raise Refused("failed", f"gateway {verb[0]} for {gateway.home} timed out") from error
    if done.returncode != 0:
        raise Refused("failed", (done.stderr or done.stdout).strip()[-500:] or f"gateway {verb[0]} exited {done.returncode}")


def adopt(store: Path, root: Path, current: Path) -> None:
    """Move services, aliases and running gateways from other builds in *store* to *current*."""
    build, services = current.parent.name, service_manager()
    old = [gateway for gateway in _gateways(root, store) if (exe := _exe(gateway.pid)) and not _inside(exe, current)]
    services.move(services.find(store, root), store, build, {gateway.home.resolve() for gateway in old})
    for path, text, exe, profile in _wrappers(store):
        relative = exe.resolve().relative_to(store.resolve()).parts
        if relative[0] != build:
            _replace_atomically(path, text, _render(str(store / build / Path(*relative[1:])), profile))
    for gateway in old:
        _restart_when_idle(gateway, root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local_agent")
    parser.add_argument("command", choices=["retire", "adopt"])
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args(argv)
    current = Path(project_root_str()).resolve().parent
    store = args.store.absolute()
    root = get_default_hermes_root()
    status: Status = "ok"
    detail = ""
    try:
        if current.name != PAYLOAD or current.parent.parent != store.resolve():
            raise Refused("failed", f"{current} is not a build in {store}")
        with redirect_stdout(sys.stderr):
            if args.command == "retire":
                retire(store, root)
            else:
                adopt(store, root, current)
    except Refused as refusal:
        status, detail = refusal.status, str(refusal)
    except (OSError, RuntimeError, ValueError) as error:
        status, detail = "failed", str(error)
    print(json.dumps({"status": status, "detail": detail}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
