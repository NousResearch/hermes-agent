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
import re
import subprocess
import sys
from typing import Literal

import psutil

from agent.deadline import poll_until
from gateway.control_socket import (
    UPDATE_PAUSE_CLIENT_TIMEOUT, cancel_gateway_update_pause, pause_gateway_for_update, query_gateway_control,
)
from gateway.status import _pid_exists, get_process_start_time, live_gateway_pid_for_home
from hermes_cli import gateway as gw
from hermes_cli._startup_fast import project_root_str
from hermes_cli.bundle_migration._paths import _profile_homes
from hermes_cli.bundle_migration.profile_wrappers import _inside, _parse_generated, _render, _replace_atomically
from hermes_cli.bundle_migration.services import _parse_systemd_hermes_home, _service_belongs_to_home
from hermes_cli.data_cleanup_holders import _refuse_cron_writers
from hermes_cli.gateway_bundled_env import systemd_literal, systemd_quoted
from hermes_cli.gateway_systemd_unit_text import unit_text_values
from hermes_cli.update_cmd_drain_report import describe_active_work_unit
from hermes_constants import get_default_hermes_root, get_real_home
from terminal_backends.local import build_subprocess_env
from utils.files import atomic_write_text

Status = Literal["ok", "busy", "in-use", "failed"]
_PAYLOAD = "agent-payload"
_IDLE_WAIT_S = 10.0
_EXIT_WAIT_S = 60.0
# Children of a stopped gateway and short-lived CLI probes take a moment to go.
_SETTLE_S = 6.0


class Refused(Exception):
    def __init__(self, status: Status, detail: str):
        super().__init__(detail)
        self.status = status


@dataclass(frozen=True)
class Gateway:
    profile: str
    home: Path
    pid: int
    born: int | None

    def gone(self) -> bool:
        return not _pid_exists(self.pid) or get_process_start_time(self.pid) != self.born


@dataclass(frozen=True)
class Unit:
    path: Path
    text: str
    home: Path | None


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


def _runs_from(text: str, under: Path) -> bool:
    return any(value.startswith("/") and _inside(Path(value), under) for value in unit_text_values(text))


def _units(directory: Path, under: Path, root: Path) -> list[Unit]:
    units = []
    for path in sorted(directory.glob("hermes-gateway*.service")):
        if path.is_symlink() or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if not _runs_from(text, under):
            continue
        home = _parse_systemd_hermes_home(text)
        if not _service_belongs_to_home(home, root, platform="linux"):
            raise Refused("in-use", f"{path} runs this agent for another Hermes home ({home})")
        units.append(Unit(path, text, home))
    return units


def _systemctl(*args: str, timeout: float = 30.0) -> str:
    try:
        done = gw._run_systemctl(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 stdin=subprocess.DEVNULL, timeout=timeout, check=False)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        raise Refused("failed", f"systemctl {' '.join(args)}: {error}") from error
    result = done.stdout.strip()
    # is-enabled returns a nonzero exit status for an installed but disabled service.
    if done.returncode != 0 and not (args[0] == "is-enabled" and result == "disabled"):
        raise Refused("failed", f"systemctl {' '.join(args)}: {done.stderr.strip() or done.returncode}")
    return result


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


def _holders(store: Path, gateways: list[Gateway]) -> list[str]:
    """Processes running from *store* that stopping *gateways* would not end."""
    expected = {os.getpid()}
    for gateway in gateways:
        expected.add(gateway.pid)
        with suppress(psutil.Error):
            expected.update(child.pid for child in psutil.Process(gateway.pid).children(recursive=True))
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


def _remove_launchers(units: list[Unit], store: Path) -> None:
    disabled: list[tuple[str, ...]] = []
    removed: list[tuple[Path, bytes, int]] = []
    try:
        # Keep every service definition until all disables have succeeded. A failed
        # disable can itself have removed the links before systemd refused to reload.
        for unit in units:
            name = unit.path.name
            state = _systemctl("is-enabled", name)
            if state in ("enabled", "enabled-runtime"):
                args = ("--runtime", name) if state == "enabled-runtime" else (name,)
                disabled.append(args)
                _systemctl("disable", *args)
        paths = [unit.path for unit in units]
        paths.extend(path for path, *_ in _wrappers(store))
        for path in paths:
            content, mode = path.read_bytes(), path.stat().st_mode & 0o777
            path.unlink()
            removed.append((path, content, mode))
        if units:
            _systemctl("daemon-reload")
        # Commit removal here, while a read-only store can still trigger rollback.
        (store / "agent.json").unlink(missing_ok=True)
    except (Refused, OSError):
        for path, content, mode in removed:
            with suppress(OSError), path.open("xb") as file:
                os.fchmod(file.fileno(), mode)
                file.write(content)
        if removed and units:
            with suppress(Refused):
                _systemctl("daemon-reload")
        for args in disabled:
            with suppress(Refused):
                if _systemctl("is-enabled", args[-1]) == "disabled":
                    _systemctl("enable", *args)
        raise


def retire(store: Path, root: Path) -> None:
    """Stop every gateway and remove every service that runs from *store*, or refuse and keep them."""
    if system := _units(gw._SYSTEM_UNIT_DIR, store, root):
        raise Refused("in-use", f"The system service {system[0].path} runs this agent; remove it with sudo first")
    units = _units(gw.user_systemd_unit_dir(), store, root)
    _refuse_holders(store, root)
    gateways = _gateways(root, store)
    _refuse_work(gateways)
    _refuse_cron(root)
    stopped: list[Unit] = []
    exited: list[Gateway] = []
    try:
        for gateway in gateways:
            _exit_when_idle(gateway)
            own = [unit for unit in units if (unit.home or root).resolve() == gateway.home.resolve()]
            if not own:
                exited.append(gateway)
            for unit in own:
                stopped.append(unit)
                _systemctl("stop", unit.path.name, timeout=90.0)  # before systemd relaunches it
        for unit in units:
            if unit not in stopped:
                _systemctl("stop", unit.path.name, timeout=90.0)
        _refuse_holders(store)  # nothing is deleted yet
        _remove_launchers(units, store)
    except (Refused, OSError):
        for unit in stopped:
            with suppress(Refused):  # the refusal is what the user needs to hear
                _systemctl("start", unit.path.name, timeout=90.0)
        for gateway in exited:
            with suppress(Refused, OSError):
                if not live_gateway_pid_for_home(gateway.home):
                    _ensure(gateway, root)
        raise


def _spellings(path: str) -> list[str]:
    quoted = systemd_quoted(path)[1:-1]
    return list(dict.fromkeys([quoted.replace("$", "$$"), quoted, systemd_literal(path), path]))


def moved_unit(text: str, store: Path, build: str) -> str:
    """*text* with every path into another build of *store* pointed at *build*."""
    for spelling in dict.fromkeys(s for at in (store, store.resolve()) for s in _spellings(str(at))):
        text = re.sub(re.escape(spelling) + rf"/[^/\s\"':]+/{_PAYLOAD}", lambda _m, s=spelling: f"{s}/{build}/{_PAYLOAD}",
                      text)
    return text


def _move_units(store: Path, root: Path, build: str) -> None:
    units = [(unit, moved_unit(unit.text, store, build)) for unit in _units(gw.user_systemd_unit_dir(), store, root)]
    units = [(unit, text) for unit, text in units if text != unit.text]
    if not units:
        return
    gw._prepare_service_launcher()  # a fresh build has no private launcher yet
    for unit, text in units:
        atomic_write_text(unit.path, text, preserve_mode=True)
    try:
        _systemctl("daemon-reload")
    except Refused:
        for unit, _text in units:  # the next attempt must see the move as still owed
            atomic_write_text(unit.path, unit.text, preserve_mode=True)
        raise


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
    build = current.parent.name
    _move_units(store, root, build)
    for path, text, exe, profile in _wrappers(store):
        relative = exe.resolve().relative_to(store.resolve()).parts
        if relative[0] != build:
            _replace_atomically(path, text, _render(str(store / build / Path(*relative[1:])), profile))
    for gateway in _gateways(root, store):
        exe = _exe(gateway.pid)
        if exe and not _inside(exe, current):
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
        if current.name != _PAYLOAD or current.parent.parent != store.resolve():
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
