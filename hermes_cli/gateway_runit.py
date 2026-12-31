"""Void Linux / runit (``sv``) gateway service backend.

Mirrors the contract exposed by ``hermes_cli.gateway_launchd`` (macOS) and the
``systemd_*`` functions in ``hermes_cli.gateway`` (Linux/systemd).

Layout
------
* System scope (``--system``, requires root):
  - Service definition: ``/etc/sv/<service-name>/`` (``run`` + ``log/run``)
  - Enabled symlink:    ``/var/service/<service-name>`` -> ``/etc/sv/<service-name>``
  - Privilege drop:     ``exec chpst -u <user>:<group> ...``
* User scope (default):
  - Service definition: ``~/.config/runit/sv/<service-name>/``
  - Enabled symlink:    ``<user_svdir>/<service-name>`` -> ``~/.config/runit/sv/<service-name>``
    where ``<user_svdir>`` honors ``$SVDIR`` (when set and not ``/var/service``),
    falling back to ``~/service``.

Logging uses ``svlogd -tt`` (bundled with ``runit``; no extra daemon required)
writing to ``<hermes_home>/logs/runit/``.

``runsv`` restarts any exited child automatically, including graceful exit 75
after ``SIGUSR1``. A ``down`` marker file in the service directory disables
start-on-boot without terminating an already-running process.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)

RUNIT_SYSTEM_SV_DIR = Path("/etc/sv")
RUNIT_SYSTEM_RUNSV_DIR = Path("/var/service")
_COMMON_BIN_PATHS = (
    "/usr/local/sbin",
    "/usr/local/bin",
    "/usr/sbin",
    "/usr/bin",
    "/sbin",
    "/bin",
)
_SUPERVISE_WAIT_TIMEOUT_S = 10.0
_SV_DEFAULT_TIMEOUT_S = 30
_SV_STATUS_RUN_RE = re.compile(r"^(run|finish):\s+.*?:\s*\(pid\s+(\d+)\)")


def _gw():
    from hermes_cli import gateway  # late: the facade imports helpers from this module

    return gateway


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def is_runit_pid1() -> bool:
    """True when ``runit`` is running as PID 1 (fails closed on unreadable ``/proc/1/comm``)."""
    try:
        comm = Path("/proc/1/comm").read_text(encoding="utf-8-sig").strip()
    except OSError:
        return False
    return comm == "runit"


def supports_runit_services() -> bool:
    """True on Linux hosts managed by runit (``sv`` available, systemd not active)."""
    gw = _gw()
    if not gw.is_linux() or gw.is_termux():
        return False
    if shutil.which("sv") is None:
        return False
    if gw.supports_systemd_services():
        return False
    if gw.is_container() or gw.is_wsl():
        return is_runit_pid1() and RUNIT_SYSTEM_RUNSV_DIR.is_dir()
    return is_runit_pid1() or (
        RUNIT_SYSTEM_SV_DIR.is_dir() and RUNIT_SYSTEM_RUNSV_DIR.is_dir()
    )


# ---------------------------------------------------------------------------
# Paths and scope
# ---------------------------------------------------------------------------


def get_user_svdir() -> Path:
    """User ``runsvdir`` directory: ``$SVDIR`` (if set and not ``/var/service``), else ``~/service``."""
    raw = os.environ.get("SVDIR", "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate != RUNIT_SYSTEM_RUNSV_DIR:
            return candidate
    return Path.home() / "service"


def get_runit_service_dir(system: bool = False, name: str | None = None) -> Path:
    svc = name or _gw().get_service_name()
    if system:
        return RUNIT_SYSTEM_SV_DIR / svc
    return Path.home() / ".config" / "runit" / "sv" / svc


def get_runit_enabled_path(system: bool = False, name: str | None = None) -> Path:
    svc = name or _gw().get_service_name()
    if system:
        return RUNIT_SYSTEM_RUNSV_DIR / svc
    return get_user_svdir() / svc


def get_runit_log_dir(hermes_home: str | Path | None = None) -> Path:
    home = Path(hermes_home) if hermes_home is not None else _gw().get_hermes_home()
    return home / "logs" / "runit"


def select_runit_scope(system: bool = False) -> bool:
    """Honor explicit ``--system``; otherwise auto-select system when only a system service exists."""
    if system:
        return True
    return get_runit_service_dir(system=True).exists() and not get_runit_service_dir(system=False).exists()


def is_installed(system: bool | None = None) -> bool:
    scopes = (False, True) if system is None else (bool(system),)
    return any((get_runit_service_dir(system=s) / "run").exists() for s in scopes)


def is_enabled(system: bool = False) -> bool:
    """True when the enabled symlink exists in the runsvdir directory."""
    path = get_runit_enabled_path(system=system)
    return path.is_symlink() or path.exists()


def is_start_on_boot_enabled(system: bool = False) -> bool:
    """True when linked into runsvdir AND no ``down`` marker suppresses auto-start."""
    return is_enabled(system=system) and not (get_runit_service_dir(system=system) / "down").exists()


# ---------------------------------------------------------------------------
# sv / status / ownership helpers
# ---------------------------------------------------------------------------


def parse_sv_status(output: str) -> tuple[str, int | None]:
    """Parse one line of ``sv status`` output into ``(state, pid)``.

    States: ``"run"``, ``"finish"``, ``"down"``, ``"fail"``, or ``"unknown"``.
    """
    text = (output or "").strip()
    if not text:
        return ("unknown", None)
    first_line = text.splitlines()[0].strip()
    match = _SV_STATUS_RUN_RE.match(first_line)
    if match:
        return (match.group(1), int(match.group(2)))
    if first_line.startswith("down:"):
        return ("down", None)
    if first_line.startswith(("fail:", "warning:")):
        return ("fail", None)
    return ("unknown", None)


def _run_sv(
    args: list[str],
    *,
    timeout: float = _SV_DEFAULT_TIMEOUT_S,
    check: bool = False,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    cmd = ["sv", *args]
    if capture_output:
        return subprocess.run(
            cmd,
            check=check,
            timeout=timeout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    return subprocess.run(cmd, check=check, timeout=timeout)


def read_run_script_env(run_path: Path, name: str) -> str | None:
    """Extract an ``export NAME=...`` value from a generated runit ``run`` script."""
    try:
        lines = run_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    prefix = f"export {name}="
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith(prefix):
            continue
        raw_value = stripped[len(prefix):]
        try:
            parts = shlex.split(raw_value)
        except ValueError:
            return None
        return parts[0] if len(parts) == 1 else raw_value
    return None


def service_belongs_to_current_home(system: bool, action: str) -> bool:
    """Return False (with refusal printed) when the runit service pins another ``HERMES_HOME``.

    Mirrors ``gateway_service_owner.foreign_systemd_unit_home`` (#108674): for system scope,
    root's default home under ``sudo`` (``HERMES_HOME`` stripped, ``HOME=/root``) operating a
    service pinned to the invoking user's home is the operator, not a foreign install.
    """
    gw = _gw()
    run_path = get_runit_service_dir(system=system) / "run"
    if not run_path.exists():
        return True
    pinned = read_run_script_env(run_path, "HERMES_HOME")
    if not pinned:
        return True
    current = gw.get_hermes_home()
    try:
        pinned_resolved = Path(pinned).expanduser().resolve()
        current_resolved = Path(current).expanduser().resolve()
        if pinned_resolved == current_resolved:
            return True
        if system:
            from hermes_constants import account_default_hermes_home

            if current_resolved == account_default_hermes_home().resolve():
                return True
    except (OSError, RuntimeError, ValueError):
        return True
    print(
        f"✗ Refusing to {action} {run_path}: it runs HERMES_HOME={pinned}, "
        f"but this process has HERMES_HOME={current}."
    )
    print("  That service belongs to another Hermes install.")
    return False


_run_script_belongs_to_home = service_belongs_to_current_home


def _sync_hermes_home_from_service(system: bool) -> None:
    """Under ``sudo``, adopt the installed system service's pinned ``HERMES_HOME``."""
    if not system:
        return
    run_path = get_runit_service_dir(system=True) / "run"
    pinned = read_run_script_env(run_path, "HERMES_HOME")
    if not pinned:
        return
    if os.environ.get("HERMES_HOME", "").strip() != pinned:
        os.environ["HERMES_HOME"] = pinned


def probe_service_running(system: bool = False) -> tuple[bool, bool, int | None]:
    """Return ``(selected_system, is_running, pid)`` for the current profile's runit service."""
    selected_system = select_runit_scope(system)
    enabled_path = get_runit_enabled_path(system=selected_system)
    if not (enabled_path.is_symlink() or enabled_path.exists()):
        return (selected_system, False, None)
    try:
        result = _run_sv(["status", str(enabled_path)], timeout=10)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return (selected_system, False, None)
    state, pid = parse_sv_status(result.stdout or result.stderr or "")
    return (selected_system, state == "run", pid)


def add_service_pids_if_supported(pids: set[int], *, all_profiles: bool = False) -> None:
    """Add supervised runit gateway PIDs into *pids* when runit is active on this host."""
    if _gw().supports_runit_services():
        pids.update(get_service_pids(all_profiles=all_profiles))


def snapshot_if_supported(gateway_pids: tuple[int, ...], *, system: bool = False):
    """Return a ``GatewayRuntimeSnapshot`` when runit manages this host/container, else None."""
    gw = _gw()
    if not gw.supports_runit_services():
        return None
    selected_system, service_running, _pid = probe_service_running(system=system)
    scope_label = "system" if selected_system else "user"
    return gw.GatewayRuntimeSnapshot(
        manager=f"runit ({scope_label})",
        service_installed=is_installed(system=selected_system),
        service_running=service_running,
        gateway_pids=gateway_pids,
        service_scope=scope_label,
    )


def get_service_pids(all_profiles: bool = False) -> set[int]:
    """Return live PIDs supervised by runit for the current profile (or all ``hermes-gateway*``)."""
    gw = _gw()
    target_name = gw.get_service_name()
    pids: set[int] = set()
    for base_dir in (RUNIT_SYSTEM_RUNSV_DIR, get_user_svdir()):
        if not base_dir.is_dir():
            continue
        if all_profiles:
            try:
                entries = [p for p in base_dir.iterdir() if p.name.startswith("hermes-gateway")]
            except OSError:
                continue
        else:
            candidate = base_dir / target_name
            entries = [candidate] if (candidate.is_symlink() or candidate.exists()) else []
        for entry in entries:
            try:
                result = _run_sv(["status", str(entry)], timeout=5)
            except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
                continue
            state, pid = parse_sv_status(result.stdout or "")
            if state == "run" and pid and pid > 0:
                pids.add(pid)
    return pids


def is_user_runsvdir_running(svdir: Path | None = None) -> bool:
    """Best-effort check for a live ``runsvdir`` process watching *svdir*."""
    target = svdir or get_user_svdir()
    targets = {str(target)}
    try:
        targets.add(str(target.resolve()))
    except OSError:
        pass
    proc = Path("/proc")
    if not proc.is_dir():
        return False
    try:
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "cmdline").read_bytes().decode("utf-8", errors="replace")
            except OSError:
                continue
            argv = [part for part in raw.split("\x00") if part]
            if not argv or Path(argv[0]).name != "runsvdir":
                continue
            if any(arg in targets for arg in argv[1:]):
                return True
    except OSError:
        return False
    return False


# ---------------------------------------------------------------------------
# Script generation and refresh
# ---------------------------------------------------------------------------


def _build_service_env(
    system: bool = False,
    run_as_user: str | None = None,
) -> dict[str, str]:
    gw = _gw()
    python_path = gw.get_python_path()
    working_dir = gw._stable_service_working_dir()
    path_entries = list(gw._build_service_path_dirs())

    resolved_node = shutil.which("node")
    if resolved_node:
        node_dir = str(Path(resolved_node).resolve().parent)
        if node_dir not in path_entries:
            path_entries.append(node_dir)

    if system:
        username, group_name, home_dir, _uid = gw._system_service_identity(run_as_user)
        hermes_home = gw._hermes_home_for_target_user(home_dir)
        python_path = gw._remap_path_for_user(python_path, home_dir)
        working_dir = gw._remap_path_for_user(working_dir, home_dir)
        path_entries = [gw._remap_path_for_user(p, home_dir) for p in path_entries]
        path_entries.extend(gw._build_user_local_paths(Path(home_dir), path_entries))
    else:
        username = ""
        group_name = ""
        home_dir = str(Path.home())
        hermes_home = str(gw.get_hermes_home().resolve())
        path_entries.extend(gw._build_user_local_paths(Path.home(), path_entries))

    for bin_dir in _COMMON_BIN_PATHS:
        if bin_dir not in path_entries:
            path_entries.append(bin_dir)

    return {
        "username": username,
        "group_name": group_name,
        "home_dir": home_dir,
        "hermes_home": hermes_home,
        "python_path": python_path,
        "working_dir": working_dir,
        "path": ":".join(path_entries),
        "profile_arg": gw._profile_arg(hermes_home),
        "log_dir": str(get_runit_log_dir(hermes_home)),
    }


def generate_run_script(system: bool = False, run_as_user: str | None = None) -> str:
    """Render the runit ``run`` script (foreground ``exec`` supervised by ``runsv``)."""
    env = _build_service_env(system=system, run_as_user=run_as_user)
    lines = [
        "#!/bin/sh",
        "exec 2>&1",
        f"cd {shlex.quote(env['working_dir'])} || exit 1",
        f"export HOME={shlex.quote(env['home_dir'])}",
    ]
    if system:
        lines.append(f"export USER={shlex.quote(env['username'])}")
        lines.append(f"export LOGNAME={shlex.quote(env['username'])}")
    lines.extend([
        f"export PATH={shlex.quote(env['path'])}",
        f"export HERMES_HOME={shlex.quote(env['hermes_home'])}",
    ])

    cmd = [env["python_path"], "-m", "hermes_cli.main"]
    if env["profile_arg"]:
        cmd.extend(shlex.split(env["profile_arg"]))
    cmd.extend(["gateway", "run", "--replace"])

    if system:
        user_spec = f"{env['username']}:{env['group_name']}"
        lines.append(f"exec chpst -u {shlex.quote(user_spec)} {shlex.join(cmd)}")
    else:
        lines.append(f"exec {shlex.join(cmd)}")
    return "\n".join(lines) + "\n"


def generate_log_run_script(system: bool = False, run_as_user: str | None = None) -> str:
    """Render the runit ``log/run`` script using ``svlogd`` (bundled with ``runit``)."""
    env = _build_service_env(system=system, run_as_user=run_as_user)
    log_dir = shlex.quote(env["log_dir"])
    lines = [
        "#!/bin/sh",
        f"LOG_DIR={log_dir}",
        'mkdir -p "$LOG_DIR"',
    ]
    if system:
        user_spec = f"{env['username']}:{env['group_name']}"
        lines.append(f'chown {shlex.quote(user_spec)} "$LOG_DIR" 2>/dev/null || true')
        lines.append(f'exec chpst -u {shlex.quote(user_spec)} svlogd -tt "$LOG_DIR"')
    else:
        lines.append('exec svlogd -tt "$LOG_DIR"')
    return "\n".join(lines) + "\n"


def _write_executable(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.chmod(0o755)
    tmp.replace(path)


def _read_existing_run_user(system: bool) -> str | None:
    if not system:
        return None
    return read_run_script_env(get_runit_service_dir(system=True) / "run", "USER")


def runit_service_is_current(system: bool = False) -> bool:
    """True when installed ``run`` and ``log/run`` scripts match the generated definitions."""
    svc_dir = get_runit_service_dir(system=system)
    run_path = svc_dir / "run"
    log_run_path = svc_dir / "log" / "run"
    if not run_path.exists() or not log_run_path.exists():
        return False
    run_as_user = _read_existing_run_user(system)
    try:
        return (
            run_path.read_text(encoding="utf-8-sig") == generate_run_script(system=system, run_as_user=run_as_user)
            and log_run_path.read_text(encoding="utf-8-sig") == generate_log_run_script(system=system, run_as_user=run_as_user)
        )
    except OSError:
        return False


def refresh_runit_service_if_needed(system: bool = False) -> bool:
    """Rewrite outdated ``run`` / ``log/run`` scripts in place; returns True when updated."""
    svc_dir = get_runit_service_dir(system=system)
    if not (svc_dir / "run").exists() or runit_service_is_current(system=system):
        return False
    run_as_user = _read_existing_run_user(system)
    (svc_dir / "log").mkdir(parents=True, exist_ok=True)
    _write_executable(svc_dir / "run", generate_run_script(system=system, run_as_user=run_as_user))
    _write_executable(svc_dir / "log" / "run", generate_log_run_script(system=system, run_as_user=run_as_user))
    print("↻ Updated gateway runit service definition to match the current Hermes install")
    return True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_enabled_symlink(svc_dir: Path, enabled_path: Path) -> None:
    enabled_path.parent.mkdir(parents=True, exist_ok=True)
    if enabled_path.is_symlink():
        try:
            if enabled_path.resolve() == svc_dir.resolve():
                return
        except OSError:
            pass
        enabled_path.unlink()
    elif enabled_path.exists():
        raise RuntimeError(f"Cannot enable runit service: {enabled_path} already exists and is not a symlink")
    enabled_path.symlink_to(svc_dir)


def _wait_for_supervision(enabled_path: Path, timeout: float = _SUPERVISE_WAIT_TIMEOUT_S) -> bool:
    """Poll until ``runsv`` attaches to *enabled_path* (``runsvdir`` scans every ~5s)."""
    deadline = time.monotonic() + max(timeout, 0.5)
    while True:
        try:
            result = _run_sv(["status", str(enabled_path)], timeout=5)
            output = (result.stdout or "") + (result.stderr or "")
            if "unable to open supervise/ok" not in output and "file does not exist" not in output:
                return True
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def _wait_for_pid_change(enabled_path: Path, previous_pid: int | None, timeout: float) -> int | None:
    deadline = time.monotonic() + max(timeout, 1.0)
    while time.monotonic() < deadline:
        try:
            result = _run_sv(["status", str(enabled_path)], timeout=5)
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return None
        state, pid = parse_sv_status(result.stdout or "")
        if state == "run" and pid and pid != previous_pid:
            return pid
        time.sleep(0.5)
    return None


def _print_user_runsvdir_hint(svdir: Path) -> None:
    print()
    print(f"ℹ No user runsvdir process was detected watching {svdir}.")
    print("  Start a per-user supervisor on Void Linux with one of:")
    print(f"    runsvdir {shlex.quote(str(svdir))} &")
    print("    # or create a persistent /etc/sv/runsvdir-<user> service")
    print(f"    # and set SVDIR={shlex.quote(str(svdir))} in your shell profile")


def _require_installed(system: bool) -> None:
    if not (get_runit_service_dir(system=system) / "run").exists():
        scope_flag = " --system" if system else ""
        prefix = "sudo " if system else ""
        print("✗ Gateway runit service is not installed")
        print(f"  Run: {prefix}hermes gateway install{scope_flag}")
        raise SystemExit(1)


def _ensure_log_dir(env: dict[str, str], system: bool) -> None:
    log_dir = Path(env["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    if system:
        try:
            import grp
            import pwd

            uid = pwd.getpwnam(env["username"]).pw_uid
            gid = grp.getgrnam(env["group_name"]).gr_gid
            os.chown(log_dir, uid, gid)
        except (KeyError, OSError):
            pass


# ---------------------------------------------------------------------------
# Lifecycle API
# ---------------------------------------------------------------------------


def install(
    force: bool = False,
    system: bool = False,
    run_as_user: str | None = None,
    enable_on_startup: bool = True,
) -> None:
    """Install the gateway as a runit service (``/etc/sv`` or ``~/.config/runit/sv``)."""
    gw = _gw()
    if system:
        gw._require_root_for_system_service("install")

    svc_dir = get_runit_service_dir(system=system)
    enabled_path = get_runit_enabled_path(system=system)
    run_path = svc_dir / "run"

    if run_path.exists() and not _run_script_belongs_to_home(system, "overwrite"):
        raise SystemExit(1)

    if run_path.exists() and not force:
        updated = refresh_runit_service_if_needed(system=system)
        down_file = svc_dir / "down"
        if enable_on_startup:
            down_file.unlink(missing_ok=True)
            _ensure_enabled_symlink(svc_dir, enabled_path)
        else:
            down_file.write_text("", encoding="utf-8")
        if updated:
            print(f"✓ Refreshed runit service at {svc_dir}")
        else:
            print(f"Service already installed at: {svc_dir}")
            print("Use --force to reinstall")
        return

    env = _build_service_env(system=system, run_as_user=run_as_user)
    (svc_dir / "log").mkdir(parents=True, exist_ok=True)
    _ensure_log_dir(env, system=system)
    _write_executable(run_path, generate_run_script(system=system, run_as_user=run_as_user))
    _write_executable(svc_dir / "log" / "run", generate_log_run_script(system=system, run_as_user=run_as_user))

    down_file = svc_dir / "down"
    if enable_on_startup:
        down_file.unlink(missing_ok=True)
        _ensure_enabled_symlink(svc_dir, enabled_path)
        print(f"✓ Installed and enabled runit service: {enabled_path} -> {svc_dir}")
        if system:
            _wait_for_supervision(enabled_path)
        elif not is_user_runsvdir_running(enabled_path.parent):
            _print_user_runsvdir_hint(enabled_path.parent)
    else:
        down_file.write_text("", encoding="utf-8")
        print(f"✓ Installed runit service (auto-start disabled via 'down' file): {svc_dir}")

    print()
    print("Next steps:")
    print(f"  hermes gateway status{' --system' if system else ''}   # Check status")
    print(f"  tail -f {env['log_dir']}/current   # View logs")


def uninstall(system: bool = False, *, stop: bool = True) -> bool:
    """Uninstall the runit gateway service.

    When ``stop=False`` (used by ``hermes gateway uninstall --keep-running``),
    writes a ``down`` marker so ``runsv`` will not start the gateway at boot
    without stopping the currently running process.
    """
    gw = _gw()
    system = select_runit_scope(system)
    if system:
        gw._require_root_for_system_service("uninstall")

    svc_dir = get_runit_service_dir(system=system)
    enabled_path = get_runit_enabled_path(system=system)
    if not _run_script_belongs_to_home(system, "uninstall"):
        raise SystemExit(1)

    if not stop:
        if svc_dir.exists():
            (svc_dir / "down").write_text("", encoding="utf-8")
            print(f"✓ Disabled start on boot via {svc_dir / 'down'}")
        return True

    if enabled_path.is_symlink() or enabled_path.exists():
        try:
            _run_sv(["-w", str(_SV_DEFAULT_TIMEOUT_S), "stop", str(enabled_path)], timeout=_SV_DEFAULT_TIMEOUT_S + 5)
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            pass
        if enabled_path.is_symlink() or enabled_path.is_file():
            enabled_path.unlink(missing_ok=True)
            print(f"✓ Removed {enabled_path}")

    if svc_dir.exists():
        shutil.rmtree(svc_dir)
        print(f"✓ Removed {svc_dir}")

    print(f"✓ {'System' if system else 'User'} runit service uninstalled")
    return True


def start(system: bool = False) -> None:
    """Start the installed runit gateway service via ``sv start``."""
    gw = _gw()
    system = select_runit_scope(system)
    if system:
        gw._require_root_for_system_service("start")
    _require_installed(system)
    if not service_belongs_to_current_home(system, "start"):
        raise SystemExit(1)
    _sync_hermes_home_from_service(system)
    refresh_runit_service_if_needed(system=system)

    svc_dir = get_runit_service_dir(system=system)
    enabled_path = get_runit_enabled_path(system=system)
    _ensure_enabled_symlink(svc_dir, enabled_path)

    if not system and not is_user_runsvdir_running(enabled_path.parent):
        _print_user_runsvdir_hint(enabled_path.parent)
        raise SystemExit(1)

    if not _wait_for_supervision(enabled_path):
        print(f"✗ runsv has not picked up {enabled_path} yet.")
        print(f"  Check that runsvdir is watching {enabled_path.parent}, then retry: hermes gateway start")
        raise SystemExit(1)

    _run_sv(["-w", str(_SV_DEFAULT_TIMEOUT_S), "start", str(enabled_path)], check=True, timeout=_SV_DEFAULT_TIMEOUT_S + 5)
    print(f"✓ {'System' if system else 'User'} runit service started")


def stop(system: bool = False) -> None:
    """Stop the installed runit gateway service via ``sv stop``."""
    gw = _gw()
    system = select_runit_scope(system)
    if system:
        gw._require_root_for_system_service("stop")
    _require_installed(system)
    if not _run_script_belongs_to_home(system, "stop"):
        raise SystemExit(1)
    _sync_hermes_home_from_service(system)

    try:
        from gateway.status import get_running_pid, write_planned_stop_marker

        pid = get_running_pid(cleanup_stale=False)
        if pid is not None:
            write_planned_stop_marker(pid)
    except (ImportError, OSError, ValueError):
        logger.debug("could not write planned stop marker for runit gateway", exc_info=True)

    enabled_path = get_runit_enabled_path(system=system)
    wait_s = max(int(gw._get_restart_drain_timeout() or 0), _SV_DEFAULT_TIMEOUT_S)
    try:
        _run_sv(["-w", str(wait_s), "stop", str(enabled_path)], check=True, timeout=wait_s + 10)
    except subprocess.TimeoutExpired:
        scope = "system" if system else "user"
        print(
            f"Gateway runit {scope} service is still stopping after {wait_s + 10}s; "
            "check `hermes gateway status` or logs for final shutdown state."
        )
        return
    print(f"✓ {'System' if system else 'User'} runit service stopped")


def restart(system: bool = False) -> None:
    """Gracefully restart the runit gateway service (``SIGUSR1`` drain, fallback ``sv restart``)."""
    gw = _gw()
    system = select_runit_scope(system)
    if system:
        gw._require_root_for_system_service("restart")
    _require_installed(system)
    if not service_belongs_to_current_home(system, "restart"):
        raise SystemExit(1)
    _sync_hermes_home_from_service(system)
    refresh_runit_service_if_needed(system=system)

    enabled_path = get_runit_enabled_path(system=system)
    if not system and not is_user_runsvdir_running(enabled_path.parent):
        _print_user_runsvdir_hint(enabled_path.parent)
        raise SystemExit(1)

    _, _, sv_pid = probe_service_running(system=system)
    from gateway.status import get_running_pid

    pid = get_running_pid() or sv_pid
    drain_timeout = max(float(gw._get_restart_drain_timeout() or 0), 30.0)
    scope_label = "System" if system else "User"

    if pid is not None:
        print(f"⏳ {scope_label} runit service restarting gracefully (PID {pid})...")
        if gw._graceful_restart_via_sigusr1(pid, drain_timeout + 5):
            new_pid = _wait_for_pid_change(enabled_path, pid, timeout=15.0)
            if new_pid is not None:
                print(f"✓ {scope_label} runit service restarted (PID {new_pid})")
                return
        print(
            f"⚠ Graceful restart did not complete within {int(drain_timeout + 5)}s; "
            "forcing sv restart..."
        )

    wait_s = max(int(drain_timeout), _SV_DEFAULT_TIMEOUT_S)
    try:
        _run_sv(["-w", str(wait_s), "restart", str(enabled_path)], check=True, timeout=wait_s + 10)
    except subprocess.TimeoutExpired:
        scope = "system" if system else "user"
        print(
            f"Gateway runit {scope} service is still restarting after {wait_s + 10}s; "
            "check `hermes gateway status` or logs for final state."
        )
        return
    print(f"✓ {scope_label} runit service restarted")


def status(deep: bool = False, system: bool = False, full: bool = False) -> None:
    """Print runit service status (and recent ``svlogd`` logs when ``deep=True``)."""
    gw = _gw()
    system = select_runit_scope(system)
    svc_dir = get_runit_service_dir(system=system)
    enabled_path = get_runit_enabled_path(system=system)
    scope_flag = " --system" if system else ""
    prefix = "sudo " if system else ""

    if not (svc_dir / "run").exists():
        print("✗ Gateway runit service is not installed")
        print(f"  Run: {prefix}hermes gateway install{scope_flag}")
        return

    _sync_hermes_home_from_service(system)
    if not runit_service_is_current(system=system):
        print("⚠ Installed gateway runit service definition is outdated")
        print(f"  Run: {prefix}hermes gateway restart{scope_flag}  # auto-refreshes run scripts")
        print()

    if is_enabled(system=system):
        result = _run_sv(["status", str(enabled_path)], capture_output=True, timeout=10)
        raw_status = (result.stdout or result.stderr or "").strip()
        if raw_status:
            print(raw_status)
        state, pid = parse_sv_status(raw_status)
        if state == "run":
            pid_suffix = f" (PID {pid})" if pid else ""
            print(f"✓ {'System' if system else 'User'} runit gateway service is running{pid_suffix}")
        else:
            print(f"✗ {'System' if system else 'User'} runit gateway service is stopped")
            print(f"  Run: {prefix}hermes gateway start{scope_flag}")
    else:
        print(f"✗ Gateway runit service is installed at {svc_dir} but not enabled at {enabled_path}")
        print(f"  Run: {prefix}hermes gateway start{scope_flag}")

    if (svc_dir / "down").exists():
        print("⚠ Start on boot is disabled ('down' marker present)")

    if not system and not is_user_runsvdir_running(enabled_path.parent):
        _print_user_runsvdir_hint(enabled_path.parent)

    runtime_lines = gw._runtime_health_lines()
    if runtime_lines:
        print()
        print("Recent gateway health:")
        for line in runtime_lines:
            print(f"  {line}")

    if deep:
        current_log = get_runit_log_dir() / "current"
        print()
        print("Recent logs:")
        if current_log.exists():
            try:
                lines = current_log.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            except OSError as exc:
                print(f"  (unable to read {current_log}: {exc})")
                return
            tail = lines if full else lines[-20:]
            for line in tail:
                print(f"  {line}")
        else:
            print(f"  (no log file yet at {current_log})")
