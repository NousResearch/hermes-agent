"""OS service stop/remove, gateway PID stop, and bundled service re-registration helpers."""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable

from hermes_cli.bundle_migration._paths import _argv_references_source, _profile_homes, _text_references_source
from hermes_cli.bundle_migration.launchers import _process_argv, _process_cmdline
from hermes_cli.bundle_migration.models import SourceInstallInspection, SourceServiceRef
from hermes_cli.bundle_migration.services import save_pending_reregister_services

_SUBPROCESS_TIMEOUT_S = 30.0
_STOP_GRACE_S = 8.0
_STOP_FORCE_S = 4.0


def _stop_and_remove_service(svc: SourceServiceRef, *, platform: str, warnings: list[str]) -> bool:
    """Stop and remove one source-owned service definition."""
    if svc.kind in {"systemd_user", "systemd_system"} and platform == "linux":
        return _remove_systemd_service(svc, warnings)
    if svc.kind in {"launchd_gateway", "launchd_dashboard"} and platform == "darwin":
        return _remove_launchd_service(svc, warnings)
    if svc.kind in {"windows_task", "windows_startup"} and platform == "win32":
        return _remove_windows_service(svc, warnings)
    return False


def _remove_systemd_service(svc: SourceServiceRef, warnings: list[str]) -> bool:
    is_system = svc.kind == "systemd_system"
    if is_system and os.geteuid() != 0:  # windows-footgun: ok — Linux-only systemd path
        warnings.append(f"System gateway unit {svc.path} requires root privileges to remove.")
        return False
    from hermes_cli.gateway import _systemctl_cmd

    cmd = _systemctl_cmd(is_system)
    for verb in ("stop", "disable"):
        try:
            subprocess.run(
                [*cmd, verb, svc.identifier],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"systemctl {verb} {svc.identifier} failed: {exc}")
    if svc.path:
        try:
            Path(svc.path).unlink(missing_ok=True)
        except OSError as exc:
            warnings.append(f"Could not remove systemd unit {svc.path}: {exc}")
            return False
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [*cmd, "daemon-reload"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    return True


def _remove_launchd_service(svc: SourceServiceRef, warnings: list[str]) -> bool:
    uid = os.getuid()  # windows-footgun: ok — macOS-only launchd path
    for domain in (f"gui/{uid}", f"user/{uid}"):
        try:
            subprocess.run(
                ["launchctl", "bootout", f"{domain}/{svc.identifier}"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"launchctl bootout {domain}/{svc.identifier} failed: {exc}")
    if svc.path:
        try:
            subprocess.run(
                ["launchctl", "unload", svc.path],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
                check=False,
            )
            Path(svc.path).unlink(missing_ok=True)
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"Could not remove LaunchAgent {svc.path}: {exc}")
            return False
    return True


def _remove_windows_service(svc: SourceServiceRef, warnings: list[str]) -> bool:
    if svc.kind == "windows_task":
        try:
            subprocess.run(
                ["schtasks.exe", "/End", "/TN", svc.identifier],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
                check=False,
            )
            subprocess.run(
                ["schtasks.exe", "/Delete", "/TN", svc.identifier, "/F"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"Could not remove Scheduled Task {svc.identifier}: {exc}")
    if svc.path:
        script = Path(svc.path)
        for suffix in (".vbs", ".cmd"):
            sibling = script.with_suffix(suffix)
            try:
                sibling.unlink(missing_ok=True)
            except OSError as exc:
                warnings.append(f"Could not remove Windows launcher {sibling}: {exc}")
    return True


def _write_planned_stop_markers(pid: int, start_time: float | None, hermes_home: Path) -> None:
    from gateway.status import _PLANNED_STOP_MARKER_FILENAME, _utc_now_iso, _write_marker

    for _, home in _profile_homes(hermes_home):
        if (home / "gateway.lock").exists() or (home / "gateway.pid").exists():
            with suppress(OSError):
                _write_marker(
                    home / _PLANNED_STOP_MARKER_FILENAME,
                    {
                        "target_pid": pid,
                        "target_start_time": start_time,
                        "stopper_pid": os.getpid(),
                        "written_at": _utc_now_iso(),
                    },
                )


def _verify_live_pid_matches_source(
    pid: int,
    source_root: Path,
    hermes_home: Path,
    platform: str,
) -> bool | None:
    """Return True if live PID matches *source_root*, False if verified unrelated, None if unreadable."""
    if platform == "linux":
        argv = _process_argv(pid, platform)
        if argv:
            return _argv_references_source(argv, source_root, hermes_home, platform=platform)
    cmd = _process_cmdline(pid, platform)
    if not cmd:
        return None
    return _text_references_source(cmd, source_root, hermes_home, platform=platform)


def _stop_source_gateway_pids(
    pids: tuple[int, ...],
    hermes_home: Path,
    warnings: list[str],
    *,
    source_root: Path | None = None,
    platform: str | None = None,
) -> list[int]:
    """Stop running source-owned gateway processes cleanly (planned-stop marker + SIGTERM + bounded kill)."""
    if not pids:
        return []
    from gateway.status import _pid_exists, get_process_start_time, terminate_pid

    plat = platform or sys.platform
    stopped: list[int] = []
    targets: list[tuple[int, float | None]] = []
    for pid in pids:
        if not _pid_exists(pid):
            # Already exited (e.g. stopped cleanly by systemctl/launchctl/schtasks in step 1).
            stopped.append(pid)
            continue
        if source_root is not None:
            matches_source = _verify_live_pid_matches_source(pid, source_root, hermes_home, plat)
            if matches_source is None:
                # Fail closed: live PID whose cmdline cannot be read must NOT be treated as stopped.
                warnings.append(
                    f"Could not verify command line of live gateway PID {pid}; preserving source checkout."
                )
                continue
            if not matches_source:
                # PID was recycled to a verified unrelated process after the source gateway exited; do not signal it.
                stopped.append(pid)
                continue
        start_time = get_process_start_time(pid)
        targets.append((pid, start_time))
        _write_planned_stop_markers(pid, start_time, hermes_home)
        if os.name != "nt":
            try:
                terminate_pid(pid, expected_start_time=start_time)
            except ProcessLookupError:
                stopped.append(pid)
            except (PermissionError, OSError) as exc:
                warnings.append(f"Could not terminate gateway PID {pid}: {exc}")

    grace_end = time.monotonic() + _STOP_GRACE_S
    while time.monotonic() < grace_end:
        if all(not _pid_exists(pid) for pid, _ in targets):
            break
        time.sleep(0.1)

    for pid, start_time in targets:
        if not _pid_exists(pid):
            if pid not in stopped:
                stopped.append(pid)
            continue
        try:
            terminate_pid(pid, force=True, expected_start_time=start_time)
        except ProcessLookupError:
            stopped.append(pid)
            continue
        except (PermissionError, OSError) as exc:
            warnings.append(f"Could not force-stop gateway PID {pid}: {exc}")
            continue
        force_end = time.monotonic() + _STOP_FORCE_S
        while time.monotonic() < force_end and _pid_exists(pid):
            time.sleep(0.1)
        if not _pid_exists(pid):
            stopped.append(pid)
        else:
            warnings.append(f"Source gateway PID {pid} did not exit after force stop.")
    return sorted(set(stopped))


def _default_reregister_service(profile: str, *, system: bool, hermes_home: Path) -> bool:
    """Re-register a gateway service using the currently running bundled runtime."""
    cmd = [sys.executable, "-P", "-m", "hermes_cli.main"]
    if profile and profile != "default":
        cmd.extend(["--profile", profile])
    cmd.extend(["gateway", "install", "--no-start-now", "--force-unit-path"])
    if system:
        cmd.append("--system")
    env = dict(os.environ, HERMES_HOME=str(hermes_home))
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _remove_source_services(
    services: tuple[SourceServiceRef, ...],
    *,
    platform: str,
    remove_service_fn: Callable[[SourceServiceRef, str, list[str]], bool] | None,
    warnings: list[str],
) -> tuple[list[str], list[tuple[str, bool]]]:
    removed_services: list[str] = []
    services_to_reregister: list[tuple[str, bool]] = []
    gateway_kinds = {"systemd_user", "systemd_system", "launchd_gateway", "windows_task", "windows_startup"}
    for svc in services:
        if svc.kind == "pending_reregister":
            removed_services.append(f"{svc.kind}:{svc.identifier}")
            entry = (svc.profile, svc.identifier.endswith(":system"))
            if entry not in services_to_reregister:
                services_to_reregister.append(entry)
            continue
        removed_ok = (
            remove_service_fn(svc, platform, warnings)
            if remove_service_fn is not None
            else _stop_and_remove_service(svc, platform=platform, warnings=warnings)
        )
        if not removed_ok:
            continue
        removed_services.append(f"{svc.kind}:{svc.identifier}")
        if svc.kind in gateway_kinds:
            entry = (svc.profile, svc.kind == "systemd_system")
            if entry not in services_to_reregister:
                services_to_reregister.append(entry)
    return removed_services, services_to_reregister


def _reregister_bundled_services(
    services_to_reregister: list[tuple[str, bool]],
    *,
    home: Path,
    re_register_service: bool,
    reregister_service_fn: Callable[[str, bool, Path], bool] | None,
    warnings: list[str],
) -> list[str]:
    if not re_register_service:
        if services_to_reregister:
            save_pending_reregister_services(home, [])
        return []
    if not services_to_reregister:
        return []
    rereg = reregister_service_fn or (
        lambda prof, is_sys, h: _default_reregister_service(prof, system=is_sys, hermes_home=h)
    )
    reregistered: list[str] = []
    failed_pairs: list[tuple[str, bool]] = []
    for profile, is_system in services_to_reregister:
        if rereg(profile, is_system, home):
            reregistered.append(f"{profile}{':system' if is_system else ''}")
        else:
            failed_pairs.append((profile, is_system))
            warnings.append(f"Could not re-register bundled gateway service for profile '{profile}'.")
    save_pending_reregister_services(home, failed_pairs)
    return reregistered


def _collect_handoff_failures(
    *,
    inspection: SourceInstallInspection,
    removed_services: list[str],
    stopped_pids: list[int],
    services_to_reregister: list[tuple[str, bool]],
    reregistered: list[str],
    re_register_service: bool,
) -> list[str]:
    """Return handoff failures that must block deleting the source checkout or marking cleanup done."""
    failures: list[str] = []
    if len(removed_services) < len(inspection.services):
        failures.append("could not remove all source gateway services")
    remaining_pids = [pid for pid in inspection.running_gateway_pids if pid not in stopped_pids]
    if remaining_pids:
        failures.append(f"could not stop source gateway PID(s): {', '.join(str(p) for p in remaining_pids)}")
    if re_register_service and len(reregistered) < len(services_to_reregister):
        failures.append("could not re-register bundled gateway service")
    return failures
