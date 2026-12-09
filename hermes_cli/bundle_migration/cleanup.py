"""Scoped bundle-safe cleanup for migrating an existing source install to a bundled Desktop app.

Never calls ``hermes_cli.uninstall._perform_uninstall`` wholesale:
- preserves all user data under ``HERMES_HOME`` and Electron ``userData``;
- preserves ``~/.local/bin`` on shell ``PATH`` so bundled CLI symlinks keep working;
- never touches the running bundled app or bundled ``agent-payload`` symlinks;
- refuses to delete dirty, unpushed, forked, or custom-path checkouts;
- respects active gateway turns unless ``force_stop=True``.
"""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable

from hermes_cli.bundle_migration._paths import _norm_path_key, _profile_homes, _text_references_source
from hermes_cli.bundle_migration.inspect import inspect_source_install
from hermes_cli.bundle_migration.launchers import _process_cmdline, is_valid_source_checkout
from hermes_cli.bundle_migration.models import MigrationResult, SourceInstallInspection, SourceServiceRef
from hermes_cli.bundle_migration.services import save_pending_reregister_services

_SUBPROCESS_TIMEOUT_S = 30.0
_STOP_GRACE_S = 8.0
_STOP_FORCE_S = 4.0


def _remove_path_safe(path: Path) -> bool:
    """Remove a file, symlink, or directory tree (handling Windows read-only git objects)."""
    if not (path.exists() or path.is_symlink()):
        return False
    if path.is_symlink() or path.is_file():
        path.unlink()
        return True
    from hermes_cli.uninstall import _rmtree

    _rmtree(path)
    return True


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
            cmd = _process_cmdline(pid, plat)
            if not cmd:
                # Fail closed: live PID whose cmdline cannot be read must NOT be treated as stopped.
                warnings.append(
                    f"Could not verify command line of live gateway PID {pid}; preserving source checkout."
                )
                continue
            if not _text_references_source(cmd, source_root, hermes_home, platform=plat):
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


def _remove_source_shims(shim_paths: tuple[str, ...], *, platform: str, warnings: list[str]) -> list[str]:
    removed: list[str] = []
    for raw in shim_paths:
        shim = Path(raw)
        if not (shim.exists() or shim.is_symlink()):
            continue
        try:
            shim.unlink()
            removed.append(str(shim))
        except OSError as exc:
            if platform == "win32" and shim.suffix.lower() == ".exe":
                aside = shim.with_name(f"{shim.name}.migrated.{os.getpid()}")
                try:
                    os.replace(shim, aside)
                    removed.append(str(shim))
                    continue
                except OSError as rename_exc:
                    warnings.append(f"Could not remove or rename {shim}: {rename_exc}")
                    continue
            warnings.append(f"Could not remove CLI shim {shim}: {exc}")
    if platform == "win32" and removed:
        parent = Path(removed[0]).parent
        if parent.name.lower() == "bin":
            with suppress(OSError):
                parent.rmdir()
    return removed


def _source_path_prefixes(source_root: Path, hermes_home: Path) -> set[str]:
    raw_targets = {
        str(source_root).rstrip("/"),
        str(source_root.resolve()).rstrip("/"),
        str((hermes_home / "node").resolve()).rstrip("/"),
    }
    home_str = str(Path.home().resolve()).rstrip("/")
    expanded: set[str] = set()
    for target in raw_targets:
        if not target:
            continue
        expanded.add(target)
        if target.startswith(home_str + "/"):
            suffix = target[len(home_str) :]
            expanded.add(f"~{suffix}")
            expanded.add(f"$HOME{suffix}")
            expanded.add(f"${{HOME}}{suffix}")
    return {os.path.normcase(p.rstrip("/")) for p in expanded if p}


def _entry_matches_source_prefix(entry: str, prefixes: set[str]) -> bool:
    cleaned = entry.strip().strip("\"'").rstrip("/")
    if not cleaned:
        return False
    norm = os.path.normcase(cleaned)
    return any(norm == p or norm.startswith(p + "/") for p in prefixes)


def _rewrite_posix_path_line(line: str, prefixes: set[str]) -> str | None:
    """Remove only source-owned entries from an ``export PATH=...`` / ``PATH=...`` line.

    Returns the rewritten line, the original line if unchanged, or ``None`` if the whole line
    only added source-owned entries and can be dropped cleanly.
    """
    import re

    match = re.match(r'^(\s*(?:export\s+)?PATH=)(["\']?)(.*?)(\2)(\s*(?:#.*)?)$', line)
    if not match:
        return line
    prefix_decl, quote, rhs, _, trailing = match.groups()
    segments = rhs.split(":")
    kept: list[str] = []
    removed_any = False
    for seg in segments:
        if _entry_matches_source_prefix(seg, prefixes):
            removed_any = True
        else:
            kept.append(seg)
    if not removed_any:
        return line
    non_path_refs = [seg for seg in kept if seg.strip() not in {"", "$PATH", "${PATH}"}]
    if not non_path_refs:
        return None
    return f"{prefix_decl}{quote}{':'.join(kept)}{quote}{trailing}"


def _rewrite_fish_path_line(line: str, prefixes: set[str]) -> str | None:
    """Remove only source-owned entries from ``fish_add_path`` or ``set -gx PATH`` lines."""
    import shlex

    stripped = line.strip()
    lowered = stripped.lower()
    if not (lowered.startswith("fish_add_path ") or lowered.startswith("set -gx path ") or lowered.startswith("set -x path ")):
        return line
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        return line
    indent = line[: len(line) - len(line.lstrip())]
    header_end = 1 if tokens[0].lower() == "fish_add_path" else 3
    header = tokens[:header_end]
    rest = tokens[header_end:]
    kept: list[str] = []
    removed_any = False
    for tok in rest:
        if not tok.startswith("-") and _entry_matches_source_prefix(tok, prefixes):
            removed_any = True
        else:
            kept.append(tok)
    if not removed_any:
        return line
    remaining_paths = [tok for tok in kept if not tok.startswith("-") and tok not in {"$PATH", "$fish_user_paths"}]
    if not remaining_paths:
        return None
    return indent + " ".join(shlex.quote(t) if " " in t else t for t in (*header, *kept))


def _strip_source_only_shell_path_lines(source_root: Path, hermes_home: Path, warnings: list[str]) -> list[str]:
    """Strip only *source_root* and legacy ``<home>/node`` entries from shell rc PATH lines.

    Preserves sibling entries on shared PATH lines and NEVER removes ``~/.local/bin``.
    """
    from hermes_cli.uninstall import find_shell_configs
    from utils import atomic_write_text

    prefixes = _source_path_prefixes(source_root, hermes_home)
    updated: list[str] = []
    configs = [*find_shell_configs()]
    fish_cfg = Path.home() / ".config" / "fish" / "config.fish"
    if fish_cfg.is_file() and fish_cfg not in configs:
        configs.append(fish_cfg)

    for cfg_path in configs:
        try:
            original = cfg_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            warnings.append(f"Could not read shell config {cfg_path}: {exc}")
            continue
        new_lines: list[str] = []
        changed = False
        is_fish = cfg_path.suffix == ".fish"
        for line in original.splitlines():
            rewritten = (
                _rewrite_fish_path_line(line, prefixes) if is_fish else _rewrite_posix_path_line(line, prefixes)
            )
            if rewritten != line:
                changed = True
            if rewritten is not None:
                new_lines.append(rewritten)
        if not changed:
            continue
        new_content = "\n".join(new_lines) + ("\n" if original.endswith("\n") else "")
        try:
            atomic_write_text(cfg_path, new_content, preserve_mode=True)
            updated.append(str(cfg_path))
        except OSError as exc:
            warnings.append(f"Could not update shell config {cfg_path}: {exc}")
    return updated


def _normalize_windows_path_entry(raw: str) -> str:
    expanded = os.path.expandvars(raw.strip().strip('"'))
    return expanded.replace("/", "\\").rstrip("\\").lower()


def _path_is_same_or_inside(entry_norm: str, removed_norm: str) -> bool:
    return bool(removed_norm) and (entry_norm == removed_norm or entry_norm.startswith(f"{removed_norm}\\"))


def _clean_windows_source_env(
    hermes_home: Path,
    *,
    removed_dirs: list[Path],
    removed_portable_git: bool,
) -> list[str]:
    """Remove Windows User PATH entries ONLY for directories actually removed during migration."""
    from hermes_cli.uninstall import _edit_user_environment

    targets = [
        _normalize_windows_path_entry(str(path))
        for path in removed_dirs
        if str(path).strip()
    ]
    cleaned: list[str] = []
    if targets:
        def _strip_removed_dirs(winreg, key, removed):
            try:
                path_value, path_type = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                return
            kept: list[str] = []
            for entry in (e for e in path_value.split(";") if e):
                norm_entry = _normalize_windows_path_entry(entry)
                if any(_path_is_same_or_inside(norm_entry, target) for target in targets):
                    removed.append(entry)
                else:
                    kept.append(entry)
            if removed:
                winreg.SetValueEx(key, "Path", 0, path_type, ";".join(kept))

        cleaned.extend(_edit_user_environment(_strip_removed_dirs, warn_label="Could not edit User PATH in registry"))
    if removed_portable_git:
        def _drop_git_bash(winreg, key, removed):
            try:
                winreg.QueryValueEx(key, "HERMES_GIT_BASH_PATH")
                winreg.DeleteValue(key, "HERMES_GIT_BASH_PATH")
                removed.append("HERMES_GIT_BASH_PATH")
            except OSError:
                return

        cleaned.extend(_edit_user_environment(_drop_git_bash, warn_label="Could not clear HERMES_GIT_BASH_PATH"))
    return cleaned


def _prune_stale_update_installs(
    hermes_home: Path,
    keys_to_prune: tuple[str, ...],
    warnings: list[str],
) -> list[str]:
    if not keys_to_prune:
        return []
    from hermes_cli.config import atomic_config_replace
    from hermes_cli.config_backend import CONFIG_FILENAME, get_config_backend

    backend = get_config_backend()
    if not backend.exists(hermes_home):
        return []
    cfg_path = hermes_home / CONFIG_FILENAME
    try:
        cfg = backend.read_user_doc(hermes_home)
    except (OSError, ValueError) as exc:
        warnings.append(f"Could not read {cfg_path} to prune update.installs: {exc}")
        return []
    if not isinstance(cfg, dict):
        return []
    update_cfg = cfg.get("update")
    if not isinstance(update_cfg, dict):
        return []
    installs = update_cfg.get("installs")
    if not isinstance(installs, dict):
        return []
    pruned: list[str] = []
    for sha16 in keys_to_prune:
        if sha16 in installs:
            installs.pop(sha16, None)
            pruned.append(f"update.installs.{sha16}")
    if not pruned:
        return []
    if not installs:
        update_cfg.pop("installs", None)
    if not update_cfg:
        cfg.pop("update", None)
    try:
        atomic_config_replace(cfg_path, cfg)
    except (OSError, ValueError) as exc:
        warnings.append(f"Could not save pruned {cfg_path}: {exc}")
        return []
    return pruned


def _remove_source_runtime_trees(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str,
    warnings: list[str],
) -> list[str]:
    """Delete source-only runtime trees (PortableGit, legacy Node, source PM install state)."""
    removed: list[str] = []
    if platform == "win32":
        for sub in ("git", "node"):
            target = hermes_home / sub
            if target.exists():
                try:
                    _remove_path_safe(target)
                    removed.append(str(target))
                except OSError as exc:
                    warnings.append(f"Could not remove {target}: {exc}")
    else:
        from hermes_cli.uninstall import remove_legacy_runtime_trees, remove_node_symlinks

        for path in remove_node_symlinks(hermes_home):
            removed.append(str(path))
        for path in remove_legacy_runtime_trees(hermes_home):
            removed.append(str(path))

    try:
        from pm.environments import install_key

        state_dir = hermes_home / "installs" / install_key(source_root)
        if state_dir.is_dir():
            _remove_path_safe(state_dir)
            removed.append(str(state_dir))
    except (ImportError, OSError, ValueError) as exc:
        warnings.append(f"Could not remove source PM state dir: {exc}")
    return removed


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


def _remove_gui_leftovers(
    gui_leftovers: tuple[str, ...],
    *,
    running_app_path: Path | None,
    warnings: list[str],
) -> list[str]:
    removed_gui: list[str] = []
    running_key = _norm_path_key(running_app_path) if running_app_path is not None else None
    for raw_gui in gui_leftovers:
        gui_path = Path(raw_gui)
        if running_key is not None and _norm_path_key(gui_path) == running_key:
            continue
        try:
            if _remove_path_safe(gui_path):
                removed_gui.append(str(gui_path))
        except OSError as exc:
            warnings.append(f"Could not remove source GUI artifact {gui_path}: {exc}")
    return removed_gui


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


def _windows_removed_path_dirs(
    home: Path,
    *,
    target_root: Path | None,
    deleted_checkout: bool,
    removed_shims: list[str],
    removed_runtimes: list[str],
) -> list[Path]:
    dirs: list[Path] = [Path(p) for p in removed_runtimes]
    if deleted_checkout and target_root is not None:
        dirs.append(target_root)
    managed_bin = home / "bin"
    if removed_shims and not managed_bin.exists():
        dirs.append(managed_bin)
    return dirs


def _cleanup_dangling_artifacts_only(
    inspection: SourceInstallInspection,
    *,
    home: Path,
    platform: str,
    re_register_service: bool,
    remove_service_fn: Callable[[SourceServiceRef, str, list[str]], bool] | None,
    reregister_service_fn: Callable[[str, bool, Path], bool] | None,
    warnings: list[str],
) -> MigrationResult:
    if not inspection.dangling_shims and not inspection.services:
        return MigrationResult(
            ok=True,
            status="nothing_to_migrate",
            source_root=None,
            deleted_checkout=False,
            warnings=tuple(warnings),
        )
    removed_services, services_to_reregister = _remove_source_services(
        inspection.services, platform=platform, remove_service_fn=remove_service_fn, warnings=warnings
    )
    reregistered = _reregister_bundled_services(
        services_to_reregister,
        home=home,
        re_register_service=re_register_service,
        reregister_service_fn=reregister_service_fn,
        warnings=warnings,
    )
    removed_shims = _remove_source_shims(inspection.dangling_shims, platform=platform, warnings=warnings)
    cleaned_path = (
        _clean_windows_source_env(
            home,
            removed_dirs=_windows_removed_path_dirs(
                home, target_root=None, deleted_checkout=False, removed_shims=removed_shims, removed_runtimes=[]
            ),
            removed_portable_git=False,
        )
        if platform == "win32" and removed_shims
        else []
    )
    handoff_failures = _collect_handoff_failures(
        inspection=inspection,
        removed_services=removed_services,
        stopped_pids=[],
        services_to_reregister=services_to_reregister,
        reregistered=reregistered,
        re_register_service=re_register_service,
    )
    if handoff_failures:
        return MigrationResult(
            ok=False,
            status="failed",
            source_root=None,
            deleted_checkout=False,
            removed_services=tuple(removed_services),
            reregistered_services=tuple(reregistered),
            removed_shims=tuple(removed_shims),
            cleaned_path_entries=tuple(cleaned_path),
            warnings=tuple(warnings),
            error="Could not finish leftover source service handoff: " + "; ".join(handoff_failures),
        )
    return MigrationResult(
        ok=True,
        status="cleaned_dangling_shims",
        source_root=None,
        deleted_checkout=False,
        removed_services=tuple(removed_services),
        reregistered_services=tuple(reregistered),
        removed_shims=tuple(removed_shims),
        cleaned_path_entries=tuple(cleaned_path),
        warnings=tuple(warnings),
    )


def _collect_handoff_failures(
    *,
    inspection: SourceInstallInspection,
    removed_services: list[str],
    stopped_pids: list[int],
    services_to_reregister: list[tuple[str, bool]],
    reregistered: list[str],
    re_register_service: bool,
) -> list[str]:
    """Return handoff failures that must block deleting the source checkout fallback."""
    failures: list[str] = []
    if len(removed_services) < len(inspection.services):
        failures.append("could not remove all source gateway services")
    remaining_pids = [pid for pid in inspection.running_gateway_pids if pid not in stopped_pids]
    if remaining_pids:
        failures.append(f"could not stop source gateway PID(s): {', '.join(str(p) for p in remaining_pids)}")
    if re_register_service and len(reregistered) < len(services_to_reregister):
        failures.append("could not re-register bundled gateway service")
    return failures


def migrate_from_source(
    *,
    source_root: Path | None = None,
    hermes_home: Path | None = None,
    delete_checkout: bool = True,
    force_stop: bool = False,
    re_register_service: bool = True,
    running_bundle_root: Path | None = None,
    running_app_path: Path | None = None,
    bundle_version: str | None = None,
    bundle_commit: str | None = None,
    bundle_commit_date: int | None = None,
    platform: str | None = None,
    git_cmd: str | None = None,
    stop_pids_fn: Callable[[tuple[int, ...], Path, list[str]], list[int]] | None = None,
    remove_service_fn: Callable[[SourceServiceRef, str, list[str]], bool] | None = None,
    reregister_service_fn: Callable[[str, bool, Path], bool] | None = None,
) -> MigrationResult:
    """Execute a scoped, bundle-safe migration off a source install (keeping all user data)."""
    plat = platform or sys.platform
    inspection = inspect_source_install(
        hermes_home,
        explicit_source_root=source_root,
        running_bundle_root=running_bundle_root,
        running_app_path=running_app_path,
        bundle_version=bundle_version,
        bundle_commit=bundle_commit,
        bundle_commit_date=bundle_commit_date,
        platform=plat,
        git_cmd=git_cmd,
    )
    home = Path(inspection.hermes_home)
    warnings: list[str] = list(inspection.warnings)

    if not inspection.found:
        if source_root is not None:
            return MigrationResult(
                ok=False,
                status="refused",
                source_root=str(source_root),
                deleted_checkout=False,
                error=f"Refusing to migrate {source_root}: not a valid git source checkout.",
                warnings=tuple(warnings),
            )
        return _cleanup_dangling_artifacts_only(
            inspection,
            home=home,
            platform=plat,
            re_register_service=re_register_service,
            remove_service_fn=remove_service_fn,
            reregister_service_fn=reregister_service_fn,
            warnings=warnings,
        )

    assert inspection.source_root is not None
    target_root = Path(inspection.source_root)

    if not is_valid_source_checkout(target_root, hermes_home=home, running_bundle_root=running_bundle_root):
        return MigrationResult(
            ok=False,
            status="refused",
            source_root=str(target_root),
            deleted_checkout=False,
            error=f"Refusing to migrate {target_root}: not a valid git source checkout.",
            warnings=tuple(warnings),
        )

    if delete_checkout and not inspection.can_delete_checkout:
        reasons = ", ".join(inspection.git.keep_reasons) if inspection.git else "unsafe_checkout"
        return MigrationResult(
            ok=False,
            status="refused",
            source_root=str(target_root),
            deleted_checkout=False,
            error=f"Refusing to delete {target_root} ({reasons}); retry with --keep-checkout to switch gateway & CLI only.",
            warnings=tuple(warnings),
        )

    if inspection.live_work_units and not force_stop:
        return MigrationResult(
            ok=False,
            status="live_work_blocked",
            source_root=str(target_root),
            deleted_checkout=False,
            live_work_units=inspection.live_work_units,
            error="Active gateway work is in progress; confirm force-stop before migrating.",
            warnings=tuple(warnings),
        )

    # 1. Stop & remove source-owned gateway/dashboard services + running source gateway processes.
    removed_services, services_to_reregister = _remove_source_services(
        inspection.services, platform=plat, remove_service_fn=remove_service_fn, warnings=warnings
    )
    stopped_pids = (
        stop_pids_fn(inspection.running_gateway_pids, home, warnings)
        if stop_pids_fn is not None
        else _stop_source_gateway_pids(
            inspection.running_gateway_pids, home, warnings, source_root=target_root, platform=plat
        )
    )

    # 2. Re-register gateway service against the bundled runtime BEFORE removing the source checkout.
    reregistered = _reregister_bundled_services(
        services_to_reregister,
        home=home,
        re_register_service=re_register_service,
        reregister_service_fn=reregister_service_fn,
        warnings=warnings,
    )

    handoff_failures = _collect_handoff_failures(
        inspection=inspection,
        removed_services=removed_services,
        stopped_pids=stopped_pids,
        services_to_reregister=services_to_reregister,
        reregistered=reregistered,
        re_register_service=re_register_service,
    )
    if handoff_failures:
        return MigrationResult(
            ok=False,
            status="refused",
            source_root=str(target_root),
            deleted_checkout=False,
            stopped_pids=tuple(stopped_pids),
            removed_services=tuple(removed_services),
            reregistered_services=tuple(reregistered),
            warnings=tuple(warnings),
            error="Preserved source checkout because handoff did not complete: " + "; ".join(handoff_failures),
        )

    # 3. Remove source-owned CLI shims & source-only PATH entries (keeping ~/.local/bin intact).
    all_shims = tuple(dict.fromkeys((*inspection.cli_shims, *inspection.dangling_shims)))
    removed_shims = _remove_source_shims(all_shims, platform=plat, warnings=warnings)
    cleaned_path_entries: list[str] = []
    if plat != "win32":
        cleaned_path_entries.extend(_strip_source_only_shell_path_lines(target_root, home, warnings))

    # 4. Remove source-built GUI leftovers (never Electron userData or running bundled app).
    removed_gui = _remove_gui_leftovers(
        inspection.gui_leftovers, running_app_path=running_app_path, warnings=warnings
    )

    # 5. Delete checkout + source-only runtimes (only when clean, confirmed, and handoff succeeded).
    deleted_checkout = False
    removed_runtimes: list[str] = []
    if delete_checkout and inspection.can_delete_checkout:
        try:
            deleted_checkout = bool(_remove_path_safe(target_root))
        except OSError as exc:
            warnings.append(f"Could not fully remove source checkout {target_root}: {exc}")
        removed_runtimes = _remove_source_runtime_trees(target_root, home, platform=plat, warnings=warnings)

    if plat == "win32":
        removed_git = any(Path(p).name.lower() == "git" for p in removed_runtimes)
        cleaned_path_entries.extend(
            _clean_windows_source_env(
                home,
                removed_dirs=_windows_removed_path_dirs(
                    home,
                    target_root=target_root,
                    deleted_checkout=deleted_checkout,
                    removed_shims=removed_shims,
                    removed_runtimes=removed_runtimes,
                ),
                removed_portable_git=removed_git,
            )
        )

    pruned_keys = _prune_stale_update_installs(home, inspection.stale_install_keys, warnings)

    return MigrationResult(
        ok=True,
        status="migrated" if deleted_checkout else "switched_only",
        source_root=str(target_root),
        deleted_checkout=deleted_checkout,
        stopped_pids=tuple(stopped_pids),
        removed_services=tuple(removed_services),
        reregistered_services=tuple(reregistered),
        removed_shims=tuple(removed_shims),
        removed_gui_leftovers=tuple(removed_gui),
        removed_runtime_trees=tuple(removed_runtimes),
        pruned_config_keys=tuple(pruned_keys),
        cleaned_path_entries=tuple(cleaned_path_entries),
        warnings=tuple(warnings),
    )


def _print_dry_run_preview(inspection: SourceInstallInspection, *, keep_checkout: bool, as_json: bool) -> None:
    import json

    if as_json:
        payload = {"dry_run": True, "would_delete_checkout": bool(inspection.can_delete_checkout and not keep_checkout)}
        payload.update(inspection.to_dict())
        print(json.dumps(payload))
        return
    if not inspection.found and not inspection.dangling_shims and not inspection.services:
        print("[dry-run] No source install or dangling source artifacts found.")
        return
    print("[dry-run] Planned bundle-safe source migration (no files modified):")
    if inspection.source_root:
        action = "DELETE" if (inspection.can_delete_checkout and not keep_checkout) else "KEEP"
        print(f"  Source checkout: {inspection.source_root} ({action})")
    if inspection.services:
        print(f"  Services to replace: {', '.join(s.identifier for s in inspection.services)}")
    shims = (*inspection.cli_shims, *inspection.dangling_shims)
    if shims:
        print(f"  CLI shims to remove: {', '.join(shims)}")
    if inspection.downgrade_risk.warning:
        print(f"  Warning: {inspection.downgrade_risk.warning}")
    print(f"  User data preserved: {inspection.hermes_home}")


def _confirm_cli_migration(
    inspection: SourceInstallInspection,
    *,
    keep_checkout: bool,
    as_json: bool,
) -> bool:
    """Require explicit interactive ``yes`` confirmation unless ``--yes`` was supplied."""
    import json

    if as_json or not sys.stdin.isatty():
        err = "Confirmation required: pass --yes to run source migration non-interactively."
        if as_json:
            print(
                json.dumps(
                    MigrationResult(
                        ok=False,
                        status="refused",
                        source_root=inspection.source_root,
                        deleted_checkout=False,
                        error=err,
                    ).to_dict()
                )
            )
        else:
            print(err, file=sys.stderr)
        return False

    if inspection.source_root:
        will_delete = inspection.can_delete_checkout and not keep_checkout
        verb = "DELETE" if will_delete else "keep"
        print(f"Target source checkout: {inspection.source_root} (will {verb})")
    if inspection.services:
        print(f"Source services to replace: {', '.join(s.identifier for s in inspection.services)}")
    if inspection.downgrade_risk.warning:
        print(f"WARNING: {inspection.downgrade_risk.warning}")
    print(f"User data ({inspection.hermes_home}) will NOT be touched.")
    try:
        reply = input("Type 'yes' to continue: ")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return False
    if reply.strip().lower() != "yes":
        print("Cancelled.", file=sys.stderr)
        return False
    return True


def cleanup_source_install_cli(args) -> int:
    """Handler shared by ``hermes uninstall --migrate-from-source`` and ``python -m hermes_cli.bundle_migration``."""
    import json

    as_json = bool(getattr(args, "json", False))
    running_app = Path(args.running_app_path) if getattr(args, "running_app_path", None) else None
    raw_migrate = getattr(args, "migrate_from_source", None)
    raw_source_root = getattr(args, "source_root", None)
    raw_explicit = raw_migrate if raw_migrate is not None else raw_source_root
    if raw_explicit is not None and not str(raw_explicit).strip():
        err = "Explicit source checkout path cannot be empty."
        if as_json:
            print(
                json.dumps(
                    MigrationResult(
                        ok=False,
                        status="refused",
                        source_root="",
                        deleted_checkout=False,
                        error=err,
                    ).to_dict()
                )
            )
        else:
            print(f"Error: {err}", file=sys.stderr)
        return 2
    explicit_src = Path(raw_explicit) if raw_explicit is not None else None
    commit_date_raw = getattr(args, "bundle_commit_date", None)
    commit_date = int(commit_date_raw) if commit_date_raw is not None else None
    keep_checkout = bool(getattr(args, "keep_checkout", False))

    bundle_version = getattr(args, "bundle_version", None)
    bundle_commit = getattr(args, "bundle_commit", None)

    def _run_inspect() -> SourceInstallInspection:
        return inspect_source_install(
            explicit_source_root=explicit_src,
            running_app_path=running_app,
            bundle_version=bundle_version,
            bundle_commit=bundle_commit,
            bundle_commit_date=commit_date,
        )

    if getattr(args, "inspect_source_migration", False) or getattr(args, "command", None) == "inspect":
        inspection = _run_inspect()
        print(json.dumps(inspection.to_dict()) if as_json else json.dumps(inspection.to_dict(), indent=2))
        return 0

    if getattr(args, "dry_run", False):
        inspection = _run_inspect()
        _print_dry_run_preview(inspection, keep_checkout=keep_checkout, as_json=as_json)
        return 0

    if not getattr(args, "yes", False):
        inspection = _run_inspect()
        if not inspection.found and explicit_src is None and not inspection.dangling_shims and not inspection.services:
            res = MigrationResult(ok=True, status="nothing_to_migrate", source_root=None, deleted_checkout=False)
            print(json.dumps(res.to_dict()) if as_json else "Nothing to migrate.")
            return 0
        if not _confirm_cli_migration(inspection, keep_checkout=keep_checkout, as_json=as_json):
            return 1

    result = migrate_from_source(
        source_root=explicit_src,
        delete_checkout=not keep_checkout,
        force_stop=bool(getattr(args, "force_stop", False)),
        re_register_service=not bool(getattr(args, "no_reregister_service", False)),
        running_app_path=running_app,
        bundle_version=getattr(args, "bundle_version", None),
        bundle_commit=getattr(args, "bundle_commit", None),
        bundle_commit_date=commit_date,
    )
    if as_json:
        print(json.dumps(result.to_dict()))
    else:
        if result.ok:
            print(f"Source migration complete ({result.status}).")
        else:
            print(f"Source migration did not complete ({result.status}): {result.error or ''}", file=sys.stderr)
    return 0 if result.ok else 1
