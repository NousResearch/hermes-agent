"""Scoped bundle-safe cleanup for migrating an existing source install to a bundled Desktop app.

Never calls ``hermes_cli.uninstall._perform_uninstall`` wholesale:
- preserves all user data under ``HERMES_HOME`` and Electron ``userData``;
- preserves ``~/.local/bin`` on shell ``PATH`` so bundled CLI symlinks keep working;
- never touches the running bundled app or bundled ``agent-payload`` symlinks;
- refuses to delete dirty, unpushed, forked, or custom-path checkouts;
- respects active gateway turns unless ``force_stop=True``.
"""

from __future__ import annotations

import contextlib
import threading
from contextlib import suppress
import os
from pathlib import Path
import sys
from typing import Any, Callable

from hermes_cli.bundle_migration._paths import _norm_path_key
from hermes_cli.bundle_migration.inspect import inspect_source_install
from hermes_cli.bundle_migration.launchers import is_valid_source_checkout
from hermes_cli.bundle_migration.models import MigrationResult, SourceInstallInspection, SourceServiceRef
from hermes_cli.bundle_migration.pending_state import bundle_migration_lock
from hermes_cli.bundle_migration.profile_wrappers import bundled_hermes_command, repoint_source_profile_wrappers
from hermes_cli.bundle_migration.service_handoff import (
    _collect_handoff_failures,
    _preflight_service_removability,
    _remove_source_services,
    _reregister_bundled_services,
    _stop_source_gateway_pids,
)
from hermes_cli.bundle_migration.shim_repair import desktop_launcher_blocker, switch_desktop_launcher
from hermes_cli.bundle_migration.state_compat import state_compat_migration_refusal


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


def _remove_source_shims(
    shim_paths: tuple[str, ...], *, platform: str, warnings: list[str], desktop_home: Path | None = None,
) -> list[str]:
    removed: list[str] = []
    for index, raw in enumerate(shim_paths):
        if desktop_home is not None:
            if reason := switch_desktop_launcher(Path(raw), desktop_home, platform, shim_paths[index + 1:]):
                warnings.append(reason)
            else:
                removed.append(raw)
            continue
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


def _source_path_matcher(source_root: Path, hermes_home: Path, deleting: bool) -> Callable[[str], bool]:
    raw_targets = {str(source_root).rstrip("/"), str(source_root.resolve()).rstrip("/")}
    if deleting:
        raw_targets.add(str((hermes_home / "node").resolve()).rstrip("/"))
    else:
        # Retaining the tree also retains its tools and the separately installed Node runtime.
        raw_targets = {f"{root}/{env}/bin" for root in raw_targets for env in (".hermes", "venv", ".venv")}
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
    paths = {os.path.normcase(p.rstrip("/")) for p in expanded if p}

    def matches(entry: str) -> bool:
        norm = os.path.normcase(entry.strip().strip("\"'").rstrip("/"))
        return norm in paths or (deleting and any(norm.startswith(p + "/") for p in paths))

    return matches


def _rewrite_posix_path_line(line: str, matches: Callable[[str], bool]) -> str | None:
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
        if matches(seg):
            removed_any = True
        else:
            kept.append(seg)
    if not removed_any:
        return line
    non_path_refs = [seg for seg in kept if seg.strip() not in {"", "$PATH", "${PATH}"}]
    if not non_path_refs:
        return None
    return f"{prefix_decl}{quote}{':'.join(kept)}{quote}{trailing}"


def _rewrite_fish_path_line(line: str, matches: Callable[[str], bool]) -> str | None:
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
        if not tok.startswith("-") and matches(tok):
            removed_any = True
        else:
            kept.append(tok)
    if not removed_any:
        return line
    remaining_paths = [tok for tok in kept if not tok.startswith("-") and tok not in {"$PATH", "$fish_user_paths"}]
    if not remaining_paths:
        return None
    return indent + " ".join(shlex.quote(t) if " " in t else t for t in (*header, *kept))


def _strip_source_only_shell_path_lines(
    source_root: Path, hermes_home: Path, warnings: list[str], *, deleting: bool,
) -> list[str]:
    """Remove source launcher directories, or entire subtrees only during a full uninstall."""
    from hermes_cli.uninstall import find_shell_configs
    from utils import atomic_write_text

    matches = _source_path_matcher(source_root, hermes_home, deleting)
    updated: list[str] = []
    configs = [*find_shell_configs()]
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()  # install.sh writes fish's line there
    config_home = Path(xdg_config) if os.path.isabs(xdg_config) else Path.home() / ".config"
    fish_cfg = config_home / "fish" / "config.fish"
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
                _rewrite_fish_path_line(line, matches) if is_fish else _rewrite_posix_path_line(line, matches)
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


def _generated_source_entry(entry: Path, source_root: Path) -> bool:
    """A checkout icon or comment alone doesn't make a menu entry ours."""
    from hermes_cli import linux_desktop_entry as menu

    if entry.suffix != ".desktop" or entry.is_symlink() or not entry.is_file():
        return False
    try:
        text = entry.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return False
    renderers = {
        menu.LEGACY_DESKTOP_ENTRY_NAME: (menu._render_legacy_alias_entry,),
        menu.LINK_ENTRY_NAME: (menu._render_link_entry,),
    }.get(entry.name, (menu.render_desktop_entry, menu._render_menu_entry))
    commands = (source_root / folder / "bin" / "hermes" for folder in (".hermes", "venv", ".venv"))
    return any(
        text == render(f"{menu._quote_exec_arg(str(command))} {tail}", icon)
        for command in commands
        for render in renderers
        for tail in ("desktop", "desktop --skip-build")
        for icon in ("hermes", str(menu.icon_path(source_root)))
    )


def _remove_gui_leftovers(
    gui_leftovers: tuple[str, ...],
    *,
    desktop_root: Path | None,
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
            if desktop_root is not None:
                if not _generated_source_entry(gui_path, desktop_root):
                    continue
                gui_path.unlink()
            elif not _remove_path_safe(gui_path):
                continue
            removed_gui.append(str(gui_path))
        except OSError as exc:
            warnings.append(f"Could not remove source GUI artifact {gui_path}: {exc}")
    return removed_gui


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
    force_stop: bool = False,
    re_register_service: bool,
    stop_pids_fn: Callable[[tuple[int, ...], Path, list[str]], list[int]] | None = None,
    remove_service_fn: Callable[[SourceServiceRef, str, list[str]], bool] | None,
    reregister_service_fn: Callable[[str, bool, Path], bool] | None,
    warnings: list[str],
    desktop_switch: bool,
) -> MigrationResult:
    if not inspection.dangling_shims and not inspection.services:
        return MigrationResult(
            ok=True,
            status="nothing_to_migrate",
            source_root=None,
            deleted_checkout=False,
            warnings=tuple(warnings),
        )
    if inspection.live_work_units and not force_stop:
        return MigrationResult(
            ok=False,
            status="live_work_blocked",
            source_root=None,
            deleted_checkout=False,
            live_work_units=inspection.live_work_units,
            error="Active gateway work is in progress; confirm force-stop before cleaning up leftover source services.",
            warnings=tuple(warnings),
        )
    # Verify every OS service definition can actually be removed BEFORE signaling any live gateway,
    # so a non-root user never kills a system-unit gateway whose unit cannot be removed or replaced.
    if remove_service_fn is None:
        unremovable = _preflight_service_removability(inspection.services, platform=platform, warnings=warnings)
        if unremovable:
            return MigrationResult(
                ok=False,
                status="failed",
                source_root=None,
                deleted_checkout=False,
                warnings=tuple(warnings),
                error=(
                    "Cannot modify leftover source service(s) ("
                    + ", ".join(unremovable)
                    + "); running gateways and leftover services were left untouched."
                ),
            )
    # Stop and verify any surviving source gateway BEFORE removing dangling units or re-registering replacements,
    # so a failed PID stop leaves the dangling unit intact for the next retry.
    dangling_roots_by_pid = {
        pid: tuple(Path(r) for r in roots) for pid, roots in inspection.running_gateway_allowed_roots
    }
    stopped_pids = (
        stop_pids_fn(inspection.running_gateway_pids, home, warnings)
        if stop_pids_fn is not None
        else _stop_source_gateway_pids(
            inspection.running_gateway_pids,
            home,
            warnings,
            source_root=None,
            allowed_roots_by_pid=dangling_roots_by_pid,
            expected_start_times=dict(inspection.running_gateway_start_times),
            platform=platform,
        )
    )
    unstopped_pids = [pid for pid in inspection.running_gateway_pids if pid not in set(stopped_pids)]
    if unstopped_pids:
        return MigrationResult(
            ok=False,
            status="failed",
            source_root=None,
            deleted_checkout=False,
            stopped_pids=tuple(stopped_pids),
            warnings=tuple(warnings),
            error=(
                "Could not stop surviving source gateway process(es) ("
                + ", ".join(str(p) for p in unstopped_pids)
                + "); leftover source services were left untouched."
            ),
        )
    removed_services, services_to_reregister = _remove_source_services(
        inspection.services,
        home=home,
        platform=platform,
        re_register_service=re_register_service,
        remove_service_fn=remove_service_fn,
        warnings=warnings,
    )
    reregistered, clear_failures = _reregister_bundled_services(
        services_to_reregister,
        home=home,
        platform=platform,
        re_register_service=re_register_service,
        reregister_service_fn=reregister_service_fn,
        warnings=warnings,
    )
    removed_shims = _remove_source_shims(
        inspection.dangling_shims, platform=platform, warnings=warnings, desktop_home=home if desktop_switch else None,
    )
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
        stopped_pids=stopped_pids,
        services_to_reregister=services_to_reregister,
        reregistered=reregistered,
        re_register_service=re_register_service,
        clear_failures=clear_failures,
    )
    if desktop_switch and len(removed_shims) != len(inspection.dangling_shims):
        handoff_failures.append("Could not replace all source launchers")
    if handoff_failures:
        return MigrationResult(
            ok=False,
            status="failed",
            source_root=None,
            deleted_checkout=False,
            stopped_pids=tuple(stopped_pids),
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
        stopped_pids=tuple(stopped_pids),
        removed_services=tuple(removed_services),
        reregistered_services=tuple(reregistered),
        removed_shims=tuple(removed_shims),
        cleaned_path_entries=tuple(cleaned_path),
        warnings=tuple(warnings),
    )


_CUSTODY: dict[str, Any] = {}  # checkout -> the updater lock this migration holds on it
_CUSTODY_SERIAL = threading.RLock()  # migrations in other threads take turns; nesting another root is refused


@contextlib.contextmanager
def _checkout_custody(home: Path, source_root: Path | None, running_bundle_root: Path | None, platform: str | None):
    """Hold the source checkout's updater lock (``hermes_cli.update_lock``) for the whole handoff, so a
    `hermes update` of the old install cannot start during it; yields a refusal when it cannot be taken."""
    from hermes_cli.bundle_migration.inspect import detect_source_root
    from hermes_cli.update_lock import UpdateLock

    root, _via, _dangling = detect_source_root(home, running_bundle_root=running_bundle_root,
                                               explicit_source_root=source_root, platform=platform)
    if root is None or not (root / ".git").exists():
        yield None
        return
    with _CUSTODY_SERIAL:
        key = os.path.normcase(str(root))
        if (other := next((held for held in _CUSTODY if held != key), None)) is not None:
            # UpdateLock tracks one checkout lock per process: a second root here would overwrite the first.
            yield MigrationResult(ok=False, status="refused", source_root=str(root), deleted_checkout=False,
                                  error=(f"Another switch in this process already holds the checkout at {other}; "
                                         "a second checkout cannot be switched until it finishes. Nothing was changed."))
            return
        lock = UpdateLock(install_root=root)
        if not lock.acquire_checkout(root):
            yield _custody_refusal(root, lock.holder)
            return
        _CUSTODY[key] = lock
        try:
            yield None
        finally:
            _release_checkout_custody(root)


def _custody_refusal(root: Path, holder) -> MigrationResult:
    if holder is not None and getattr(holder, "pid", 0):
        error = (f"Your previous Hermes install is updating right now (process {holder.pid}). Let it finish, "
                 "then reopen Hermes to switch to this app. Nothing was changed.")
    else:
        reason = getattr(holder, "reason", None) or "its lock file could not be opened"
        error = (f"Hermes could not lock your previous install at {root} to switch it safely: {reason}. "
                 "Fix that (or remove the folder yourself), then reopen Hermes. Nothing was changed.")
    return MigrationResult(ok=False, status="refused", source_root=str(root), deleted_checkout=False, error=error)


def _release_checkout_custody(root: Path) -> None:
    """Let go of *root*'s lock only (another checkout's custody is not this call's)."""
    lock = _CUSTODY.pop(os.path.normcase(str(root)), None)
    if lock is not None:
        lock.release()


def migrate_from_source(
    *,
    source_root: Path | None = None,
    hermes_home: Path | None = None,
    delete_checkout: bool = True,
    require_compatible: bool = False,
    confirmed_downgrade: bool = False,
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
    bundled_cli_fn: Callable[[], Path | None] | None = None,
) -> MigrationResult:
    """Execute a scoped, bundle-safe migration off a source install (keeping all user data)."""
    from hermes_constants import get_default_hermes_root

    lock_home = (
        Path(hermes_home).expanduser().resolve()
        if hermes_home is not None
        else get_default_hermes_root().resolve()
    )
    try:
        with bundle_migration_lock(lock_home), _checkout_custody(
                lock_home, source_root, running_bundle_root, platform) as busy:
            if busy is not None:
                return busy
            return _migrate_from_source_locked(
                source_root=source_root,
                hermes_home=lock_home,
                delete_checkout=delete_checkout,
                require_compatible=require_compatible,
                confirmed_downgrade=confirmed_downgrade,
                force_stop=force_stop,
                re_register_service=re_register_service,
                running_bundle_root=running_bundle_root,
                running_app_path=running_app_path,
                bundle_version=bundle_version,
                bundle_commit=bundle_commit,
                bundle_commit_date=bundle_commit_date,
                platform=platform,
                git_cmd=git_cmd,
                stop_pids_fn=stop_pids_fn,
                remove_service_fn=remove_service_fn,
                reregister_service_fn=reregister_service_fn,
                bundled_cli_fn=bundled_cli_fn,
            )
    except TimeoutError:
        return MigrationResult(
            ok=False,
            status="failed",
            source_root=str(source_root) if source_root is not None else None,
            deleted_checkout=False,
            error=f"Another bundle migration is already in progress for {lock_home}.",
        )


def _desktop_handoff_blocker(
    inspection: SourceInstallInspection, shims: tuple[str, ...], home: Path, platform: str,
) -> str | None:
    # Only gateways have a bundled re-registration path. A dashboard may be serving live requests.
    if any(service.kind == "launchd_dashboard" for service in inspection.services):
        return "Cannot replace a source dashboard LaunchAgent."
    for raw in shims:
        if reason := desktop_launcher_blocker(Path(raw), home, platform, shims):
            return reason
    return None


def _source_update_refusal(inspection: SourceInstallInspection, warnings: list[str]) -> MigrationResult | None:
    """The old install is updating itself (it holds its checkout's updater lock): switching now would race its
    checkout rewrite (#125437 V). Checked before every deferral: the update's autostash makes the checkout
    read as modified."""
    if not inspection.running_update_pids:
        return None
    named = [str(p) for p in inspection.running_update_pids if p > 0]
    return MigrationResult(
        ok=False,
        status="refused",
        source_root=inspection.source_root,
        deleted_checkout=False,
        warnings=tuple(warnings),
        error=("Your previous Hermes install is still running `hermes update`"
               + (f" (process {', '.join(named)})" if named else "")
               + ". Let it finish or close its window, then reopen Hermes to switch to this app. "
               "Nothing was changed."),
    )


def _stop_source_dashboards(
    inspection: SourceInstallInspection,
    home: Path,
    warnings: list[str],
    *,
    source_root: Path,
    platform: str,
    stop_pids_fn: Callable[[tuple[int, ...], Path, list[str]], list[int]] | None,
) -> list[int]:
    """The old dashboard serves the old layout to whatever opens it (the Start-menu entry, #125437 V). It is
    stopped after the gateways by the same matcher that found it (``live_cli``), each PID alone."""
    from hermes_cli.bundle_migration.live_cli import stop_source_dashboards

    pids = inspection.running_dashboard_pids
    if not pids:
        return []
    if stop_pids_fn is not None:
        return stop_pids_fn(pids, home, warnings)
    return stop_source_dashboards(pids, source_root, home, warnings,
                                  expected_start_times=dict(inspection.running_dashboard_start_times),
                                  platform=platform)


def _check_migration_preflight(
    inspection: SourceInstallInspection,
    home: Path,
    *,
    source_root: Path | None,
    require_compatible: bool,
    desktop_switch: bool,
    bundle_version: str | None,
    bundle_commit: str | None,
    warnings: tuple[str, ...],
) -> MigrationResult | None:
    risk = inspection.downgrade_risk
    if (
        desktop_switch
        and inspection.found
        and (source_root is None or not inspection.git or not inspection.git.safe_to_switch)
    ):
        return MigrationResult(
            ok=False,
            status="deferred",
            source_root=inspection.source_root,
            deleted_checkout=False,
            error="Could not verify an unmodified managed checkout and compatible data.",
        )
    if inspection.found or inspection.dangling_shims or inspection.services:
        target_label = bundle_version or (bundle_commit[:12] if bundle_commit else "this bundle")
        effective_root = inspection.source_root if inspection.found else (str(source_root) if source_root else None)
        if (
            compat_refusal := state_compat_migration_refusal(
                home,
                source_root=effective_root,
                target_label=target_label,
                warnings=warnings,
            )
        ) is not None:
            return compat_refusal
    if desktop_switch and "state_db_schema_unavailable" in risk.reasons:
        return MigrationResult(
            ok=False,
            status="deferred",
            source_root=inspection.source_root,
            deleted_checkout=False,
            error="Could not verify an unmodified managed checkout and compatible data.",
        )
    if require_compatible and (risk.newer_than_bundle or risk.schema_newer):
        return MigrationResult(
            ok=False,
            status="refused",
            source_root=inspection.source_root,
            deleted_checkout=False,
            error=risk.warning or "The existing installation or data is newer than this version of Hermes.",
            warnings=warnings,
        )
    return None


def _migrate_from_source_locked(
    *,
    source_root: Path | None,
    hermes_home: Path,
    delete_checkout: bool,
    require_compatible: bool,
    confirmed_downgrade: bool,
    force_stop: bool,
    re_register_service: bool,
    running_bundle_root: Path | None,
    running_app_path: Path | None,
    bundle_version: str | None,
    bundle_commit: str | None,
    bundle_commit_date: int | None,
    platform: str | None,
    git_cmd: str | None,
    stop_pids_fn: Callable[[tuple[int, ...], Path, list[str]], list[int]] | None,
    remove_service_fn: Callable[[SourceServiceRef, str, list[str]], bool] | None,
    reregister_service_fn: Callable[[str, bool, Path], bool] | None,
    bundled_cli_fn: Callable[[], Path | None] | None = None,
) -> MigrationResult:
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

    if (refusal := _source_update_refusal(inspection, warnings)) is not None:
        return refusal

    # Desktop inspected outside the lock. Recheck before stopping anything, even after a warning.
    desktop_switch = require_compatible or confirmed_downgrade
    if (
        preflight := _check_migration_preflight(
            inspection,
            home,
            source_root=source_root,
            require_compatible=require_compatible,
            desktop_switch=desktop_switch,
            bundle_version=bundle_version,
            bundle_commit=bundle_commit,
            warnings=tuple(warnings),
        )
    ) is not None:
        return preflight

    all_shims = tuple(dict.fromkeys((*inspection.cli_shims, *inspection.dangling_shims)))
    if desktop_switch and (reason := _desktop_handoff_blocker(inspection, all_shims, home, plat)):
        return MigrationResult(
            ok=False, status="deferred", source_root=inspection.source_root, deleted_checkout=False,
            error=reason,
        )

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
            desktop_switch=desktop_switch,
            platform=plat,
            force_stop=force_stop,
            re_register_service=re_register_service,
            stop_pids_fn=stop_pids_fn,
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

    if remove_service_fn is None:
        unremovable = _preflight_service_removability(inspection.services, platform=plat, warnings=warnings)
        if unremovable:
            return MigrationResult(
                ok=False,
                status="refused",
                source_root=str(target_root),
                deleted_checkout=False,
                warnings=tuple(warnings),
                error=(
                    "Preserved source checkout because source service(s) cannot be modified ("
                    + ", ".join(unremovable)
                    + "); running gateways were left untouched."
                ),
            )

    # 1. Stop & remove source-owned gateway/dashboard services + running source gateway processes.
    removed_services, services_to_reregister = _remove_source_services(
        inspection.services,
        home=home,
        platform=plat,
        re_register_service=re_register_service,
        remove_service_fn=remove_service_fn,
        warnings=warnings,
    )
    stopped_pids = (
        stop_pids_fn(inspection.running_gateway_pids, home, warnings)
        if stop_pids_fn is not None
        else _stop_source_gateway_pids(
            inspection.running_gateway_pids,
            home,
            warnings,
            source_root=target_root,
            expected_start_times=dict(inspection.running_gateway_start_times),
            platform=plat,
        )
    )
    stopped_pids = [*stopped_pids, *_stop_source_dashboards(
        inspection, home, warnings, source_root=target_root, platform=plat, stop_pids_fn=stop_pids_fn)]

    # 2. Re-register gateway service against the bundled runtime BEFORE removing the source checkout.
    reregistered, clear_failures = _reregister_bundled_services(
        services_to_reregister,
        home=home,
        platform=plat,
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
        clear_failures=clear_failures,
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
    removed_shims = _remove_source_shims(
        all_shims, platform=plat, warnings=warnings, desktop_home=home if desktop_switch else None,
    )
    if desktop_switch and len(removed_shims) != len(all_shims):
        return MigrationResult(
            ok=False, status="failed", source_root=str(target_root), deleted_checkout=False,
            stopped_pids=tuple(stopped_pids), removed_services=tuple(removed_services),
            reregistered_services=tuple(reregistered), removed_shims=tuple(removed_shims),
            warnings=tuple(warnings), error="Could not replace all source launchers.",
        )
    cleaned_path_entries: list[str] = []
    repointed_wrappers: list[str] = []
    if plat != "win32":
        # Desktop can replace a known shim, but can't prove a new shell will search its directory.
        if not desktop_switch:
            cleaned_path_entries.extend(_strip_source_only_shell_path_lines(
                target_root, home, warnings, deleting=delete_checkout and inspection.can_delete_checkout,
            ))
        # Generated profile aliases froze the source launcher path; follow the stable CLI instead.
        repointed_wrappers = repoint_source_profile_wrappers(
            source_root=target_root,
            hermes_home=home,
            removed_shims=removed_shims,
            bundled_cli=bundled_cli_fn() if bundled_cli_fn is not None else bundled_hermes_command(),
            warnings=warnings,
        )

    # 4. An app's bundle ID, source build stamp and machine-wide records don't
    # identify its checkout. Only explicit CLI cleanup may remove those.
    removed_gui = _remove_gui_leftovers(
        inspection.gui_leftovers, desktop_root=target_root if desktop_switch else None,
        running_app_path=running_app_path, warnings=warnings,
    )

    # 5. Delete checkout + source-only runtimes (only when clean, confirmed, and handoff succeeded).
    deleted_checkout = False
    removed_runtimes: list[str] = []
    if delete_checkout and inspection.can_delete_checkout:
        _release_checkout_custody(target_root)  # its lock file lives in the checkout's git directory
        try:
            deleted_checkout = bool(_remove_path_safe(target_root))
        except OSError as exc:
            warnings.append(f"Could not fully remove source checkout {target_root}: {exc}")
        if deleted_checkout and not target_root.exists():
            removed_runtimes = _remove_source_runtime_trees(target_root, home, platform=plat, warnings=warnings)
        else:  # partly removed: what is left still needs its runtimes, and stays a switched-only checkout
            deleted_checkout = False
            warnings.append(f"Kept the previous install's runtimes because {target_root} was not fully removed; "
                            "delete that folder yourself when you no longer need it.")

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

    # A retained checkout still resolves its update channel from this record.
    pruned_keys = _prune_stale_update_installs(home, inspection.stale_install_keys, warnings) if deleted_checkout else []

    return MigrationResult(
        ok=True,
        status="migrated" if deleted_checkout else "switched_only",
        source_root=str(target_root),
        deleted_checkout=deleted_checkout,
        stopped_pids=tuple(stopped_pids),
        removed_services=tuple(removed_services),
        reregistered_services=tuple(reregistered),
        removed_shims=tuple(removed_shims),
        repointed_profile_wrappers=tuple(repointed_wrappers),
        removed_gui_leftovers=tuple(removed_gui),
        removed_runtime_trees=tuple(removed_runtimes),
        pruned_config_keys=tuple(pruned_keys),
        cleaned_path_entries=tuple(cleaned_path_entries),
        warnings=tuple(warnings),
    )
