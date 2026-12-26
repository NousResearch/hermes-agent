"""Targeted retry for stale source CLI launchers left behind by an accepted bundle migration.

An earlier migration can finish with a warning while a source launcher it could not remove (a
Windows ``.cmd`` held open, for example) still shadows the bundled CLI. This mode re-inspects ONLY
this user's own launcher folder under the home lock and removes ONLY launchers that still point into
the missing managed checkout (``<home>/hermes-agent``); any other link or wrapper is left alone. It never deletes a checkout, never stops or replaces a gateway, and never
touches services, PATH, the registry, or a launcher that still works.

A stale launcher is removed only when the bundled CLI that replaces it is proven available:
- Windows: the same command on PATH must resolve to this package's app execution alias;
- macOS/Linux: the running payload's own executable launcher. The stale launcher is swapped for a
  link to it in one atomic rename, so the command never goes missing and a failed swap leaves the
  stale launcher in place as retry evidence.
When that cannot be proven, the repair fails closed and says why.
"""

from __future__ import annotations

from functools import partial
import os
from pathlib import Path
import secrets
import sys
from typing import Callable

from hermes_cli.bundle_migration.launchers import (
    _candidate_shim_paths,
    is_managed_source_shim,
    is_repairable_managed_shim,
)
from hermes_cli.bundle_migration.models import MigrationResult
from hermes_cli.bundle_migration.pending_state import bundle_migration_lock
from hermes_cli.bundle_migration.state_compat import state_compat_migration_refusal

# (platform, stale launcher path) -> None when the replacement CLI is available, else the reason it is not.
CliAvailabilityFn = Callable[[str, Path], "str | None"]
# stale POSIX launcher path -> the bundled command that replaces it.
BundledCommandFn = Callable[[Path], Path]


def _stale_source_shims(home: Path, platform: str) -> list[Path]:
    """Launchers this repair is authorized to remove (see ``is_repairable_managed_shim``)."""
    return [shim for shim in _candidate_shim_paths(home, platform) if is_repairable_managed_shim(shim, home, platform)]


def bundled_cli_unavailable_reason(platform: str, shim: Path, also_removing: tuple[str, ...] = ()) -> str | None:
    """``None`` when the bundled CLI replacing ``shim`` is available; otherwise why it is not."""
    name = shim.name
    stem = name[: -len(shim.suffix)] if platform == "win32" and shim.suffix else name
    if platform == "win32":
        from hermes_cli._launchers import _new_console_environment
        from hermes_cli.gateway_windows_store import _alias_name
        from hermes_platform.resolver.windows_package import (
            alias_present,
            alias_replaces_command,
            app_execution_alias,
            package_full_name,
        )

        full_name = package_full_name(sys.executable, os.environ)
        if not full_name:
            return "this Python does not run from an installed Hermes package, so no bundled CLI alias can be proven"
        try:
            # Desktop may have inherited a different PATH than a newly opened terminal.
            console = _new_console_environment()
            alias_name = _alias_name()
        except (ImportError, AttributeError, RuntimeError, ValueError, OSError) as exc:
            return f"could not resolve this package's CLI alias for a new console: {exc}"
        if not console:
            return "could not determine the environment of a new Windows console"
        # The package declares one alias per payload launcher; the main CLI may carry a channel name.
        alias = app_execution_alias(alias_name if stem.lower() == "hermes" else stem, full_name, console)
        if not alias:
            return "LOCALAPPDATA is not set, so this package's CLI alias cannot be located"
        if not alias_present(alias):
            return f"this package's CLI alias {alias} is off or missing, so nothing would replace {name}"
        if not alias_replaces_command(str(shim), alias, console, also_removing=also_removing):
            return f"cannot verify that {stem} on PATH would start this package after removing {name}"
        return None

    from hermes_cli._startup_fast import project_root_str
    from pm.environments import payload_command_dir

    try:
        command_dir = payload_command_dir(Path(project_root_str()))
    except (RuntimeError, ValueError, OSError) as exc:
        return f"could not read the bundled payload's launchers: {exc}"
    if command_dir is None:
        return "this Python does not run from a bundled payload, so no bundled CLI can replace the launcher"
    if not (command_dir / stem).is_file():
        return f"the bundled payload has no {stem} launcher"
    if not os.access(command_dir / stem, os.X_OK):
        return f"the bundled payload's {stem} launcher is not executable"
    return None


def bundled_posix_command(shim: Path) -> Path:
    """The running payload's launcher that replaces ``shim`` (availability is checked separately)."""
    from hermes_cli._startup_fast import project_root_str
    from pm.environments import payload_command_dir

    command_dir = payload_command_dir(Path(project_root_str()))
    if command_dir is None:
        raise OSError("this Python does not run from a bundled payload")
    return command_dir / shim.name


def _is_executable_command(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _replace_posix_shim(shim: Path, command: Path, still_owned: Callable[[], bool]) -> str | None:
    """Atomically swap one stale POSIX launcher for a link to ``command``; return an error text on failure.

    The link is staged next to the launcher and renamed over it only after ownership and the
    command's executability are re-checked, so the CLI never goes missing and a failure leaves
    the stale launcher (the retry evidence) untouched.
    """
    staged = shim.with_name(f".{shim.name}.hermes-repair-{os.getpid()}-{secrets.token_hex(4)}")
    try:
        os.symlink(command, staged)
    except OSError as exc:
        return f"Could not stage bundled CLI link for {shim}: {exc}"
    try:
        if not _is_executable_command(command):
            return f"Bundled CLI {command} is missing or not executable; kept {shim}"
        if not still_owned():
            return f"Launcher changed during migration; kept {shim}"
        os.replace(staged, shim)
        return None
    except OSError as exc:
        return f"Could not replace stale CLI launcher {shim}: {exc}"
    finally:
        if staged.is_symlink():
            try:
                staged.unlink()
            except OSError:
                pass


def _unlink_stale_shim(shim: Path, platform: str, home: Path, command: Path | None = None) -> str | None:
    """Remove (Windows) or replace (POSIX) one launcher after re-confirming the same ownership.

    Returns an error text on failure. On POSIX a launcher is only ever replaced by ``command``,
    never deleted, so the CLI cannot go missing.
    """
    if not is_repairable_managed_shim(shim, home, platform):
        return None
    if platform != "win32":
        if command is None:
            return f"No bundled CLI to replace {shim}; kept it"
        return _replace_posix_shim(shim, command, lambda: is_repairable_managed_shim(shim, home, platform))
    return _unlink_windows_shim(shim)


def _unlink_windows_shim(shim: Path) -> str | None:
    try:
        shim.unlink()
        return None
    except OSError as exc:
        if shim.suffix.lower() == ".exe":
            # A running .exe cannot be deleted but can be renamed out of the CLI's way.
            backup = shim.with_name(f"{shim.name}.migrated.{os.getpid()}")
            n = 0
            while backup.exists() or backup.is_symlink():  # never overwrite an earlier backup
                n += 1
                backup = shim.with_name(f"{shim.name}.migrated.{os.getpid()}.{n}")
            try:
                os.rename(shim, backup)
                return None
            except OSError as rename_exc:
                return f"Could not remove or rename stale CLI launcher {shim}: {rename_exc}"
        return f"Could not remove stale CLI launcher {shim}: {exc}"


def desktop_launcher_blocker(shim: Path, home: Path, platform: str, pending: tuple[str, ...]) -> str | None:
    """Discovery alone proves neither launcher ownership nor a usable replacement."""
    if not is_managed_source_shim(shim, home, platform):
        return f"Cannot verify ownership of {shim}"
    # An earlier .cmd fallback can survive publication of the .exe for the same command.
    siblings = tuple(
        raw for raw in pending if platform == "win32" and Path(raw) != shim and Path(raw).stem == shim.stem
    )
    for raw in siblings:
        if not is_managed_source_shim(Path(raw), home, platform):
            return f"Cannot verify ownership of {raw}"
    return bundled_cli_unavailable_reason(platform, shim, siblings)


def switch_desktop_launcher(shim: Path, home: Path, platform: str, pending: tuple[str, ...]) -> str | None:
    # Service handoff may take time. Revalidate at the point of replacement as well.
    if reason := desktop_launcher_blocker(shim, home, platform, pending):
        return reason
    if platform == "win32":
        return _unlink_windows_shim(shim)
    try:
        command = bundled_posix_command(shim)
    except (OSError, ValueError, RuntimeError) as exc:
        return f"Cannot locate the replacement for {shim}: {exc}"
    return _replace_posix_shim(shim, command, lambda: is_managed_source_shim(shim, home, platform))


def repair_dangling_source_shims(
    *,
    hermes_home: Path | None = None,
    platform: str | None = None,
    cli_available_fn: CliAvailabilityFn | None = None,
    bundled_command_fn: BundledCommandFn | None = None,
) -> MigrationResult:
    """Retry removal of confirmed stale source launchers only; succeed only once none remain."""
    from hermes_constants import get_default_hermes_root

    home = (
        Path(hermes_home).expanduser().resolve()
        if hermes_home is not None
        else get_default_hermes_root().resolve()
    )
    plat = platform or sys.platform
    command_for = bundled_command_fn or bundled_posix_command
    try:
        with bundle_migration_lock(home):
            stale = _stale_source_shims(home, plat)
            if not stale:
                return MigrationResult(ok=True, status="nothing_to_migrate", source_root=None, deleted_checkout=False)
            if (
                compat_refusal := state_compat_migration_refusal(home, source_root=None, target_label="this bundle")
            ) is not None:
                return compat_refusal
            # These paths already passed the stricter dangling-shim ownership check under the lock.
            check = cli_available_fn or partial(bundled_cli_unavailable_reason, also_removing=tuple(map(str, stale)))
            unproven = {shim: reason for shim in stale if (reason := check(plat, shim)) is not None}
            commands: dict[Path, Path] = {}
            if plat != "win32":
                for shim in stale:
                    if shim in unproven:
                        continue
                    try:
                        commands[shim] = command_for(shim)
                    except (RuntimeError, ValueError, OSError) as exc:
                        unproven[shim] = f"could not locate the bundled launcher: {exc}"
            warnings = [
                w
                for shim in stale
                if shim not in unproven
                and (w := _unlink_stale_shim(shim, plat, home, commands.get(shim))) is not None
            ]
            remaining = _stale_source_shims(home, plat)
            if plat != "win32":
                # Success needs a working bundled command in place, not just the stale evidence gone.
                remaining += [
                    s
                    for s, command in commands.items()
                    if s not in remaining
                    and not (s.is_symlink() and Path(os.readlink(s)) == command and _is_executable_command(s))
                ]
            removed = tuple(str(s) for s in stale if s not in remaining)
            if remaining:
                parts = [f"{s} (bundled CLI not available: {unproven[s]})" if s in unproven else str(s) for s in remaining]
                return MigrationResult(
                    ok=False,
                    status="failed",
                    source_root=None,
                    deleted_checkout=False,
                    removed_shims=removed,
                    warnings=tuple(warnings),
                    error="Stale CLI launcher(s) still present: " + "; ".join(parts),
                )
            return MigrationResult(
                ok=True,
                status="cleaned_dangling_shims",
                source_root=None,
                deleted_checkout=False,
                removed_shims=removed,
                warnings=tuple(warnings),
            )
    except TimeoutError:
        return MigrationResult(
            ok=False,
            status="failed",
            source_root=None,
            deleted_checkout=False,
            error=f"Another bundle migration is already in progress for {home}.",
        )
