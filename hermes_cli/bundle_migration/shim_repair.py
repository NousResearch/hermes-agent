"""Targeted retry for stale source CLI launchers left behind by an accepted bundle migration.

An earlier migration can finish with a warning while a source launcher it could not remove (a
Windows ``.cmd`` held open, for example) still shadows the bundled CLI. This mode re-inspects ONLY
this user's own launcher folder under the home lock and removes ONLY launchers that still point into
the missing managed checkout (``<home>/hermes-agent``); any other link or wrapper is left alone. It never deletes a checkout, never stops or replaces a gateway, and never
touches services, PATH, the registry, or a launcher that still works.

A stale launcher is removed only when the bundled CLI that replaces it is proven available:
- Windows: this package's own app execution alias (never a versioned package folder);
- macOS/Linux: the running payload's own launcher, which the Desktop app links after the repair.
When that cannot be proven, the repair fails closed and says why.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Callable

from hermes_cli.bundle_migration.launchers import _candidate_shim_paths, is_repairable_managed_shim
from hermes_cli.bundle_migration.models import MigrationResult
from hermes_cli.bundle_migration.pending_state import bundle_migration_lock

# (platform, stale launcher path) -> None when the replacement CLI is available, else the reason it is not.
CliAvailabilityFn = Callable[[str, Path], "str | None"]


def _stale_source_shims(home: Path, platform: str) -> list[Path]:
    """Launchers this repair is authorized to remove (see ``is_repairable_managed_shim``)."""
    return [shim for shim in _candidate_shim_paths(home, platform) if is_repairable_managed_shim(shim, home, platform)]


def bundled_cli_unavailable_reason(platform: str, shim: Path) -> str | None:
    """``None`` when the bundled CLI replacing ``shim`` is available; otherwise why it is not."""
    name = shim.name
    stem = name[: -len(shim.suffix)] if platform == "win32" and shim.suffix else name
    if platform == "win32":
        from hermes_cli.gateway_windows_store import _alias_name
        from hermes_platform.resolver.windows_package import (
            alias_present,
            app_execution_alias,
            package_full_name,
        )

        full_name = package_full_name(sys.executable, os.environ)
        if not full_name:
            return "this Python does not run from an installed Hermes package, so no bundled CLI alias can be proven"
        try:
            alias_name = _alias_name()
        except (ImportError, AttributeError, RuntimeError, ValueError, OSError) as exc:
            return f"could not resolve this package's CLI alias name: {exc}"
        # The package declares one alias per payload launcher; the main CLI may carry a channel name.
        alias = app_execution_alias(alias_name if stem.lower() == "hermes" else stem, full_name, os.environ)
        if not alias:
            return "LOCALAPPDATA is not set, so this package's CLI alias cannot be located"
        if not alias_present(alias):
            return f"this package's CLI alias {alias} is off or missing, so nothing would replace {name}"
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
    return None


def _unlink_stale_shim(shim: Path, platform: str, home: Path) -> str | None:
    """Remove one launcher after re-confirming the same ownership; return an error text on failure."""
    if not is_repairable_managed_shim(shim, home, platform):
        return None
    try:
        shim.unlink()
        return None
    except OSError as exc:
        if platform == "win32" and shim.suffix.lower() == ".exe":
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


def repair_dangling_source_shims(
    *,
    hermes_home: Path | None = None,
    platform: str | None = None,
    cli_available_fn: CliAvailabilityFn | None = None,
) -> MigrationResult:
    """Retry removal of confirmed stale source launchers only; succeed only once none remain."""
    from hermes_constants import get_default_hermes_root

    home = (
        Path(hermes_home).expanduser().resolve()
        if hermes_home is not None
        else get_default_hermes_root().resolve()
    )
    plat = platform or sys.platform
    check = cli_available_fn or bundled_cli_unavailable_reason
    try:
        with bundle_migration_lock(home):
            stale = _stale_source_shims(home, plat)
            if not stale:
                return MigrationResult(ok=True, status="nothing_to_migrate", source_root=None, deleted_checkout=False)
            # Each launcher stands alone: an unavailable secondary CLI never blocks a replaceable main one.
            unproven = {shim: reason for shim in stale if (reason := check(plat, shim)) is not None}
            warnings = [
                w for shim in stale if shim not in unproven and (w := _unlink_stale_shim(shim, plat, home)) is not None
            ]
            remaining = _stale_source_shims(home, plat)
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
