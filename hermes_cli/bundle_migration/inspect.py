"""Read-only assembly of managed source-install inspection for bundled Desktop migration."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import sys

from hermes_cli.bundle_migration._paths import _norm_path_key
from hermes_cli.bundle_migration.git_safety import assess_downgrade_risk, inspect_git_state
from hermes_cli.bundle_migration.launchers import (
    _candidate_shim_paths,
    _source_root_from_active_gateways,
    _source_root_from_shim,
    capture_pid_start_times,
    collect_live_work_units,
    find_running_source_gateway_pids,
    find_source_cli_shims,
    find_source_gui_leftovers,
    find_stale_install_keys,
    find_surviving_dangling_gateway_targets,
    is_repairable_managed_shim,
    is_valid_source_checkout,
)
from hermes_cli.bundle_migration.live_cli import recorded_source_backends
from hermes_cli.bundle_migration.models import GATEWAY_SERVICE_KINDS, SourceInstallInspection, SourceServiceRef
from hermes_cli.bundle_migration.pending_state import load_pending_reregister_services
from hermes_cli.bundle_migration.services import (
    discover_dangling_source_services,
    discover_source_services_with_foreign,
)


def detect_source_root(
    hermes_home: Path,
    *,
    running_bundle_root: Path | None = None,
    explicit_source_root: Path | None = None,
    platform: str | None = None,
) -> tuple[Path | None, tuple[str, ...], tuple[Path, ...]]:
    """Locate a managed source checkout, how it was found, and any dangling source shims."""
    plat = platform or sys.platform
    candidates: list[tuple[Path, str]] = []
    dangling_shims: list[Path] = []

    if explicit_source_root is not None:
        # Never fall back to default/auto-discovered checkouts when the caller named a path explicitly.
        if is_valid_source_checkout(
            explicit_source_root, hermes_home=hermes_home, running_bundle_root=running_bundle_root
        ):
            return explicit_source_root.resolve(), ("explicit",), ()
        return None, (), ()

    default_checkout = hermes_home / "hermes-agent"
    if default_checkout.exists():
        candidates.append((default_checkout, "default-root"))

    for shim in _candidate_shim_paths(hermes_home, plat):
        ref_root, is_dangling = _source_root_from_shim(shim, hermes_home)
        if is_dangling and ref_root is not None:
            dangling_shims.append(shim)
        elif ref_root is not None:
            candidates.append((ref_root, f"cli-shim:{shim}"))

    gw_root, _ = _source_root_from_active_gateways(hermes_home, plat)
    if gw_root is not None:
        candidates.append((gw_root, "active-gateway"))

    chosen: Path | None = None
    via: list[str] = []
    for candidate, reason in candidates:
        if not is_valid_source_checkout(
            candidate, hermes_home=hermes_home, running_bundle_root=running_bundle_root
        ):
            continue
        resolved = candidate.resolve()
        if chosen is None:
            chosen = resolved
            via.append(reason)
        elif _norm_path_key(resolved) == _norm_path_key(chosen):
            via.append(reason)

    return chosen, tuple(dict.fromkeys(via)), tuple(dict.fromkeys(dangling_shims))


def _checkout_update_holders(source_root: Path) -> list[int]:
    """The running update of the old install: whoever holds its checkout's updater lock (its own record),
    as ``[pid]``, ``[0]`` when held by a process the record cannot name, ``[]`` when free or unopenable."""
    if not (source_root / ".git").exists():
        return []
    try:
        from hermes_cli.update_lock import _lock_holder, checkout_lock_held, checkout_lock_path, holds_checkout_lock

        if holds_checkout_lock(source_root):
            return []  # this very process holds it (the switch's own custody)
        try:  # a lock file that cannot even be opened is a permission problem, not a running update:
            os.close(os.open(checkout_lock_path(source_root), os.O_RDONLY | getattr(os, "O_BINARY", 0)))
        except FileNotFoundError:
            return []
        except OSError:
            return []  # the switch's custody step reports the real reason and its remedy
        if not checkout_lock_held(source_root):
            return []
        return [_lock_holder(checkout_lock_path(source_root)).pid]
    except (OSError, ValueError):
        return []


def inspect_source_install(
    hermes_home: Path | None = None,
    *,
    explicit_source_root: Path | None = None,
    running_bundle_root: Path | None = None,
    running_app_path: Path | None = None,
    bundle_version: str | None = None,
    bundle_commit: str | None = None,
    bundle_commit_date: int | None = None,
    platform: str | None = None,
    git_cmd: str | None = None,
) -> SourceInstallInspection:
    """Read-only inspection of any managed source install (or dangling source shims) on this machine."""
    from hermes_cli._startup_fast import project_root_str
    from hermes_constants import get_default_hermes_root

    home = Path(hermes_home).expanduser().resolve() if hermes_home is not None else get_default_hermes_root().resolve()
    bundle_root = (
        Path(running_bundle_root).expanduser().resolve()
        if running_bundle_root is not None
        else Path(project_root_str()).resolve()
    )
    plat = platform or sys.platform
    source_root, detected_via, dangling_shims = detect_source_root(
        home,
        running_bundle_root=bundle_root,
        explicit_source_root=explicit_source_root,
        platform=plat,
    )
    repairable = tuple(str(p) for p in dangling_shims if is_repairable_managed_shim(p, home, plat))

    if source_root is None:
        raw_dangling: list[SourceServiceRef] = []
        if explicit_source_root is None:
            raw_dangling = discover_dangling_source_services(home, platform=plat)
            covered_dangling = {
                (s.profile, s.kind == "systemd_system") for s in raw_dangling if s.kind in GATEWAY_SERVICE_KINDS
            }
            dangling_services = tuple(
                [
                    *raw_dangling,
                    *[
                        p
                        for p in load_pending_reregister_services(home)
                        if (p.profile, p.identifier.endswith(":system")) not in covered_dangling
                    ],
                ]
            )
        else:
            dangling_services = ()
        dangling_gateways = [s for s in raw_dangling if s.kind in GATEWAY_SERVICE_KINDS]
        dangling_targets = (
            find_surviving_dangling_gateway_targets(
                home,
                dangling_services=dangling_gateways,
                running_bundle_root=bundle_root,
                platform=plat,
            )
            if dangling_gateways
            else {}
        )
        dangling_pids = tuple(dangling_targets)
        dangling_allowed_roots = tuple(
            (pid, tuple(str(root) for root in roots)) for pid, roots in dangling_targets.items()
        )
        dangling_start_times = capture_pid_start_times(dangling_pids)
        dangling_profiles = {s.profile for s in dangling_gateways if s.profile}
        dangling_live_units = (
            tuple(collect_live_work_units(home, profiles=dangling_profiles))
            if (dangling_gateways or dangling_pids)
            else ()
        )
        risk = assess_downgrade_risk(
            None,
            home,
            source_git=None,
            bundle_version=bundle_version,
            bundle_commit=bundle_commit,
            bundle_commit_date=bundle_commit_date,
            git_cmd=git_cmd,
        )
        return SourceInstallInspection(
            found=False,
            source_root=None,
            detected_via=(),
            hermes_home=str(home),
            git=None,
            downgrade_risk=risk,
            running_gateway_pids=dangling_pids,
            live_work_units=dangling_live_units,
            services=dangling_services,
            cli_shims=(),
            dangling_shims=tuple(str(p) for p in dangling_shims),
            repairable_shims=repairable,
            gui_leftovers=(),
            stale_install_keys=(),
            can_delete_checkout=False,
            running_gateway_start_times=dangling_start_times,
            running_gateway_allowed_roots=dangling_allowed_roots,
        )

    git_state = inspect_git_state(source_root, hermes_home=home, git_cmd=git_cmd)
    risk = assess_downgrade_risk(
        source_root,
        home,
        source_git=git_state,
        bundle_version=bundle_version,
        bundle_commit=bundle_commit,
        bundle_commit_date=bundle_commit_date,
        git_cmd=git_cmd,
    )
    owned_services, has_foreign_services = discover_source_services_with_foreign(source_root, home, platform=plat)
    pending_services = load_pending_reregister_services(home)
    covered_keys = {
        (s.profile, s.kind == "systemd_system") for s in owned_services if s.kind in GATEWAY_SERVICE_KINDS
    }
    merged_services = [
        *owned_services,
        *[
            p
            for p in pending_services
            if (p.profile, p.identifier.endswith(":system")) not in covered_keys
        ],
    ]
    services = tuple(merged_services)
    if has_foreign_services:
        reasons = tuple(dict.fromkeys((*git_state.keep_reasons, "foreign_home_service")))
        git_state = replace(git_state, safe_to_delete=False, safe_to_switch=False, keep_reasons=reasons)
    running_pids = tuple(find_running_source_gateway_pids(source_root, home, platform=plat))
    dashboard_started = recorded_source_backends(source_root, home)
    dashboard_pids = sorted(dashboard_started)
    update_pids = _checkout_update_holders(source_root)
    running_start_times = capture_pid_start_times(running_pids)
    live_units = tuple(collect_live_work_units(home)) if running_pids else ()
    cli_shims = tuple(str(p) for p in find_source_cli_shims(source_root, home, platform=plat))
    gui_leftovers = tuple(
        str(p)
        for p in find_source_gui_leftovers(
            source_root, home, running_app_path=running_app_path, platform=plat
        )
    )
    stale_keys = tuple(find_stale_install_keys(source_root, home))

    return SourceInstallInspection(
        found=True,
        source_root=str(source_root),
        detected_via=detected_via,
        hermes_home=str(home),
        git=git_state,
        downgrade_risk=risk,
        running_gateway_pids=running_pids,
        live_work_units=live_units,
        services=services,
        cli_shims=cli_shims,
        dangling_shims=tuple(str(p) for p in dangling_shims),
        repairable_shims=repairable,
        gui_leftovers=gui_leftovers,
        stale_install_keys=stale_keys,
        can_delete_checkout=git_state.safe_to_delete,
        warnings=(risk.warning,) if risk.warning else (),
        running_gateway_start_times=running_start_times,
        running_dashboard_pids=tuple(dashboard_pids),
        running_update_pids=tuple(update_pids),
        running_dashboard_start_times=tuple(sorted(dashboard_started.items())),
    )
