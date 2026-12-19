"""Frozen data models for bundled-desktop source-install inspection and migration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class SourceGitState:
    """Git cleanliness, remote identity, and deletion eligibility for a source checkout."""

    is_git_repo: bool
    is_worktree: bool
    is_clean: bool
    has_unpushed_commits: bool
    origin_url: str | None
    is_official_origin: bool
    branch: str | None
    commit: str | None
    commit_date: int | None
    version: str | None
    is_default_managed_path: bool
    safe_to_delete: bool
    keep_reasons: tuple[str, ...] = ()
    safe_to_switch: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["keep_reasons"] = list(self.keep_reasons)
        return data


@dataclass(frozen=True)
class DowngradeRisk:
    """Whether switching from the source install to the running bundle risks a downgrade."""

    newer_than_bundle: bool
    schema_newer: bool
    source_version: str | None
    bundle_version: str | None
    source_schema_version: int | None
    bundle_schema_version: int | None
    reasons: tuple[str, ...] = ()
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


ServiceKind = Literal[
    "systemd_user",
    "systemd_system",
    "launchd_gateway",
    "launchd_dashboard",
    "windows_task",
    "windows_startup",
    "pending_reregister",
]

GATEWAY_SERVICE_KINDS: frozenset[str] = frozenset(
    {"systemd_user", "systemd_system", "launchd_gateway", "windows_task", "windows_startup"}
)


@dataclass(frozen=True)
class SourceServiceRef:
    """An installed gateway or dashboard service pointing into a source checkout."""

    kind: ServiceKind
    profile: str
    identifier: str
    path: str | None
    enabled: bool = True
    hermes_home: str | None = None
    source_root: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("source_root", None)
        return data


@dataclass(frozen=True)
class SourceInstallInspection:
    """Read-only snapshot of a detected managed source install (or dangling source artifacts)."""

    found: bool
    source_root: str | None
    detected_via: tuple[str, ...]
    hermes_home: str
    git: SourceGitState | None
    downgrade_risk: DowngradeRisk
    running_gateway_pids: tuple[int, ...]
    live_work_units: tuple[str, ...]
    services: tuple[SourceServiceRef, ...]
    cli_shims: tuple[str, ...]
    dangling_shims: tuple[str, ...]
    gui_leftovers: tuple[str, ...]
    stale_install_keys: tuple[str, ...]
    can_delete_checkout: bool
    warnings: tuple[str, ...] = ()
    running_gateway_start_times: tuple[tuple[int, float | None], ...] = ()
    running_gateway_allowed_roots: tuple[tuple[int, tuple[str, ...]], ...] = ()
    # Subset of dangling_shims the stale-launcher repair is authorized to remove; empty means none.
    repairable_shims: tuple[str, ...] = ()
    # Live `hermes dashboard` / `hermes update` processes started from the checkout (#125437 facet V).
    running_dashboard_pids: tuple[int, ...] = ()
    running_update_pids: tuple[int, ...] = ()
    running_dashboard_start_times: tuple[tuple[int, float], ...] = ()
    running_other_pids: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "source_root": self.source_root,
            "detected_via": list(self.detected_via),
            "hermes_home": self.hermes_home,
            "git": self.git.to_dict() if self.git is not None else None,
            "downgrade_risk": self.downgrade_risk.to_dict(),
            "running_gateway_pids": list(self.running_gateway_pids),
            "running_dashboard_pids": list(self.running_dashboard_pids),
            "running_update_pids": list(self.running_update_pids),
            "running_other_pids": list(self.running_other_pids),
            "live_work_units": list(self.live_work_units),
            "services": [svc.to_dict() for svc in self.services],
            "cli_shims": list(self.cli_shims),
            "dangling_shims": list(self.dangling_shims),
            "repairable_shims": list(self.repairable_shims),
            "gui_leftovers": list(self.gui_leftovers),
            "stale_install_keys": list(self.stale_install_keys),
            "can_delete_checkout": self.can_delete_checkout,
            "warnings": list(self.warnings),
        }


MigrationStatus = Literal[
    "migrated",
    "switched_only",
    "cleaned_dangling_shims",
    "live_work_blocked",
    "deferred",
    "refused",
    "failed",
    "nothing_to_migrate",
]


@dataclass(frozen=True)
class MigrationResult:
    """Outcome of a bundle-safe source-to-bundle migration run."""

    ok: bool
    status: MigrationStatus
    source_root: str | None
    deleted_checkout: bool
    stopped_pids: tuple[int, ...] = ()
    removed_services: tuple[str, ...] = ()
    reregistered_services: tuple[str, ...] = ()
    removed_shims: tuple[str, ...] = ()
    repointed_profile_wrappers: tuple[str, ...] = ()
    removed_gui_leftovers: tuple[str, ...] = ()
    removed_runtime_trees: tuple[str, ...] = ()
    pruned_config_keys: tuple[str, ...] = ()
    cleaned_path_entries: tuple[str, ...] = ()
    live_work_units: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "source_root": self.source_root,
            "deleted_checkout": self.deleted_checkout,
            "stopped_pids": list(self.stopped_pids),
            "removed_services": list(self.removed_services),
            "reregistered_services": list(self.reregistered_services),
            "removed_shims": list(self.removed_shims),
            "repointed_profile_wrappers": list(self.repointed_profile_wrappers),
            "removed_gui_leftovers": list(self.removed_gui_leftovers),
            "removed_runtime_trees": list(self.removed_runtime_trees),
            "pruned_config_keys": list(self.pruned_config_keys),
            "cleaned_path_entries": list(self.cleaned_path_entries),
            "live_work_units": list(self.live_work_units),
            "warnings": list(self.warnings),
            "error": self.error,
        }
