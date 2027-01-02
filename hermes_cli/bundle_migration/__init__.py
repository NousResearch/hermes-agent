"""Bundle-safe migration off managed source installs.

Modules:
- ``models``: frozen inspection/result dataclasses.
- ``_paths``: shared path, profile-home, and source-reference helpers.
- ``git_safety``: git cleanliness, official-origin, SemVer, and downgrade/schema risk checks.
- ``launchers``: CLI shim, active-gateway, GUI-leftover, and stale-config discovery.
- ``services``: systemd, launchd, and Windows Task Scheduler / Startup readers.
- ``pending_state``: per-HERMES_HOME cross-process lock and durable pending-service retry state.
- ``inspect``: read-only assembly of source-install inspection snapshots.
- ``service_handoff``: OS service stop/remove, gateway PID stop, and bundled service re-registration.
- ``cleanup``: scoped shim/PATH/leftover/checkout cleanup and migration orchestration.
- ``state_compat``: D7b saved-state compatibility refusal and CLI exit-code helpers.
- ``local_agent``: stop or move what runs from the agent Hermes Light downloaded.
- ``cli``: dry-run previews, interactive confirmation, and shared CLI argument dispatch.
"""

from __future__ import annotations

from hermes_cli.bundle_migration.cleanup import migrate_from_source
from hermes_cli.bundle_migration.cli import cleanup_source_install_cli
from hermes_cli.bundle_migration.git_safety import (
    assess_downgrade_risk,
    compare_versions,
    inspect_git_state,
    is_official_origin_url,
    parse_semver,
    read_checkout_version,
)
from hermes_cli.bundle_migration.inspect import detect_source_root, inspect_source_install
from hermes_cli.bundle_migration.launchers import (
    find_source_cli_shims,
    find_source_gui_leftovers,
    find_stale_install_keys,
    is_valid_source_checkout,
)
from hermes_cli.bundle_migration.models import (
    DowngradeRisk,
    MigrationResult,
    MigrationStatus,
    ServiceKind,
    SourceGitState,
    SourceInstallInspection,
    SourceServiceRef,
)
from hermes_cli.bundle_migration.services import discover_source_services

__all__ = [
    "DowngradeRisk",
    "MigrationResult",
    "MigrationStatus",
    "ServiceKind",
    "SourceGitState",
    "SourceInstallInspection",
    "SourceServiceRef",
    "assess_downgrade_risk",
    "cleanup_source_install_cli",
    "compare_versions",
    "detect_source_root",
    "discover_source_services",
    "find_source_cli_shims",
    "find_source_gui_leftovers",
    "find_stale_install_keys",
    "inspect_git_state",
    "inspect_source_install",
    "is_official_origin_url",
    "is_valid_source_checkout",
    "migrate_from_source",
    "parse_semver",
    "read_checkout_version",
]
