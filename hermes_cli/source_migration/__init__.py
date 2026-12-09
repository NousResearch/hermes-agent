"""Bundle-safe migration off managed source installs.

Modules:
- ``models``: frozen inspection/result dataclasses.
- ``inspect``: read-only source checkout discovery, git safety checks, and downgrade/schema risk checks.
- ``cleanup``: scoped service/shim/leftover/checkout cleanup and bundled gateway re-registration.
"""

from __future__ import annotations

from hermes_cli.source_migration.cleanup import cleanup_source_install_cli, migrate_from_source
from hermes_cli.source_migration.inspect import (
    assess_downgrade_risk,
    compare_versions,
    detect_source_root,
    discover_source_services,
    find_source_cli_shims,
    find_source_gui_leftovers,
    find_stale_install_keys,
    inspect_git_state,
    inspect_source_install,
    is_official_origin_url,
    is_valid_source_checkout,
    parse_semver,
    read_checkout_version,
)
from hermes_cli.source_migration.models import (
    DowngradeRisk,
    MigrationResult,
    MigrationStatus,
    ServiceKind,
    SourceGitState,
    SourceInstallInspection,
    SourceServiceRef,
)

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
