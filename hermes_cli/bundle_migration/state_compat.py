"""Saved-state compatibility (D7b) refusal helpers for bundle migration (HACORE-893)."""

from __future__ import annotations

from pathlib import Path

from hermes_cli.bundle_migration.models import MigrationResult
from hermes_cli.update_state_compat import (
    STATE_COMPAT_BLOCKED_EXIT,
    STATE_COMPAT_UNVERIFIED_STOP,
    check_state_compat_for_running_build,
    state_compat_refusal,
)
from session_rules.state_compat import REFUSAL_REASON

_STATE_COMPAT_STOP_CLASSES = frozenset({REFUSAL_REASON, STATE_COMPAT_UNVERIFIED_STOP})


def state_compat_migration_refusal(
    home: Path,
    *,
    source_root: str | None,
    target_label: str,
    warnings: tuple[str, ...] = (),
) -> MigrationResult | None:
    """Return a refused :class:`MigrationResult` when saved state blocks the running build."""
    report = check_state_compat_for_running_build(home=home)
    refused = state_compat_refusal(report, target_label=target_label)
    if refused is None:
        return None
    stop_class, message = refused
    return MigrationResult(
        ok=False,
        status="refused",
        source_root=source_root,
        deleted_checkout=False,
        warnings=warnings,
        error=message,
        stop_class=stop_class,
    )


def exit_code_for_result(result: MigrationResult) -> int:
    """Return 0 on success, ``STATE_COMPAT_BLOCKED_EXIT`` on D7b refusal, else 1."""
    if result.ok:
        return 0
    if result.stop_class in _STATE_COMPAT_STOP_CLASSES:
        return STATE_COMPAT_BLOCKED_EXIT
    return 1
