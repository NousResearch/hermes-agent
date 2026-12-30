"""Typed outcomes of ``hermes sessions migrate-store``: a refusal writes nothing that matters (the live store stays
selected and untouched), a failure leaves the run resumable."""

from __future__ import annotations

__all__ = ["REASONS", "MigrationFailed", "MigrationRefused"]

# Every reason a migration or rollback is refused before it switches anything.
REASONS = frozenset({
    "held", "wrong_provider", "not_legacy", "not_v2", "schema", "disk", "checks_failed", "no_store",
    "unsupported", "no_backup", "backup_mismatch", "changed", "wal",
})


class MigrationRefused(Exception):
    """The command will not run (or not switch): ``reason`` is one of ``REASONS``, ``detail`` the operator text.
    Nothing was switched; the configured provider and its store are as they were."""

    def __init__(self, reason: str, detail: str) -> None:
        assert reason in REASONS, reason
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


class MigrationFailed(Exception):
    """A step failed after the backup, and a rerun resumes from the last durable marker; or a rollback has switched and
    the file now in use is not the one it checked."""
