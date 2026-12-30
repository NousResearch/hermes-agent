"""Every path the migration and its rollbacks touch under one profile home.

The work area ``<home>/state.db.v2-migration/`` holds the run ledger, the switch intent, ``work.db``, the staged
sqlite-v2 files in ``staged/``, the hard link of the original legacy file in ``legacy/`` and the check results. The backup
lives outside it, at ``<home>/state.db.pre-v2-<UTC>/``, so removing the work area never removes the backup. A
rollback works in ``<home>/state.db.v2-rollback/`` and moves the sqlite-v2 files aside to
``<home>/state.db.v2-retired-<UTC>/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

__all__ = ["V2_FILES", "Layout", "utc_stamp"]

# The provider's files in creation order (``_ddl.FILES``): state.db last.
V2_FILES = ("payloads.db", "projections.db", "state.db")


def utc_stamp(at: float) -> str:
    """``at`` as the ``YYYYmmddTHHMMSSZ`` suffix of a backup or retired directory."""
    return datetime.fromtimestamp(at, UTC).strftime("%Y%m%dT%H%M%SZ")


@dataclass(frozen=True)
class Layout:
    """The paths of one profile home's migration."""

    home: Path

    @property
    def state_db(self) -> Path:
        return self.home / "state.db"

    def live(self, name: str) -> Path:
        """Where sqlite-v2 file ``name`` (or ``state.db``) lives in the home."""
        return self.home / name

    @property
    def work(self) -> Path:
        return self.home / "state.db.v2-migration"

    @property
    def migration_json(self) -> Path:
        return self.work / "MIGRATION.json"

    @property
    def switch_json(self) -> Path:
        return self.work / "SWITCH.json"

    @property
    def checks_json(self) -> Path:
        return self.work / "CHECKS.json"

    @property
    def work_db(self) -> Path:
        return self.work / "work.db"

    @property
    def staged_dir(self) -> Path:
        return self.work / "staged"

    def staged(self, name: str) -> Path:
        return self.staged_dir / name

    @property
    def legacy(self) -> Path:
        return self.work / "legacy"

    @property
    def legacy_link(self) -> Path:
        return self.legacy / "state.db"

    @property
    def source_copy(self) -> Path:
        """The private copy of the backup that main's open-time schema additions bring up to date, made only when
        the source lacks a declared table or column; the migration then reads it instead of the backup."""
        return self.work / "source" / "state.db"

    def backup_dir(self, at: float) -> Path:
        return self.home / f"state.db.pre-v2-{utc_stamp(at)}"

    def backups(self) -> list[Path]:
        """Every backup directory in the home, oldest first."""
        return sorted(self.home.glob("state.db.pre-v2-*"))

    def stale_dir(self, at: float) -> Path:
        return self.work / f"work.stale-{utc_stamp(at)}"

    @property
    def rollback(self) -> Path:
        return self.home / "state.db.v2-rollback"

    @property
    def rollback_json(self) -> Path:
        return self.rollback / "ROLLBACK.json"

    @property
    def rollback_work(self) -> Path:
        return self.rollback / "work"

    @property
    def rollback_staging(self) -> Path:
        return self.home / "state.db.rollback-staging"

    def retired_dir(self, at: float) -> Path:
        return self.home / f"state.db.v2-retired-{utc_stamp(at)}"
