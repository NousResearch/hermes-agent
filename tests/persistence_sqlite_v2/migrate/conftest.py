"""Shared fixtures of the migrate-store tests: the legacy shapes store, migrated once per module into staged files."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate import _stage
from persistence.sqlite_v2.migrate._layout import Layout

from . import legacy_fixture

NOW = 1_800_000_000.0


def legacy_home(base: Path) -> Path:
    """A home holding the legacy fixture store, checkpointed into one file (rollback journal)."""
    home = base / "home"
    legacy_fixture.build(home)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    return home


def stage(home: Path, *, chunk: int = 3) -> tuple[Path, Layout]:
    """The fixture's backup copy and the layout whose ``staged/`` holds the migrated, projected files."""
    backup = home / "backup" / "state.db"
    backup.parent.mkdir()
    shutil.copyfile(home / "state.db", backup)
    layout = Layout(home)
    layout.work.mkdir(parents=True)
    _stage.create_files(layout, backup, now=NOW)
    _stage.migrate(layout, backup, now=NOW, chunk=chunk)
    _stage.project(layout, now=NOW)
    return backup, layout


@pytest.fixture(scope="module")
def migrated(tmp_path_factory) -> tuple[Path, Layout]:
    return stage(legacy_home(tmp_path_factory.mktemp("migrated")))
