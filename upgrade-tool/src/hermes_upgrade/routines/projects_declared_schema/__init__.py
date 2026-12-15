import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.projects_open_memory import State

ROUTINE = 'projects-declared-schema'
# Tagged declarations: hermes_cli/projects_db.py (see binding).
_DDL = (
    """CREATE TABLE IF NOT EXISTS projects (
    id            TEXT PRIMARY KEY,
    slug          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    description   TEXT,
    icon          TEXT,
    color         TEXT,
    board_slug    TEXT,
    primary_path  TEXT,
    created_at    INTEGER NOT NULL,
    archived      INTEGER NOT NULL DEFAULT 0
)""",
    """CREATE TABLE IF NOT EXISTS project_folders (
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    label       TEXT,
    is_primary  INTEGER NOT NULL DEFAULT 0,
    added_at    INTEGER NOT NULL,
    PRIMARY KEY (project_id, path)
)""",
    """CREATE INDEX IF NOT EXISTS idx_project_folders_path
    ON project_folders(path)""",
    """CREATE TABLE IF NOT EXISTS project_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
)""",
    """-- Git repos found by scanning the filesystem (desktop "repo-first" discovery).
-- Cached here so the overview is instant after the first scan instead of
-- re-walking the disk every time the Projects view opens.
CREATE TABLE IF NOT EXISTS discovered_repos (
    root          TEXT PRIMARY KEY,
    label         TEXT,
    last_seen     INTEGER NOT NULL
)""",
)
_TABLES = ('projects', 'project_folders', 'project_meta', 'discovered_repos')
_INDEXES = ('idx_project_folders_path',)
_COLUMNS = ('board_slug TEXT', 'primary_path TEXT', 'icon TEXT', 'color TEXT')
_TABLE = 'projects'


# Original: the declarations never delete or rewrite application rows.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not state.extra.active:
        return False
    try:
        present = {row[0].lower() for row in db.execute(
            "SELECT name FROM sqlite_schema WHERE type IN ('table','view')",
        )}
        return (bool(set(_TABLES) - present)
                or any(not sqlitex.has_column(db, _TABLE, col.split()[0]) for col in _COLUMNS)
                or any(not sqlitex.index_exists(db, name) for name in _INDEXES))
    except sqlite3.Error:
        return True


# Original: reproduce the tagged declared opener, without applying live application writes.
def run(db: sqlite3.Connection, state: State) -> None:
    for statement, name in zip(_DDL, ('projects', 'project_folders', *_INDEXES, 'project_meta',
                                     'discovered_repos'), strict=True):
        try:
            db.execute(statement)
        except sqlite3.Error:
            state.stop(ROUTINE, f"projects.db: could not declare {name}.")
    for column in _COLUMNS:
        try:
            sqlitex.add_column_if_missing(db, _TABLE, column)
        except sqlite3.Error:
            state.stop(ROUTINE, f"projects.db: could not declare projects.{column.split()[0]}.")


VARIANTS = (Variant(ROUTINE, '0.20.0', pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
