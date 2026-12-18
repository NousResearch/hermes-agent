"""Per-profile first-class Project store.

The schema is small and additive: column additions go through ``add_column_if_missing`` so
opening an old DB is always safe.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

from agent.session_worktrees import git_toplevel, main_checkout
from hermes_cli import profiles
from hermes_cli.sqlite_util import add_column_if_missing as _add_column_if_missing, open_db, write_txn
from hermes_constants import get_hermes_home


def projects_db_path() -> Path:
    """The per-profile projects DB path (``$HERMES_HOME/projects.db``)."""
    return get_hermes_home() / "projects.db"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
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
);

CREATE TABLE IF NOT EXISTS project_folders (
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    label       TEXT,
    is_primary  INTEGER NOT NULL DEFAULT 0,
    added_at    INTEGER NOT NULL,
    PRIMARY KEY (project_id, path)
);

CREATE INDEX IF NOT EXISTS idx_project_folders_path
    ON project_folders(path);

CREATE TABLE IF NOT EXISTS project_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
);

-- Git repos found by scanning the filesystem (desktop "repo-first" discovery).
-- Cached here so the overview is instant after the first scan instead of
-- re-walking the disk every time the Projects view opens.
CREATE TABLE IF NOT EXISTS discovered_repos (
    root          TEXT PRIMARY KEY,
    label         TEXT,
    last_seen     INTEGER NOT NULL
);

-- One row per archived project folded into another (``merge_projects``). ``snapshot`` is the JSON
-- needed to undo it: the target's pre-merge fields and the folders the merge added to it. No FK:
-- the record must outlive edits to either side so ``unmerge_project`` can refuse precisely.
CREATE TABLE IF NOT EXISTS project_merges (
    source_id   TEXT PRIMARY KEY,
    target_id   TEXT NOT NULL,
    merged_at   INTEGER NOT NULL,
    snapshot    TEXT NOT NULL
);

-- "Don't suggest this project for this chat again" from the unfiled-chats review.
CREATE TABLE IF NOT EXISTS filing_dismissals (
    session_id    TEXT NOT NULL,
    project_id    TEXT NOT NULL,
    dismissed_at  INTEGER NOT NULL,
    PRIMARY KEY (session_id, project_id)
);
"""

# Lowercase alphanumerics, hyphens, underscores; 1-64 chars; no leading separator. Strict enough to
# stop traversal/path separators, loose enough for kebab-case. Display formatting lives in ``name``.
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9\-_]{0,63}$")
# Deterministic branch slug: lowercase, separators collapsed, capped.
_BRANCH_SAFE_RE = re.compile(r"[^a-z0-9._-]+")
_INITIALIZED_PATHS: set[str] = set()
# TEXT columns added to `projects` after v1; re-applied idempotently on every open so a legacy DB
# upgrades in place.
_OPTIONAL_PROJECT_COLUMNS = ("board_slug", "primary_path", "icon", "color")
# Nullable TEXT columns that may be absent from a legacy row.
_OPTIONAL_ROW_FIELDS = ("description", "icon", "color", "board_slug", "primary_path")
_ACTIVE_META_KEY = "active_id"
_DISCOVERY_POLICY_META_KEY = "repo_discovery_policy"


def _slugify(name: str) -> str:
    """Derive a slug candidate from a human name (best-effort)."""
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower()).strip("-_")
    return s[:64].strip("-_") or "project"


def normalize_slug(slug: Optional[str]) -> Optional[str]:
    """Lowercase + strip a slug; validate; return ``None`` for empty."""
    s = str(slug).strip().lower() if slug is not None else ""
    if not s:
        return None
    if not _SLUG_RE.match(s):
        raise ValueError(
            f"invalid project slug {slug!r}: must be 1-64 chars, lowercase "
            f"alphanumerics / hyphens / underscores, not starting with "
            f"'-' or '_'"
        )
    return s


def _now() -> int:
    return int(time.time())


def _normalize_path(path: str) -> str:
    """Absolute, user-expanded, separator-normalized path (no trailing sep)."""
    p = os.path.abspath(os.path.expanduser(str(path).strip()))
    return p.rstrip("/\\") or p


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open (and initialize if needed) the per-profile projects DB.

    WAL with DELETE fallback for network filesystems (``hermes_state`` helper). Schema init is
    idempotent (``CREATE TABLE IF NOT EXISTS`` + additive migrations) and cached per-path per-process.
    """
    path = db_path if db_path is not None else projects_db_path()
    resolved = str(path.resolve())

    def _initialize(conn: sqlite3.Connection) -> None:
        if resolved in _INITIALIZED_PATHS:
            return
        conn.executescript(SCHEMA_SQL)
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
        for col in _OPTIONAL_PROJECT_COLUMNS:
            if col not in cols:
                _add_column_if_missing(conn, "projects", col, f"{col} TEXT")
        _INITIALIZED_PATHS.add(resolved)

    return open_db(path, db_label="projects.db", foreign_keys=True, initialize=_initialize)


@contextlib.contextmanager
def connect_closing(db_path: Optional[Path] = None):
    """Open a projects DB connection and close it on exit (sqlite3's own context manager only
    commits/rollbacks, so long-lived gateway/dashboard processes would leak fds otherwise)."""
    conn = connect(db_path=db_path)
    try:
        yield conn
    finally:
        with contextlib.suppress(Exception):
            conn.close()


@dataclass
class ProjectFolder:
    path: str
    label: Optional[str] = None
    is_primary: bool = False
    added_at: int = 0

    def to_dict(self) -> dict:
        return {"path": self.path, "label": self.label, "is_primary": bool(self.is_primary), "added_at": self.added_at}


@dataclass
class Project:
    id: str
    slug: str
    name: str
    created_at: int
    description: Optional[str] = None
    icon: Optional[str] = None
    color: Optional[str] = None
    board_slug: Optional[str] = None
    primary_path: Optional[str] = None
    archived: bool = False
    folders: list[ProjectFolder] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("id", "slug", "name", *_OPTIONAL_ROW_FIELDS)}
        return {**d, "archived": bool(self.archived), "created_at": self.created_at, "folders": [f.to_dict() for f in self.folders]}


def _load_project(conn: sqlite3.Connection, row: sqlite3.Row) -> Project:
    """Materialize a ``projects`` row together with its folders."""
    keys = row.keys()
    folders = conn.execute(
        "SELECT path, label, is_primary, added_at FROM project_folders WHERE project_id = ? ORDER BY is_primary DESC, added_at ASC",
        (row["id"],),
    ).fetchall()
    return Project(
        id=row["id"], slug=row["slug"], name=row["name"], created_at=row["created_at"],
        archived=bool(row["archived"]) if "archived" in keys else False,
        folders=[ProjectFolder(r["path"], r["label"], bool(r["is_primary"]), r["added_at"]) for r in folders],
        **{f: row[f] for f in _OPTIONAL_ROW_FIELDS if f in keys},
    )


def _unique_slug(conn: sqlite3.Connection, candidate: str) -> str:
    """Return ``candidate`` or ``candidate-2``, ``-3`` ... if taken."""
    n, slug = 1, candidate
    while conn.execute("SELECT 1 FROM projects WHERE slug = ?", (slug,)).fetchone() is not None:
        n += 1
        slug = candidate[: 64 - len(f"-{n}")].rstrip("-_") + f"-{n}"
    return slug


def _primary_path_key(path: str) -> str:
    """Comparison key for primary-path dedup (absolute + case/sep-normalized)."""
    return os.path.normcase(_normalize_path(path))


def find_by_primary_path(conn: sqlite3.Connection, path: str, *, include_archived: bool = False) -> Optional[Project]:
    """The first (oldest) project whose primary path matches ``path`` (separator/case normalized so
    equivalent Windows spellings don't slip past the dedup check), else None."""
    key = _primary_path_key(path)
    for proj in list_projects(conn, include_archived=include_archived) if key else ():
        primary = proj.primary_path or next(
            (f.path for f in proj.folders if f.is_primary), proj.folders[0].path if proj.folders else None
        )
        if primary and _primary_path_key(primary) == key:
            return proj
    return None


def create_project(
    conn: sqlite3.Connection, *, name: str, slug: Optional[str] = None, folders: Optional[Iterable[str]] = None,
    primary_path: Optional[str] = None, description: Optional[str] = None, icon: Optional[str] = None,
    color: Optional[str] = None, board_slug: Optional[str] = None, allow_duplicate_path: bool = False,
) -> str:
    """Create a project and return its id. ``folders`` are normalized to absolute paths; ``primary_path``
    is added to the folder set (if absent) and marked primary, else the first folder becomes primary."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("project name must not be empty")
    slug_candidate = normalize_slug(slug) if slug else _slugify(name)
    pid = "p_" + secrets.token_hex(4)
    now = _now()
    folder_paths = list(dict.fromkeys(p for p in map(_normalize_path, folders or []) if p))
    primary = _normalize_path(primary_path) if primary_path else None
    if primary and primary not in folder_paths:
        folder_paths.insert(0, primary)
    if primary is None and folder_paths:
        primary = folder_paths[0]
    existing = find_by_primary_path(conn, primary) if primary and not allow_duplicate_path else None
    if existing is not None:
        raise ValueError(
            f"folder already belongs to project '{existing.slug}' ({existing.id}); "
            "switch to it instead of creating a duplicate"
        )
    with write_txn(conn):
        conn.execute(
            "INSERT INTO projects (id, slug, name, description, icon, color, board_slug,  primary_path, created_at, archived) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
            (pid, _unique_slug(conn, slug_candidate), name, description, icon, color,
             normalize_slug(board_slug) if board_slug else None, primary, now),
        )
        conn.executemany(
            "INSERT INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (?, ?, ?, ?, ?)",
            [(pid, path, None, 1 if path == primary else 0, now) for path in folder_paths],
        )
    return pid


def list_projects(conn: sqlite3.Connection, *, include_archived: bool = False) -> list[Project]:
    sql = "SELECT * FROM projects" + ("" if include_archived else " WHERE archived = 0") + " ORDER BY created_at ASC"
    return [_load_project(conn, r) for r in conn.execute(sql).fetchall()]


def is_active_project_id(home: Path | str, project_id: str) -> bool:
    """Return True iff *project_id* names an unarchived project in ``<home>/projects.db``.

    Read-only: never creates ``projects.db`` when absent, and returns False if missing or unreadable.
    """
    if not isinstance(project_id, str) or not project_id.strip():
        return False
    db_path = Path(home) / "projects.db"
    if not db_path.is_file():
        return False
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    except sqlite3.Error:
        return False
    try:
        row = conn.execute("SELECT archived FROM projects WHERE id = ?", (project_id,)).fetchone()
        return row is not None and not bool(row[0])
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def active_project_primary_path(home: Path | str, project_id: str) -> Optional[str]:
    """The primary folder of the unarchived project *project_id* in ``<home>/projects.db`` when it is
    an existing directory, else None. Read-only, like :func:`is_active_project_id`."""
    if not isinstance(project_id, str) or not project_id.strip():
        return None
    db_path = Path(home) / "projects.db"
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT primary_path FROM projects WHERE id = ? AND archived = 0", (project_id,)).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    path = row[0] if row else None
    return path if isinstance(path, str) and path and os.path.isdir(path) else None


def get_project(conn: sqlite3.Connection, id_or_slug: str) -> Optional[Project]:
    """Look up a project by id first, then by slug."""
    row = (
        conn.execute("SELECT * FROM projects WHERE id = ?", (id_or_slug,)).fetchone()
        or conn.execute("SELECT * FROM projects WHERE slug = ?", (str(id_or_slug).lower(),)).fetchone()
    )
    return None if row is None else _load_project(conn, row)


_PROFILE_PROJECT_COLUMNS = "id, slug, name, primary_path"


def _profile_project_rows(profile: str, where: str, params: tuple) -> list[sqlite3.Row]:
    """``projects`` rows (identity + primary path ONLY) from another agent's store, read-only.

    The one cross-profile read Kanban needs: a board is shared by every agent while projects are
    per-agent, so the picker and a board's recorded owner name a project in a store other than the
    request's. Nothing else of that profile is opened, bound or returned, and a missing, invalid or
    unreadable store reads as no projects (never created, never migrated).
    """
    if not profiles.profile_exists(profile):
        return []
    db_path = profiles.get_profile_dir(profile) / "projects.db"
    if not db_path.is_file():
        return []
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return []
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(f"SELECT {_PROFILE_PROJECT_COLUMNS} FROM projects WHERE {where}", params).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _profile_project(row: sqlite3.Row) -> Project:
    return Project(id=row["id"], slug=row["slug"], name=row["name"], created_at=0,
                   primary_path=row["primary_path"] or None)


def list_profile_projects(profile: str) -> list[Project]:
    """Live projects of agent ``profile`` (id, slug, name, primary path only)."""
    rows = _profile_project_rows(profile, "archived = 0 ORDER BY created_at ASC", ())
    return [_profile_project(r) for r in rows]


def list_agent_projects() -> list[tuple[str, Project]]:
    """``(agent, project)`` for every agent's live projects, ``default`` first."""
    return [(name, p) for name in profiles.list_profile_names() for p in list_profile_projects(name)]


def canonical_agent(name: str) -> str:
    """The canonical agent (profile) name a project owner is stored under; ValueError if invalid."""
    return profiles.normalize_profile_name(name)


def get_profile_project(profile: str, id_or_slug: str) -> Optional[Project]:
    """Agent ``profile``'s live project by id, then slug (id, slug, name, primary path only)."""
    ref = str(id_or_slug or "").strip()
    if not ref:
        return None
    rows = (_profile_project_rows(profile, "archived = 0 AND id = ?", (ref,))
            or _profile_project_rows(profile, "archived = 0 AND slug = ?", (ref.lower(),)))
    return _profile_project(rows[0]) if rows else None


def update_project(
    conn: sqlite3.Connection, project_id: str, *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, board_slug: Optional[str] = None,
) -> bool:
    """Patch top-level project fields; only provided (non-None) fields change. ``icon``, ``color`` and
    ``board_slug`` take ``""`` to clear (store NULL) — ``None`` leaves the field untouched."""
    if name is not None:
        name = str(name).strip()
        if not name:
            raise ValueError("project name must not be empty")
    if board_slug is not None:
        board_slug = normalize_slug(board_slug) if board_slug.strip() else ""
    # (column, provided value, stored value) — "" clears icon/color/board_slug to NULL.
    fields = [
        (col, given, stored) for col, given, stored in (
            ("name", name, name), ("description", description, description), ("icon", icon, icon or None),
            ("color", color, color or None), ("board_slug", board_slug, board_slug or None),
        ) if given is not None
    ]
    if not fields:
        return False
    sets = ", ".join(f"{col} = ?" for col, _, _ in fields)
    return _execute_rowcount(conn, f"UPDATE projects SET {sets} WHERE id = ?", [f[2] for f in fields] + [project_id]) > 0


def _execute_rowcount(conn: sqlite3.Connection, sql: str, params) -> int:
    """Run one write statement in its own txn and return the affected row count."""
    with write_txn(conn):
        cur = conn.execute(sql, params)
    return cur.rowcount


def add_folder(conn: sqlite3.Connection, project_id: str, path: str, *, label: Optional[str] = None, is_primary: bool = False) -> str:
    """Add a folder to a project. Returns the normalized path."""
    norm = _normalize_path(path)
    if not norm:
        raise ValueError("folder path must not be empty")
    if get_project(conn, project_id) is None:
        raise ValueError(f"no such project: {project_id}")
    with write_txn(conn):
        conn.execute(
            "INSERT OR IGNORE INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (?, ?, ?, 0, ?)",
            (project_id, norm, label, _now()),
        )
        if label is not None:
            conn.execute("UPDATE project_folders SET label = ? WHERE project_id = ? AND path = ?", (label, project_id, norm))
        # An explicit primary, or the first folder of an empty project, becomes primary.
        if is_primary or conn.execute(
            "SELECT 1 FROM project_folders WHERE project_id = ? AND is_primary = 1", (project_id,)
        ).fetchone() is None:
            _set_primary_locked(conn, project_id, norm)
    return norm


def remove_folder(conn: sqlite3.Connection, project_id: str, path: str) -> bool:
    """Remove a folder from a project. Repoints primary if it was primary."""
    norm = _normalize_path(path)
    with write_txn(conn):
        was_primary = conn.execute(
            "SELECT is_primary FROM project_folders WHERE project_id = ? AND path = ?", (project_id, norm)
        ).fetchone()
        cur = conn.execute("DELETE FROM project_folders WHERE project_id = ? AND path = ?", (project_id, norm))
        if was_primary is not None and was_primary["is_primary"]:
            nxt = conn.execute(
                "SELECT path FROM project_folders WHERE project_id = ? ORDER BY added_at ASC LIMIT 1", (project_id,)
            ).fetchone()
            if nxt and nxt["path"]:
                _set_primary_locked(conn, project_id, nxt["path"])
            else:
                conn.execute("UPDATE projects SET primary_path = NULL WHERE id = ?", (project_id,))
    return cur.rowcount > 0


def _set_primary_locked(conn: sqlite3.Connection, project_id: str, path: str) -> None:
    """Set the primary folder (caller already holds a write txn)."""
    conn.execute("UPDATE project_folders SET is_primary = 0 WHERE project_id = ?", (project_id,))
    conn.execute("UPDATE project_folders SET is_primary = 1 WHERE project_id = ? AND path = ?", (project_id, path))
    conn.execute("UPDATE projects SET primary_path = ? WHERE id = ?", (path, project_id))


def set_primary(conn: sqlite3.Connection, project_id: str, path: str) -> bool:
    norm = _normalize_path(path)
    with write_txn(conn):
        if conn.execute("SELECT 1 FROM project_folders WHERE project_id = ? AND path = ?", (project_id, norm)).fetchone() is None:
            return False
        _set_primary_locked(conn, project_id, norm)
    return True


def archive_project(conn: sqlite3.Connection, project_id: str) -> bool:
    return _execute_rowcount(conn, "UPDATE projects SET archived = 1 WHERE id = ?", (project_id,)) > 0


def restore_project(conn: sqlite3.Connection, project_id: str) -> bool:
    return _execute_rowcount(conn, "UPDATE projects SET archived = 0 WHERE id = ?", (project_id,)) > 0


def delete_project(conn: sqlite3.Connection, project_id: str) -> bool:
    """Hard-delete a project and its folders (cascade)."""
    return _execute_rowcount(conn, "DELETE FROM projects WHERE id = ?", (project_id,)) > 0


# --- Consolidation: preview -> reversible merge -> rollback -----------------
#
# A merge never rewrites chat records or folders on disk: the source is archived (not deleted),
# the target gains the source's folders, and ``merge_aliases`` lets readers resolve a chat filed
# under the source to the target. Undo restores the target's own fields and folders and
# unarchives the source, so every chat lands back in the project it had before.

MERGE_FIELDS = ("description", "icon", "color", "board_slug")
MERGE_KEEP_CHOICES = ("source", "target")


@dataclass(frozen=True)
class MergeConflict:
    """A field both projects set differently: the merge needs the user to pick one."""

    field: str
    target_value: str
    source_value: str

    def to_dict(self) -> dict:
        return {"field": self.field, "target_value": self.target_value, "source_value": self.source_value}


@dataclass(frozen=True)
class MergePlan:
    """What folding ``source`` into ``target`` would change; computing it writes nothing."""

    source: Project
    target: Project
    added_folders: tuple[ProjectFolder, ...]
    shared_folders: tuple[str, ...]
    inherited: tuple[tuple[str, str], ...]
    conflicts: tuple[MergeConflict, ...]

    def to_dict(self) -> dict:
        return {
            "source": self.source.to_dict(), "target": self.target.to_dict(),
            "added_folders": [f.to_dict() for f in self.added_folders],
            "shared_folders": list(self.shared_folders),
            "inherited": [{"field": k, "value": v} for k, v in self.inherited],
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


class MergeChoiceRequired(ValueError):
    """A conflicting field has no (valid) ``keep`` choice; ``fields`` names each one."""

    def __init__(self, fields: Iterable[str]):
        self.fields = tuple(fields)
        super().__init__(
            "choose which value to keep for: " + ", ".join(self.fields)
            + " (keep each as 'source' or 'target')")


def _live_project(conn: sqlite3.Connection, ref: str, role: str) -> Project:
    proj = get_project(conn, str(ref or ""))
    if proj is None:
        raise ValueError(f"no such {role} project: {ref}")
    if proj.archived:
        raise ValueError(f"{role} project '{proj.slug}' is archived; restore it first")
    return proj


def plan_merge(conn: sqlite3.Connection, source_ref: str, target_ref: str) -> MergePlan:
    """Preview folding ``source`` into ``target`` (both live, distinct). Folders both own are kept
    once; a field only the source sets is inherited; a field both set differently is a conflict."""
    source = _live_project(conn, source_ref, "source")
    target = _live_project(conn, target_ref, "target")
    if source.id == target.id:
        raise ValueError("a project cannot be merged into itself")
    if source.id in _merge_chain(conn, target.id):
        # The target (restored by hand) still owes its merge into the source: recording the reverse
        # would make each undo wait on the other, so neither could ever run.
        raise ValueError(
            f"'{target.slug}' is still merged into '{source.slug}'; "
            f"run `hermes project unmerge {target.slug}` first")
    target_paths = {_primary_path_key(f.path) for f in target.folders}
    added = tuple(f for f in source.folders if _primary_path_key(f.path) not in target_paths)
    shared = tuple(f.path for f in source.folders if _primary_path_key(f.path) in target_paths)
    inherited, conflicts = [], []
    for name in MERGE_FIELDS:
        src, tgt = getattr(source, name) or "", getattr(target, name) or ""
        if src and not tgt:
            inherited.append((name, src))
        elif src and tgt and src != tgt:
            conflicts.append(MergeConflict(name, tgt, src))
    return MergePlan(source, target, added, shared, tuple(inherited), tuple(conflicts))


def merge_projects(
    conn: sqlite3.Connection, source_ref: str, target_ref: str, *, keep: Optional[dict] = None,
) -> MergePlan:
    """Fold ``source`` into ``target`` and return the plan that was applied.

    Every conflict needs ``keep[field]`` in :data:`MERGE_KEEP_CHOICES` or nothing is written
    (:class:`MergeChoiceRequired`). The plan is recomputed inside the write transaction, so a
    stale preview can never apply. The source is archived, never deleted; ``unmerge_project``
    undoes the whole merge."""
    keep = dict(keep or {})
    with write_txn(conn):
        plan = plan_merge(conn, source_ref, target_ref)
        missing = [c.field for c in plan.conflicts if keep.get(c.field) not in MERGE_KEEP_CHOICES]
        if missing:
            raise MergeChoiceRequired(missing)
        source, target = plan.source, plan.target
        owed = _merge_record(conn, source.id)
        if owed is not None:
            # A merged project restored by hand still owes that merge's undo; a second record
            # would replace it and strand what the first merge gave its target.
            raise ValueError(
                f"'{source.slug}' is still merged into '{_slug(conn, owed['target_id'])}'; "
                f"run `hermes project unmerge {source.slug}` first")
        fields = dict(plan.inherited)
        fields.update({c.field: c.source_value for c in plan.conflicts if keep[c.field] == "source"})
        active_moved = get_active_id(conn) == source.id
        # A folderless target's first folder becomes primary, as add_folder makes it.
        primary = None
        if not target.primary_path and plan.added_folders:
            added = [f.path for f in plan.added_folders]
            primary = source.primary_path if source.primary_path in added else added[0]
        snapshot = {
            "target_fields": {name: getattr(target, name) for name in fields},
            "applied_fields": fields,
            "added_folders": [f.path for f in plan.added_folders],
            "active_moved": active_moved,
        }
        now = _now()
        conn.executemany(
            "INSERT OR IGNORE INTO project_folders (project_id, path, label, is_primary, added_at) "
            "VALUES (?, ?, ?, 0, ?)",
            [(target.id, f.path, f.label, now) for f in plan.added_folders],
        )
        if primary:
            _set_primary_locked(conn, target.id, primary)
        for name, value in fields.items():
            conn.execute(f"UPDATE projects SET {name} = ? WHERE id = ?", (value, target.id))
        conn.execute("UPDATE projects SET archived = 1 WHERE id = ?", (source.id,))
        if active_moved:
            _upsert_meta_locked(conn, _ACTIVE_META_KEY, target.id)
        conn.execute(
            "INSERT INTO project_merges (source_id, target_id, merged_at, snapshot) VALUES (?, ?, ?, ?)",
            (source.id, target.id, now, json.dumps(snapshot)),
        )
    return plan


def _merge_record(conn: sqlite3.Connection, source_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT rowid, target_id, snapshot FROM project_merges WHERE source_id = ?", (source_id,)).fetchone()


def _merge_chain(conn: sqlite3.Connection, project_id: str) -> list[str]:
    """Every project ``project_id``'s outstanding merges lead to, nearest first."""
    chain: list[str] = []
    record = _merge_record(conn, project_id)
    while record is not None and record["target_id"] not in chain and record["target_id"] != project_id:
        chain.append(record["target_id"])
        record = _merge_record(conn, record["target_id"])
    return chain


def _slug(conn: sqlite3.Connection, project_id: str) -> str:
    row = conn.execute("SELECT slug FROM projects WHERE id = ?", (project_id,)).fetchone()
    return row["slug"] if row else project_id


def _undo_blocker(conn: sqlite3.Connection, record: sqlite3.Row) -> Optional[str]:
    """The merge that must be undone before ``record``: a later merge into the same target (it may
    rely on a folder or field this one added) or the target's own merge into another project."""
    later = conn.execute(
        "SELECT source_id FROM project_merges WHERE target_id = ? AND rowid > ? ORDER BY rowid DESC LIMIT 1",
        (record["target_id"], record["rowid"])).fetchone()
    if later is not None:
        return later["source_id"]
    return record["target_id"] if _merge_record(conn, record["target_id"]) is not None else None


def list_merges(conn: sqlite3.Connection) -> list[dict]:
    """Recorded merges, newest first: ``{source_id, target_id, merged_at}``."""
    rows = conn.execute("SELECT source_id, target_id, merged_at FROM project_merges ORDER BY merged_at DESC")
    return [dict(r) for r in rows.fetchall()]


def unmerge_project(conn: sqlite3.Connection, source_ref: str) -> Project:
    """Undo ``merge_projects`` for ``source``: drop the folders the merge gave the target, put back
    each target field the merge set unless it was edited since, unarchive the source, and return
    it. Merges into one target undo newest first, so no other merge loses what it relied on."""
    with write_txn(conn):
        source = get_project(conn, str(source_ref or ""))
        row = None if source is None else _merge_record(conn, source.id)
        if source is None or row is None:
            raise ValueError(f"'{source_ref}' was not merged into another project")
        blocker = _undo_blocker(conn, row)
        if blocker is not None:
            slug = _slug(conn, blocker)
            raise ValueError(f"undo the later merge of '{slug}' first: hermes project unmerge {slug}")
        snapshot = json.loads(row["snapshot"])
        target_id = row["target_id"]
        for path in snapshot.get("added_folders") or []:
            conn.execute("DELETE FROM project_folders WHERE project_id = ? AND path = ?", (target_id, path))
        applied = snapshot.get("applied_fields") or {}
        current = conn.execute("SELECT * FROM projects WHERE id = ?", (target_id,)).fetchone()
        for name, value in (snapshot.get("target_fields") or {}).items():
            if name in MERGE_FIELDS and current is not None and current[name] == applied.get(name):
                conn.execute(f"UPDATE projects SET {name} = ? WHERE id = ?", (value, target_id))
        primary = conn.execute("SELECT primary_path FROM projects WHERE id = ?", (target_id,)).fetchone()
        if primary and primary["primary_path"] in (snapshot.get("added_folders") or []):
            nxt = conn.execute(
                "SELECT path FROM project_folders WHERE project_id = ? ORDER BY added_at ASC LIMIT 1", (target_id,)
            ).fetchone()
            if nxt:
                _set_primary_locked(conn, target_id, nxt["path"])
            else:
                conn.execute("UPDATE projects SET primary_path = NULL WHERE id = ?", (target_id,))
        conn.execute("UPDATE projects SET archived = 0 WHERE id = ?", (source.id,))
        if snapshot.get("active_moved") and get_active_id(conn) == target_id:
            _upsert_meta_locked(conn, _ACTIVE_META_KEY, source.id)
        conn.execute("DELETE FROM project_merges WHERE source_id = ?", (source.id,))
    return dataclasses.replace(source, archived=False)


def merge_aliases(conn: sqlite3.Connection) -> dict[str, str]:
    """``{merged source id: live project id}`` for every still-archived merged source, following
    chains (A into B, then B into C resolves A to C). Readers use it so a chat filed under a
    merged project shows in the project it was merged into."""
    edges = {
        r["source_id"]: r["target_id"] for r in conn.execute(
            "SELECT m.source_id, m.target_id FROM project_merges m JOIN projects p ON p.id = m.source_id "
            "WHERE p.archived = 1").fetchall()
    }
    live = {p.id for p in list_projects(conn)}
    aliases: dict[str, str] = {}
    for source, first in edges.items():
        seen, cur = {source}, first
        while cur in edges and cur not in seen:
            seen.add(cur)
            cur = edges[cur]
        if cur in live:
            aliases[source] = cur
    return aliases


def dismiss_filing_suggestion(conn: sqlite3.Connection, session_id: str, project_id: str) -> None:
    """Never suggest ``project_id`` for chat ``session_id`` again."""
    project = get_project(conn, str(project_id or ""))
    if not str(session_id or "").strip() or project is None:
        raise ValueError("dismissing a suggestion needs a chat id and an existing project")
    with write_txn(conn):
        conn.execute(
            "INSERT OR IGNORE INTO filing_dismissals (session_id, project_id, dismissed_at) VALUES (?, ?, ?)",
            (session_id, project.id, _now()))


def filing_dismissals(conn: sqlite3.Connection) -> set[tuple[str, str]]:
    return {(r["session_id"], r["project_id"])
            for r in conn.execute("SELECT session_id, project_id FROM filing_dismissals").fetchall()}


# --- Active-project pointer + discovery policy (project_meta KV) --------------

def _upsert_meta_locked(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Upsert a project_meta row (caller already holds a write txn)."""
    conn.execute(
        "INSERT INTO project_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM project_meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_active(conn: sqlite3.Connection, project_id: Optional[str]) -> None:
    """Set (or clear, when ``None``) the active project pointer."""
    with write_txn(conn):
        if project_id is None:
            conn.execute("DELETE FROM project_meta WHERE key = ?", (_ACTIVE_META_KEY,))
        else:
            _upsert_meta_locked(conn, _ACTIVE_META_KEY, project_id)


def get_active_id(conn: sqlite3.Connection) -> Optional[str]:
    return _get_meta(conn, _ACTIVE_META_KEY)


def get_discovery_policy_key(conn: sqlite3.Connection) -> Optional[str]:
    return _get_meta(conn, _DISCOVERY_POLICY_META_KEY)


def _clear_repos_locked(conn: sqlite3.Connection, clear: bool, policy_key: Optional[str]) -> None:
    """Optionally wipe the scan cache, then record the policy key when given (caller holds a write txn)."""
    if clear:
        conn.execute("DELETE FROM discovered_repos")
    if policy_key is not None:
        _upsert_meta_locked(conn, _DISCOVERY_POLICY_META_KEY, policy_key)


def reconcile_discovered_repos_policy(conn: sqlite3.Connection, policy_key: str, *, preserve_unversioned: bool = False) -> bool:
    """Clear cached scan rows when their discovery policy changes; pre-policy rows are retained only
    for the backward-compatible default policy. Returns whether rows were cleared."""
    current = get_discovery_policy_key(conn)
    if current == policy_key:
        return False
    cleared = current is not None or not preserve_unversioned
    with write_txn(conn):
        _clear_repos_locked(conn, cleared, policy_key)
    return cleared


def clear_discovered_repos(conn: sqlite3.Connection, *, policy_key: Optional[str] = None) -> None:
    with write_txn(conn):
        _clear_repos_locked(conn, True, policy_key)


class DiscoveryPolicyChanged(RuntimeError):
    """The discovery cache was reconciled to another policy while a scan for this one ran."""


def record_discovered_repos(
    conn: sqlite3.Connection, repos: Iterable[tuple[str, Optional[str]]], *, replace: bool = False,
    policy_key: Optional[str] = None, only_if_current_policy: bool = False,
) -> int:
    """Persist scanned ``(root, label)`` repo roots (normalized; label falls back to basename) and
    return the row count. ``replace`` = authoritative fresh scan: stale rows are deleted first so old
    eval/worktree noise doesn't live forever. ``only_if_current_policy``: the rows come from a scan
    of ``policy_key``, so raise :class:`DiscoveryPolicyChanged` and write nothing when the cache was
    reconciled to another policy meanwhile (checked inside the write transaction)."""
    now = _now()
    rows = [
        (norm, label or os.path.basename(norm) or norm, now)
        for norm, label in ((_normalize_path(root), label) for root, label in repos) if norm
    ]
    with write_txn(conn):
        if only_if_current_policy and get_discovery_policy_key(conn) not in (None, policy_key):
            raise DiscoveryPolicyChanged(policy_key)
        if replace:
            conn.execute("DELETE FROM discovered_repos")
        if rows:
            conn.executemany(
                "INSERT INTO discovered_repos (root, label, last_seen) VALUES (?, ?, ?) "
                "ON CONFLICT(root) DO UPDATE SET label = excluded.label, last_seen = excluded.last_seen",
                rows,
            )
        _clear_repos_locked(conn, False, policy_key)
    return len(rows)


def list_discovered_repos(conn: sqlite3.Connection) -> list[dict]:
    """All cached discovered repo roots, most-recently-seen first."""
    return [dict(r) for r in conn.execute("SELECT root, label, last_seen FROM discovered_repos ORDER BY last_seen DESC").fetchall()]


def _main_clone_path(target: str, folders: Iterable[str]) -> Optional[str]:
    """``target`` translated into its repository's main clone when it sits in a linked worktree
    (``<main>/<same relative path>``), else None. Read from the worktree's own git metadata (its
    ``commondir``), never from a remote URL, so a separate clone of the same remote never maps here."""
    top = git_toplevel(target)
    if top is None:
        return None
    main = main_checkout(top, folders=folders)
    if os.path.normcase(main) == os.path.normcase(top):
        return None
    rel = os.path.relpath(os.path.realpath(target), top)
    return _normalize_path(main if rel == os.curdir else os.path.join(main, rel))


def project_for_path(conn: sqlite3.Connection, path: str, *, include_archived: bool = False) -> Optional[Project]:
    """Return the project owning ``path``: a folder owns it when equal or an ancestor, and the longest
    folder wins so nested projects resolve to the innermost one. A linked git worktree outside every
    folder resolves as the same path inside its main clone, so a project keeps its chats across
    ``git worktree add``/``remove`` wherever the worktree lives."""
    if not str(path or "").strip():
        return None
    rows = conn.execute(
        "SELECT pf.project_id AS pid, pf.path AS folder, p.archived FROM project_folders pf "
        "JOIN projects p ON p.id = pf.project_id"
    ).fetchall()
    folders = [(r["folder"], r["pid"]) for r in rows if include_archived or not r["archived"]]

    def owner(target: str, candidates: Iterable[tuple[str, str]]) -> Optional[str]:
        matches = ((folder, pid) for folder, pid in candidates
                   if target == folder or target.startswith(folder.rstrip("/\\") + os.sep))
        return max(matches, key=lambda match: len(match[0]), default=("", None))[1]

    target = _normalize_path(path)
    pid = owner(target, folders)
    if not pid and folders:
        # Archived checkout pointers still identify the repo, but cannot win the lookup.
        main_path = _main_clone_path(target, (r["folder"] for r in rows))
        if main_path:
            pid = owner(main_path, ((os.path.realpath(folder), pid) for folder, pid in folders))
    return get_project(conn, pid) if pid else None


def branch_name_for(project: Project, task_id: str, *, title: str = "") -> str:
    """Deterministic ``<project-slug>/<task-id>[-<title-slug>]`` branch name for a project-linked kanban
    task (stable and human-meaningful, replacing the random ``wt/<task-id>`` fallback)."""
    base = f"{project.slug or _slugify(project.name)}/{task_id}"
    tslug = _BRANCH_SAFE_RE.sub("-", str(title).strip().lower()).strip("-")[:40].strip("-") if title else ""
    return f"{base}-{tslug}" if tslug else base
