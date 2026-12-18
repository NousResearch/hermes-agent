"""Per-profile first-class Project store.

The schema is small and additive: column additions go through ``add_column_if_missing`` so
opening an old DB is always safe.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import sqlite3
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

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

-- Project sources: the files (and saved replies) a user picked for reuse across the project's
-- chats. A row is the approval; detaching deletes the row, never the file it names.
CREATE TABLE IF NOT EXISTS project_sources (
    id                 TEXT PRIMARY KEY,
    project_id         TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind               TEXT NOT NULL,
    label              TEXT NOT NULL,
    path               TEXT,
    body               TEXT,
    origin_session_id  TEXT,
    origin_message_id  TEXT,
    connector          TEXT,
    connection_id      TEXT,
    object_id          TEXT,
    object_kind        TEXT,
    added_at           INTEGER NOT NULL,
    updated_at         INTEGER NOT NULL,
    UNIQUE (project_id, label)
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
# Connector-reference columns of `project_sources`, added in place to a table created without them.
_OPTIONAL_SOURCE_COLUMNS = ("connector", "connection_id", "object_id", "object_kind")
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
        src_cols = {row["name"] for row in conn.execute("PRAGMA table_info(project_sources)")}
        for col in _OPTIONAL_SOURCE_COLUMNS:
            if col not in src_cols:
                _add_column_if_missing(conn, "project_sources", col, f"{col} TEXT")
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


def project_for_path(conn: sqlite3.Connection, path: str, *, include_archived: bool = False) -> Optional[Project]:
    """Return the project owning ``path``: a folder owns it when equal or an ancestor, and the longest
    folder wins so nested projects resolve to the innermost one."""
    if not str(path or "").strip():
        return None
    target = _normalize_path(path)
    sql = "SELECT pf.project_id AS pid, pf.path AS folder FROM project_folders pf JOIN projects p ON p.id = pf.project_id"
    if not include_archived:
        sql += " WHERE p.archived = 0"

    def owns(folder: str) -> bool:
        stem = folder.rstrip("/\\")
        return target == folder or target.startswith(stem + os.sep) or target.startswith(stem + "/")

    owners = [row for row in conn.execute(sql).fetchall() if owns(row["folder"])]
    return get_project(conn, max(owners, key=lambda r: len(r["folder"]))["pid"]) if owners else None


def branch_name_for(project: Project, task_id: str, *, title: str = "") -> str:
    """Deterministic ``<project-slug>/<task-id>[-<title-slug>]`` branch name for a project-linked kanban
    task (stable and human-meaningful, replacing the random ``wt/<task-id>`` fallback)."""
    base = f"{project.slug or _slugify(project.name)}/{task_id}"
    tslug = _BRANCH_SAFE_RE.sub("-", str(title).strip().lower()).strip("-")[:40].strip("-") if title else ""
    return f"{base}-{tslug}" if tslug else base


# --- Project sources (approved files and saved replies) ----------------------

SOURCE_KIND_FILE = "file"
SOURCE_KIND_REPLY = "reply"
SOURCE_KIND_CONNECTOR = "connector"
_MAX_SOURCE_LABEL = 120
_LABEL_UNSAFE_RE = re.compile(r"""[\s()\[\]{}<>"'`]+""")


@dataclass
class ProjectSource:
    """One approved source. ``file`` rows name a path that is read at use time (never copied);
    ``reply`` rows hold an editable text snapshot plus the turn it came from."""

    id: str
    project_id: str
    kind: str
    label: str
    added_at: int
    updated_at: int
    path: Optional[str] = None
    body: Optional[str] = None
    origin_session_id: Optional[str] = None
    origin_message_id: Optional[str] = None
    origin_folder: Optional[str] = None
    connector: Optional[str] = None
    connection_id: Optional[str] = None
    object_id: Optional[str] = None
    object_kind: Optional[str] = None

    def file_status(self) -> dict:
        """``available`` / ``modified_at`` / ``size`` of a file source, read now (a moved or deleted
        file reads unavailable, never a stale copy)."""
        try:
            st = os.stat(self.path) if self.path else None
        except OSError:
            st = None
        ok = st is not None and stat.S_ISREG(st.st_mode)
        return {"available": ok, "modified_at": int(st.st_mtime) if ok else None, "size": st.st_size if ok else None}

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "id", "project_id", "kind", "label", "added_at", "updated_at", "path", "origin_session_id",
            "origin_message_id", "origin_folder", "connector", "object_id", "object_kind")}
        if self.kind == SOURCE_KIND_FILE:
            d.update(self.file_status())
        elif self.kind == SOURCE_KIND_CONNECTOR:
            # Readable only by asking the connector as the viewer at use time; never assumed here.
            d.update({"available": None, "modified_at": None, "size": None})
        else:
            d.update({"available": True, "modified_at": self.updated_at, "size": len(self.body or ""), "body": self.body})
        return d


def _clean_label(label: str) -> str:
    """A label that reads back whole as one ``@source:<label>`` token: whitespace, quotes and brackets
    become ``-`` and trailing sentence punctuation is dropped (the reference parser strips it)."""
    text = _LABEL_UNSAFE_RE.sub("-", str(label or "").strip())[:_MAX_SOURCE_LABEL].rstrip(",.;!?-")
    if not text:
        raise ValueError("source label must not be empty")
    return text


def _unique_label(conn: sqlite3.Connection, project_id: str, label: str) -> str:
    """``label`` or ``stem-2.ext``, ``stem-3.ext`` ... when another source of the project holds it."""
    stem, ext = os.path.splitext(label)
    n, candidate = 1, label
    while conn.execute(
        "SELECT 1 FROM project_sources WHERE project_id = ? AND label = ?", (project_id, candidate)
    ).fetchone() is not None:
        n += 1
        candidate = f"{stem}-{n}{ext}"
    return candidate


def _source_from_row(row: sqlite3.Row, folders: list[str]) -> ProjectSource:
    path = row["path"]
    origin = None
    if path:
        owners = [f for f in folders if path == f or path.startswith(f.rstrip("/\\") + os.sep)]
        origin = max(owners, key=len) if owners else None
    return ProjectSource(
        id=row["id"], project_id=row["project_id"], kind=row["kind"], label=row["label"], added_at=row["added_at"],
        updated_at=row["updated_at"], path=path, body=row["body"], origin_session_id=row["origin_session_id"],
        origin_message_id=row["origin_message_id"], origin_folder=origin,
        **{col: row[col] for col in _OPTIONAL_SOURCE_COLUMNS if col in row.keys()},
    )


def _project_folder_paths(conn: sqlite3.Connection, project_id: str) -> list[str]:
    return [r["path"] for r in conn.execute("SELECT path FROM project_folders WHERE project_id = ?", (project_id,))]


def _insert_source(conn: sqlite3.Connection, project_id: str, kind: str, label: str, **cols) -> ProjectSource:
    if get_project(conn, project_id) is None:
        raise ValueError(f"no such project: {project_id}")
    sid, now = "src_" + secrets.token_hex(4), _now()
    with write_txn(conn):
        conn.execute(
            "INSERT INTO project_sources (id, project_id, kind, label, path, body, origin_session_id, origin_message_id, "
            "connector, connection_id, object_id, object_kind, added_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, project_id, kind, _unique_label(conn, project_id, label), cols.get("path"), cols.get("body"),
             cols.get("origin_session_id"), cols.get("origin_message_id"),
             *(cols.get(c) for c in _OPTIONAL_SOURCE_COLUMNS), now, now),
        )
    return _load_source(conn, project_id, sid)


def _load_source(conn: sqlite3.Connection, project_id: str, source_id: str) -> ProjectSource:
    src = get_source(conn, project_id, source_id)
    if src is None:
        raise ValueError(f"no such source: {source_id}")
    return src


def add_file_source(conn: sqlite3.Connection, project_id: str, path: str, *, label: Optional[str] = None) -> ProjectSource:
    """Approve one existing file as a project source; re-adding the same path returns its row."""
    # The real path is what was approved: a symlink retargeted later no longer matches it.
    norm = os.path.realpath(_normalize_path(path))
    if not os.path.isfile(norm):
        raise ValueError(f"not a file: {norm}")
    row = conn.execute(
        "SELECT id FROM project_sources WHERE project_id = ? AND kind = ? AND path = ?",
        (project_id, SOURCE_KIND_FILE, norm),
    ).fetchone()
    if row is not None:
        return _load_source(conn, project_id, row["id"])
    return _insert_source(conn, project_id, SOURCE_KIND_FILE, _clean_label(label or os.path.basename(norm)), path=norm)


def add_reply_source(
    conn: sqlite3.Connection, project_id: str, *, body: str, label: str, session_id: Optional[str] = None,
    message_id: Optional[str] = None,
) -> ProjectSource:
    """Save a text snapshot (an assistant reply) as a project source, keeping the turn it came from."""
    if not str(body or "").strip():
        raise ValueError("reply text must not be empty")
    return _insert_source(conn, project_id, SOURCE_KIND_REPLY, _clean_label(label), body=str(body),
                          origin_session_id=session_id, origin_message_id=None if message_id is None else str(message_id))


def add_connector_source(
    conn: sqlite3.Connection, project_id: str, *, connector: str, connection_id: str, object_id: str, object_kind: str,
    label: str,
) -> ProjectSource:
    """Attach one named connector object (a Drive file or folder) by reference: no content, link or token is
    stored, only which object and which of the attaching viewer's accounts it was attached with. Re-adding
    the same object through the same account returns its row."""
    from tools.connectors.project_source import check_object_ref

    check_object_ref(connector, object_kind, object_id)
    row = conn.execute(
        "SELECT id FROM project_sources WHERE project_id = ? AND kind = ? AND connector = ? AND connection_id = ? "
        "AND object_id = ?", (project_id, SOURCE_KIND_CONNECTOR, connector, connection_id, object_id),
    ).fetchone()
    if row is not None:
        return _load_source(conn, project_id, row["id"])
    return _insert_source(conn, project_id, SOURCE_KIND_CONNECTOR, _clean_label(label), connector=connector,
                          connection_id=connection_id, object_id=object_id, object_kind=object_kind)


def list_sources(conn: sqlite3.Connection, project_id: str) -> list[ProjectSource]:
    folders = _project_folder_paths(conn, project_id)
    rows = conn.execute("SELECT * FROM project_sources WHERE project_id = ? ORDER BY added_at ASC, label ASC", (project_id,))
    return [_source_from_row(r, folders) for r in rows.fetchall()]


def get_source(conn: sqlite3.Connection, project_id: str, ref: str) -> Optional[ProjectSource]:
    """A project's source by id, then exact label, then case-insensitive label; never by path."""
    ref = str(ref or "").strip()
    row = None
    for sql in ("id = ?", "label = ?", "lower(label) = lower(?)"):
        row = conn.execute(f"SELECT * FROM project_sources WHERE project_id = ? AND {sql}", (project_id, ref)).fetchone()
        if row is not None or not ref:
            break
    return None if row is None else _source_from_row(row, _project_folder_paths(conn, project_id))


def update_source(
    conn: sqlite3.Connection, project_id: str, source_id: str, *, label: Optional[str] = None, body: Optional[str] = None,
) -> bool:
    """Rename a source, or edit a saved reply's text (a file source's content lives in the file)."""
    src = get_source(conn, project_id, source_id)
    if src is None:
        return False
    if body is not None and src.kind != SOURCE_KIND_REPLY:
        raise ValueError("only a saved reply's text can be edited here; edit the file itself")
    sets, params = [], []
    if label is not None and _clean_label(label) != src.label:
        sets.append("label = ?")
        params.append(_unique_label(conn, project_id, _clean_label(label)))
    if body is not None:
        if not body.strip():
            raise ValueError("reply text must not be empty")
        sets.append("body = ?")
        params.append(body)
    if not sets:
        return False
    sql = f"UPDATE project_sources SET {', '.join(sets)}, updated_at = ? WHERE id = ? AND project_id = ?"
    return _execute_rowcount(conn, sql, [*params, _now(), src.id, project_id]) > 0


def source_completions(cwd: str, query: str = "") -> list[tuple[str, str]]:
    """``(reference value, meta)`` for each source of the project owning ``cwd`` whose label starts
    with ``query`` (case-insensitive): what ``@source:`` autocompletes to. Read-only; no projects DB
    means no sources."""
    if not projects_db_path().is_file():
        return []
    with connect_closing() as conn:
        project = project_for_path(conn, cwd)
        if project is None:
            return []
        sources = list_sources(conn, project.id)
    want = str(query or "").lower()
    out = []
    for src in sources:
        if not src.label.lower().startswith(want):
            continue
        status = src.file_status() if src.kind == SOURCE_KIND_FILE else {"available": True}
        kind = f"{src.connector} {src.object_kind}" if src.kind == SOURCE_KIND_CONNECTOR else src.kind
        meta = f"{project.name} · {kind}" + ("" if status["available"] else " · missing")
        out.append((src.label, meta))
    return out


def detach_source(conn: sqlite3.Connection, project_id: str, source_id: str) -> bool:
    """Remove a source from the project. The file it names is never touched."""
    src = get_source(conn, project_id, source_id)
    if src is None:
        return False
    return _execute_rowcount(conn, "DELETE FROM project_sources WHERE id = ? AND project_id = ?", (src.id, project_id)) > 0
