"""Per-profile first-class Projects store.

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

from agent.session_worktrees import git_toplevel, main_checkout
from hermes_cli import profiles
from hermes_cli.sqlite_util import add_column_if_missing as _add_column_if_missing, open_db, write_txn
from hermes_constants import get_hermes_home, profile_layout_name, profile_layout_root


def shared_projects_root(home: Path | str | None = None) -> tuple[Path, str]:
    """``(host_root, profile_name)`` for *home* (the current Hermes home by default).

    A profile home is ``<root>/profiles/<name>``; every profile on that host shares
    ``<root>/projects.db``. A plain home (the default profile, a standalone test home, or a
    custom deployment) is its own host root and therefore keeps its DB exactly where it was.
    """
    base = Path(home) if home is not None else get_hermes_home()
    return profile_layout_root(base), profile_layout_name(base) or "default"


def projects_db_path(home: Path | str | None = None) -> Path:
    """The host's shared projects DB (``<host_root>/projects.db``)."""
    return shared_projects_root(home)[0] / "projects.db"


def current_profile() -> str:
    """The profile (agent) this process's Hermes home is bound to."""
    return shared_projects_root()[1]


def _profile_name(profile: Optional[str] = None) -> str:
    """Canonical profile id for *profile* (the current Hermes home when omitted)."""
    return profiles.normalize_profile_name(profile) if profile else current_profile()


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,),
    ).fetchone() is not None


def _legacy_value(row: sqlite3.Row, key: str, default=None):
    return row[key] if key in row.keys() else default


def _migration_signature(path: Path) -> Optional[str]:
    try:
        st = path.stat()
    except OSError:
        return None
    return f"{st.st_mtime_ns}:{st.st_size}"


def _backfill_legacy_rows(conn: sqlite3.Connection) -> None:
    """Attach every pre-sharing project to ``default`` and seed its active pointer.

    Idempotent and additive: rows that already name an agent are never touched. Runs on every
    open so a database written by an older Hermes (or a racing migrator) still converges.
    """
    unattached = conn.execute(
        "SELECT 1 FROM projects p WHERE NOT EXISTS "
        "(SELECT 1 FROM project_agents pa WHERE pa.project_id = p.id) LIMIT 1",
    ).fetchone() is not None
    active = _get_meta(conn, _ACTIVE_META_KEY)
    needs_active = bool(
        active
        and conn.execute("SELECT 1 FROM projects WHERE id = ?", (active,)).fetchone() is not None
        and conn.execute(
            "SELECT 1 FROM project_active_by_profile WHERE profile = 'default'",
        ).fetchone() is None
    )
    if not unattached and not needs_active:
        return
    with write_txn(conn):
        if unattached:
            conn.execute(
                "INSERT OR IGNORE INTO project_agents (project_id, profile, added_at) "
                "SELECT p.id, 'default', p.created_at FROM projects p "
                "WHERE NOT EXISTS (SELECT 1 FROM project_agents pa WHERE pa.project_id = p.id)",
            )
        if needs_active:
            conn.execute(
                "INSERT OR IGNORE INTO project_active_by_profile (profile, project_id) VALUES ('default', ?)",
                (active,),
            )


def _migration_slug(conn: sqlite3.Connection, slug: str, profile: str) -> str:
    """A free slug for an imported legacy project, preferring the original spelling."""
    candidate = str(slug or "project").strip().lower() or "project"
    if conn.execute("SELECT 1 FROM projects WHERE slug = ?", (candidate,)).fetchone() is None:
        return candidate
    suffixed = f"{candidate[: 64 - len(profile) - 1].rstrip('-_')}-{profile}".strip("-_")
    return _unique_slug(conn, suffixed or f"project-{profile}")


def _import_legacy_profile(conn: sqlite3.Connection, legacy: Path, profile: str, signature: str) -> None:
    """Copy a legacy per-profile ``projects.db`` into the shared store, preserving project ids.

    Opened read-only; the old file is never removed. Ids are preserved verbatim so every
    ``state.db`` ``sessions.project_id`` the profile recorded keeps resolving; slug collisions
    get a profile suffix (then ``-2``, …). Folders, discovery rows and the active pointer merge
    non-destructively.
    """
    try:
        legacy_conn = sqlite3.connect(f"{legacy.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return
    legacy_conn.row_factory = sqlite3.Row
    try:
        if not _table_exists(legacy_conn, "projects"):
            return
        projects = legacy_conn.execute("SELECT * FROM projects").fetchall()
        folders = legacy_conn.execute("SELECT * FROM project_folders").fetchall() if _table_exists(
            legacy_conn, "project_folders") else []
        repos = legacy_conn.execute("SELECT * FROM discovered_repos").fetchall() if _table_exists(
            legacy_conn, "discovered_repos") else []
        active = (
            _get_meta(legacy_conn, _ACTIVE_META_KEY) if _table_exists(legacy_conn, "project_meta") else None
        )
        if not active and _table_exists(legacy_conn, "project_active_by_profile"):
            row = legacy_conn.execute(
                "SELECT project_id FROM project_active_by_profile WHERE profile = ?", (profile,),
            ).fetchone()
            active = row[0] if row else None
    except sqlite3.Error:
        return
    finally:
        legacy_conn.close()

    key = f"migrated_profile:{profile}"
    now = _now()
    imported = set()
    with write_txn(conn):
        if _get_meta(conn, key) == signature:
            return
        for row in projects:
            pid = str(row["id"])
            imported.add(pid)
            if conn.execute("SELECT 1 FROM projects WHERE id = ?", (pid,)).fetchone() is None:
                conn.execute(
                    "INSERT INTO projects (id, slug, name, description, icon, color, board_slug, "
                    "primary_path, created_at, archived) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        pid, _migration_slug(conn, str(_legacy_value(row, "slug") or "project"), profile),
                        row["name"] or pid,
                        _legacy_value(row, "description"), _legacy_value(row, "icon"),
                        _legacy_value(row, "color"), _legacy_value(row, "board_slug"),
                        _legacy_value(row, "primary_path"),
                        int(_legacy_value(row, "created_at") or now),
                        int(_legacy_value(row, "archived") or 0),
                    ),
                )
            conn.execute(
                "INSERT OR IGNORE INTO project_agents (project_id, profile, added_at) VALUES (?, ?, ?)",
                (pid, profile, int(_legacy_value(row, "created_at") or now)),
            )
        for folder in folders:
            pid = str(folder["project_id"])
            if pid in imported:
                conn.execute(
                    "INSERT OR IGNORE INTO project_folders (project_id, path, label, is_primary, added_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        pid, folder["path"], _legacy_value(folder, "label"),
                        int(_legacy_value(folder, "is_primary") or 0),
                        int(_legacy_value(folder, "added_at") or now),
                    ),
                )
        for repo in repos:
            root = str(_legacy_value(repo, "root") or "")
            if root:
                conn.execute(
                    "INSERT INTO profile_repos (profile, root, label, last_seen) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(profile, root) DO UPDATE SET label = excluded.label, last_seen = excluded.last_seen",
                    (profile, root, _legacy_value(repo, "label"), int(_legacy_value(repo, "last_seen") or now)),
                )
        if active and str(active) in imported and not conn.execute(
            "SELECT 1 FROM project_active_by_profile WHERE profile = ?", (profile,),
        ).fetchone():
            conn.execute(
                "INSERT OR IGNORE INTO project_active_by_profile (profile, project_id) VALUES (?, ?)",
                (profile, active),
            )
        _upsert_meta_locked(conn, key, signature)


def _maybe_migrate_profile(conn: sqlite3.Connection, host_root: Path, profile: str) -> None:
    """Import a named profile's legacy ``projects.db`` when its file moved since last time."""
    if profile == "default":
        return
    legacy = host_root / "profiles" / profile / "projects.db"
    signature = _migration_signature(legacy)
    if signature is None:
        return
    if _get_meta(conn, f"migrated_profile:{profile}") == signature:
        return
    _import_legacy_profile(conn, legacy, profile, signature)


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

-- Which agents (profiles) a project is attached to. A project without a row here is legacy
-- data and is backfilled to ``default`` on open.
CREATE TABLE IF NOT EXISTS project_agents (
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    profile     TEXT NOT NULL,
    added_at    INTEGER NOT NULL,
    PRIMARY KEY (project_id, profile)
);

CREATE INDEX IF NOT EXISTS idx_project_agents_profile
    ON project_agents(profile, project_id);

-- Per-profile active project. ``default`` is mirrored into project_meta.active_id so older
-- readers (and pre-sharing DBs) keep seeing the active project unchanged.
CREATE TABLE IF NOT EXISTS project_active_by_profile (
    profile     TEXT PRIMARY KEY,
    project_id  TEXT REFERENCES projects(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS project_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
);

-- Git repos found by scanning the filesystem (desktop "repo-first" discovery).
-- Cached here so the overview is instant after the first scan instead of
-- re-walking the disk every time the Projects view opens.
CREATE TABLE IF NOT EXISTS profile_repos (
    profile       TEXT NOT NULL,
    root          TEXT NOT NULL,
    label         TEXT,
    last_seen     INTEGER NOT NULL,
    PRIMARY KEY (profile, root)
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


def connect(
    db_path: Optional[Path] = None, *, profile: Optional[str] = None, migrate: bool = True,
) -> sqlite3.Connection:
    """Open (and initialize if needed) the projects DB.

    Without *db_path* this is the host's shared store for the current profile
    (``<host_root>/projects.db``), so every agent on the machine sees the projects it is
    attached to. An explicit *db_path* still opens that exact file untouched (tests, tools,
    read-only exports); *profile* only scopes which agent's rows that file is read as.

    WAL with DELETE fallback for network filesystems (``hermes_state`` helper). Schema init is
    idempotent (``CREATE TABLE IF NOT EXISTS`` + additive migrations) and cached per-path
    per-process; the additive legacy migration runs on every open (bounded by its stat marker).
    """
    if db_path is not None:
        path = Path(db_path)
        host_root = path.parent
    else:
        host_root, _ = shared_projects_root()
        path = host_root / "projects.db"
    active_profile = _profile_name(profile) if profile is not None else (
        "default" if db_path is not None else current_profile())
    resolved = str(path.resolve())

    def _initialize(conn: sqlite3.Connection) -> None:
        if resolved not in _INITIALIZED_PATHS:
            conn.executescript(SCHEMA_SQL)
            if _table_exists(conn, "discovered_repos") and not _get_meta(conn, "repos_imported"):
                with write_txn(conn):
                    if not _get_meta(conn, "repos_imported"):
                        conn.execute(
                            "INSERT OR IGNORE INTO profile_repos "
                            "SELECT 'default', root, label, last_seen FROM discovered_repos"
                        )
                        _upsert_meta_locked(conn, "repos_imported", "1")
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
            for col in _OPTIONAL_PROJECT_COLUMNS:
                if col not in cols:
                    _add_column_if_missing(conn, "projects", col, f"{col} TEXT")
            _INITIALIZED_PATHS.add(resolved)
        _backfill_legacy_rows(conn)
        if migrate:
            _maybe_migrate_profile(conn, host_root, active_profile)

    return open_db(path, db_label="projects.db", foreign_keys=True, initialize=_initialize)


@contextlib.contextmanager
def connect_closing(
    db_path: Optional[Path] = None, *, profile: Optional[str] = None, migrate: bool = True,
):
    """Open a projects DB connection and close it on exit (sqlite3's own context manager only
    commits/rollbacks, so long-lived gateway/dashboard processes would leak fds otherwise)."""
    conn = connect(db_path=db_path, profile=profile, migrate=migrate)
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
    agents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("id", "slug", "name", *_OPTIONAL_ROW_FIELDS)}
        return {**d, "archived": bool(self.archived), "created_at": self.created_at,
                "folders": [f.to_dict() for f in self.folders], "agents": list(self.agents)}


def _project_agents(conn: sqlite3.Connection, project_id: str) -> list[str]:
    """Canonical agent names attached to *project_id*, sorted for a deterministic wire value."""
    return [
        row["profile"] for row in conn.execute(
            "SELECT profile FROM project_agents WHERE project_id = ? ORDER BY profile ASC", (project_id,),
        ).fetchall()
    ]


def _load_project(conn: sqlite3.Connection, row: sqlite3.Row) -> Project:
    """Materialize a ``projects`` row together with its folders and attached agents."""
    keys = row.keys()
    folders = conn.execute(
        "SELECT path, label, is_primary, added_at FROM project_folders WHERE project_id = ? ORDER BY is_primary DESC, added_at ASC",
        (row["id"],),
    ).fetchall()
    return Project(
        id=row["id"], slug=row["slug"], name=row["name"], created_at=row["created_at"],
        archived=bool(row["archived"]) if "archived" in keys else False,
        folders=[ProjectFolder(r["path"], r["label"], bool(r["is_primary"]), r["added_at"]) for r in folders],
        agents=_project_agents(conn, row["id"]),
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


def find_by_primary_path(
    conn: sqlite3.Connection, path: str, *, include_archived: bool = False, profile: Optional[str] = None,
) -> Optional[Project]:
    """The first (oldest) project *profile* sees whose primary path matches ``path`` (separator/case
    normalized so equivalent Windows spellings don't slip past the dedup check), else None."""
    key = _primary_path_key(path)
    for proj in list_projects(conn, include_archived=include_archived, profile=profile) if key else ():
        primary = proj.primary_path or next(
            (f.path for f in proj.folders if f.is_primary), proj.folders[0].path if proj.folders else None
        )
        if primary and _primary_path_key(primary) == key:
            return proj
    return None


def _canonical_agent_names(agents: Iterable[str]) -> list[str]:
    if isinstance(agents, (str, bytes)):
        raise ValueError("agents must be a sequence of profile names, not a single string")
    names: list[str] = []
    for agent in agents:
        name = profiles.normalize_profile_name(agent)
        profiles.validate_profile_name(name)
        if name not in names:
            names.append(name)
    return sorted(names)


def create_project(
    conn: sqlite3.Connection, *, name: str, slug: Optional[str] = None, folders: Optional[Iterable[str]] = None,
    primary_path: Optional[str] = None, description: Optional[str] = None, icon: Optional[str] = None,
    color: Optional[str] = None, board_slug: Optional[str] = None, allow_duplicate_path: bool = False,
    agents: Optional[Iterable[str]] = None, profile: Optional[str] = None,
) -> str:
    """Create a project and return its id. ``folders`` are normalized to absolute paths; ``primary_path``
    is added to the folder set (if absent) and marked primary, else the first folder becomes primary.

    ``agents`` attaches the project to those profiles; omitted it attaches only the current one.
    """
    name = str(name or "").strip()
    if not name:
        raise ValueError("project name must not be empty")
    caller = _profile_name(profile)
    attached = [caller] if agents is None else _canonical_agent_names(agents)
    if not attached:
        raise ValueError("a project must be attached to at least one agent")
    if caller not in attached:
        raise ValueError(f"the creating agent '{caller}' must be one of the project's agents")
    slug_candidate = normalize_slug(slug) if slug else _slugify(name)
    pid = "p_" + secrets.token_hex(4)
    now = _now()
    folder_paths = list(dict.fromkeys(p for p in map(_normalize_path, folders or []) if p))
    primary = _normalize_path(primary_path) if primary_path else None
    if primary and primary not in folder_paths:
        folder_paths.insert(0, primary)
    if primary is None and folder_paths:
        primary = folder_paths[0]
    existing = None
    if primary and not allow_duplicate_path:
        for agent in attached:
            existing = find_by_primary_path(conn, primary, profile=agent)
            if existing is not None:
                break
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
        conn.executemany(
            "INSERT OR IGNORE INTO project_agents (project_id, profile, added_at) VALUES (?, ?, ?)",
            [(pid, agent, now) for agent in attached],
        )
    return pid


def list_projects(
    conn: sqlite3.Connection, *, include_archived: bool = False, profile: Optional[str] = None,
) -> list[Project]:
    """Projects *profile* is attached to, oldest first (the current profile when omitted)."""
    name = _profile_name(profile)
    sql = (
        "SELECT p.* FROM projects p WHERE EXISTS ("
        "SELECT 1 FROM project_agents pa WHERE pa.project_id = p.id AND pa.profile = ?)"
        + ("" if include_archived else " AND p.archived = 0")
        + " ORDER BY p.created_at ASC"
    )
    return [_load_project(conn, r) for r in conn.execute(sql, (name,)).fetchall()]


def _open_project_row(home: Path | str, project_id: str, columns: str):
    """Read-only project row for *project_id* as seen by *home*'s profile (shared store first,
    the pre-sharing per-profile file only when no shared store exists yet)."""
    root, name = shared_projects_root(home)
    shared = root / "projects.db"
    legacy = Path(home) / "projects.db"
    shared_file = shared.is_file()
    legacy_file = legacy.is_file()
    had_agents_table = False
    if shared_file:
        try:
            conn = sqlite3.connect(f"{shared.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error:
            conn = None
        if conn is not None:
            try:
                had_agents_table = _table_exists(conn, "project_agents")
                if had_agents_table or name == "default":
                    row = conn.execute(
                        f"SELECT {columns} FROM projects p JOIN project_agents pa "
                        "ON pa.project_id = p.id WHERE p.id = ? AND pa.profile = ?",
                        (project_id, name),
                    ).fetchone() if had_agents_table else conn.execute(
                        f"SELECT {columns} FROM projects WHERE id = ?", (project_id,),
                    ).fetchone()
                    migrated = had_agents_table and _get_meta(conn, f"migrated_profile:{name}") is not None
                    authoritative = row is not None or name == "default" or migrated or not legacy_file
                    if authoritative:
                        return row
            except sqlite3.Error:
                pass
            finally:
                conn.close()
    if legacy_file:
        try:
            conn = sqlite3.connect(f"{legacy.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error:
            return None
        try:
            return conn.execute(
                f"SELECT {columns} FROM projects WHERE id = ?", (project_id,),
            ).fetchone()
        except sqlite3.Error:
            return None
        finally:
            conn.close()
    return None


def is_active_project_id(home: Path | str, project_id: str) -> bool:
    """Return True iff *project_id* names an unarchived project *home*'s profile can see.

    Read-only: never creates a DB when absent, and returns False if missing or unreadable.
    Uses the host's shared store and requires the profile to be attached to the project.
    """
    if not isinstance(project_id, str) or not project_id.strip():
        return False
    row = _open_project_row(home, project_id, "archived")
    return row is not None and not bool(row[0])


def active_project_primary_path(home: Path | str, project_id: str) -> Optional[str]:
    """The primary folder of the unarchived project *project_id* when *home*'s profile can see it
    and that folder exists, else None. Read-only, like :func:`is_active_project_id`."""
    if not isinstance(project_id, str) or not project_id.strip():
        return None
    row = _open_project_row(home, project_id, "primary_path, archived")
    path = row[0] if row is not None and not bool(row[1]) else None
    return path if isinstance(path, str) and path and os.path.isdir(path) else None


def get_project(
    conn: sqlite3.Connection, id_or_slug: str, *, profile: Optional[str] = None,
) -> Optional[Project]:
    """Look up a project by id first, then by slug, among those *profile* is attached to."""
    name = _profile_name(profile)
    row = (
        conn.execute(
            "SELECT p.* FROM projects p WHERE p.id = ? AND EXISTS ("
            "SELECT 1 FROM project_agents pa WHERE pa.project_id = p.id AND pa.profile = ?)",
            (id_or_slug, name),
        ).fetchone()
        or conn.execute(
            "SELECT p.* FROM projects p WHERE p.slug = ? AND EXISTS ("
            "SELECT 1 FROM project_agents pa WHERE pa.project_id = p.id AND pa.profile = ?)",
            (str(id_or_slug).lower(), name),
        ).fetchone()
    )
    return None if row is None else _load_project(conn, row)


_PROFILE_PROJECT_COLUMNS = "p.id, p.slug, p.name, p.primary_path"


def _profile_project_rows(profile: str, where: str, params: tuple) -> list[sqlite3.Row]:
    """``projects`` rows (identity + primary path ONLY) agent ``profile`` can see.

    A board is shared by every agent, so the picker and a board's recorded owner may name a
    project outside the requesting profile. Reads the host's shared store (triggering the
    non-destructive legacy import for a named profile that still only has its per-profile file)
    and filters by attachment. A missing, invalid or unreadable store reads as no projects.
    """
    if not profiles.profile_exists(profile):
        return []
    home = profiles.get_profile_dir(profile)
    root, name = shared_projects_root(home)
    shared = root / "projects.db"
    legacy = home / "projects.db"
    if name != "default" and legacy.is_file() and profiles.profile_exists(name):
        try:
            with connect_closing(db_path=shared, profile=name):
                pass
        except (sqlite3.Error, OSError, ValueError):
            pass
    db_path = shared if shared.is_file() else legacy
    if not db_path.is_file():
        return []
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return []
    conn.row_factory = sqlite3.Row
    try:
        if _table_exists(conn, "project_agents"):
            return conn.execute(
                f"SELECT {_PROFILE_PROJECT_COLUMNS} FROM projects p WHERE {where} "
                "AND EXISTS (SELECT 1 FROM project_agents pa "
                "WHERE pa.project_id = p.id AND pa.profile = ?) ORDER BY p.created_at ASC",
                (*params, name),
            ).fetchall()
        if db_path == shared and name != "default":
            return []
        return conn.execute(
            f"SELECT {_PROFILE_PROJECT_COLUMNS} FROM projects p WHERE {where} ORDER BY p.created_at ASC",
            params,
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _profile_project(row: sqlite3.Row) -> Project:
    return Project(id=row["id"], slug=row["slug"], name=row["name"], created_at=0,
                   primary_path=row["primary_path"] or None)


def list_profile_projects(profile: str) -> list[Project]:
    """Live projects of agent ``profile`` (id, slug, name, primary path only)."""
    rows = _profile_project_rows(profile, "p.archived = 0", ())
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
    rows = (_profile_project_rows(profile, "p.archived = 0 AND p.id = ?", (ref,))
            or _profile_project_rows(profile, "p.archived = 0 AND p.slug = ?", (ref.lower(),)))
    return _profile_project(rows[0]) if rows else None


def update_project(
    conn: sqlite3.Connection, project_id: str, *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, board_slug: Optional[str] = None,
    profile: Optional[str] = None,
) -> bool:
    """Patch top-level project fields; only provided (non-None) fields change. ``icon``, ``color`` and
    ``board_slug`` take ``""`` to clear (store NULL) — ``None`` leaves the field untouched."""
    if get_project(conn, project_id, profile=profile) is None:
        return False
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


def remove_folder(
    conn: sqlite3.Connection, project_id: str, path: str, *, profile: Optional[str] = None,
) -> bool:
    """Remove a folder from a project. Repoints primary if it was primary."""
    if get_project(conn, project_id, profile=profile) is None:
        return False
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


def set_primary(
    conn: sqlite3.Connection, project_id: str, path: str, *, profile: Optional[str] = None,
) -> bool:
    if get_project(conn, project_id, profile=profile) is None:
        return False
    norm = _normalize_path(path)
    with write_txn(conn):
        if conn.execute("SELECT 1 FROM project_folders WHERE project_id = ? AND path = ?", (project_id, norm)).fetchone() is None:
            return False
        _set_primary_locked(conn, project_id, norm)
    return True


def archive_project(conn: sqlite3.Connection, project_id: str, *, profile: Optional[str] = None) -> bool:
    if get_project(conn, project_id, profile=profile) is None:
        return False
    return _execute_rowcount(conn, "UPDATE projects SET archived = 1 WHERE id = ?", (project_id,)) > 0


def restore_project(conn: sqlite3.Connection, project_id: str, *, profile: Optional[str] = None) -> bool:
    if get_project(conn, project_id, profile=profile) is None:
        return False
    return _execute_rowcount(conn, "UPDATE projects SET archived = 0 WHERE id = ?", (project_id,)) > 0


def delete_project(conn: sqlite3.Connection, project_id: str, *, profile: Optional[str] = None) -> bool:
    """Hard-delete a project and its folders/agent links (cascade). Clears a stale legacy
    ``active_id`` mirror so older readers never point at a vanished project."""
    if get_project(conn, project_id, profile=profile) is None:
        return False
    with write_txn(conn):
        cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        if cur.rowcount > 0 and _get_meta(conn, _ACTIVE_META_KEY) == project_id:
            conn.execute("DELETE FROM project_meta WHERE key = ?", (_ACTIVE_META_KEY,))
    return cur.rowcount > 0


def set_project_agents(
    conn: sqlite3.Connection, project_id: str, agents: Iterable[str], *, profile: Optional[str] = None,
) -> Project:
    """Attach *project_id* to exactly *agents* (canonical profile names, non-empty).

    Removing an agent also clears that profile's active pointer when it named this project, so
    an unshared project can never be "active" for a profile that cannot see it. Returns the
    refreshed project.
    """
    names = _canonical_agent_names(agents)
    if not names:
        raise ValueError("a project must be attached to at least one agent")
    if get_project(conn, project_id, profile=profile) is None:
        raise ValueError(f"no such project: {project_id}")
    now = _now()
    with write_txn(conn):
        existing = {r["profile"] for r in conn.execute(
            "SELECT profile FROM project_agents WHERE project_id = ?", (project_id,),
        ).fetchall()}
        added = sorted(set(names) - existing)
        removed = sorted(existing - set(names))
        if added:
            conn.executemany(
                "INSERT OR IGNORE INTO project_agents (project_id, profile, added_at) VALUES (?, ?, ?)",
                [(project_id, name, now) for name in added],
            )
        if removed:
            conn.executemany(
                "DELETE FROM project_agents WHERE project_id = ? AND profile = ?",
                [(project_id, name) for name in removed],
            )
            conn.executemany(
                "UPDATE project_active_by_profile SET project_id = NULL "
                "WHERE profile = ? AND project_id = ?",
                [(name, project_id) for name in removed],
            )
            if "default" in removed and _get_meta(conn, _ACTIVE_META_KEY) == project_id:
                conn.execute("DELETE FROM project_meta WHERE key = ?", (_ACTIVE_META_KEY,))
    return _load_project(conn, conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())


# --- Shared-store profile lifecycle (rename/delete) ---------------------------

def _read_agent_projects(source: Path, keep_ids: bool):
    """``(projects, active id)`` of *source*'s agent. For a copy to another host (*keep_ids*) the
    host's store is read through a private snapshot that the agent's own pre-shared-store file is
    imported into, exactly as opening the store would: every project the agent has, and nothing on
    this host written (no migration, backfill or journal change here)."""
    root, owner = shared_projects_root(source)
    shared = root / "projects.db"
    if not keep_ids:
        with connect_closing(shared, profile=owner) as src:
            return list_projects(src, include_archived=True, profile=owner), get_active_id(src, profile=owner)
    import tempfile

    from hermes_cli.backup import _snapshot_db

    def snapshot_of(db: Path, target: Path) -> None:  # ``hermes backup``'s deadline-bounded copy
        if not _snapshot_db(db, target):
            raise OSError(f"Could not take a consistent copy of {db}")

    legacy = source / "projects.db"
    with tempfile.TemporaryDirectory() as scratch:
        snapshot, legacy_copy = Path(scratch) / "projects.db", Path(scratch) / "legacy.db"
        if shared.is_file():
            snapshot_of(shared, snapshot)
        signature = _migration_signature(legacy) if owner != "default" and legacy.is_file() else None
        if signature:
            snapshot_of(legacy, legacy_copy)
        with connect_closing(snapshot, profile=owner, migrate=False) as conn:
            if signature:
                _import_legacy_profile(conn, legacy_copy, owner, signature)
            return list_projects(conn, include_archived=True, profile=owner), get_active_id(conn, profile=owner)


def clone_profile_projects(source: Path, staging: Path, *, keep_ids: bool = False) -> None:
    """Stage independent project copies, not a snapshot of the entire host catalog: the projects of
    *source*'s agent, as a per-profile ``projects.db`` the receiving host imports on first use. New
    ids for a clone on this host. *keep_ids* for a copy to another host, where the agent's chats
    still name its projects by id (a project id names one project on every host, so a repeat copy
    joins the project the first one brought); this host's store is left as it is."""
    root, _owner = shared_projects_root(source)
    if not (root / "projects.db").exists() and not (source / "projects.db").exists():
        return
    projects, active = _read_agent_projects(source, keep_ids)
    if not projects:
        return
    with connect_closing(staging / "projects.db", migrate=False) as dst, write_txn(dst):
        for project in projects:
            pid = project.id if keep_ids else "p_" + secrets.token_hex(4)
            dst.execute(
                "INSERT INTO projects (id, slug, name, description, icon, color, board_slug, "
                "primary_path, created_at, archived) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (pid, project.slug, project.name, project.description, project.icon, project.color,
                 project.board_slug, project.primary_path, project.created_at, project.archived),
            )
            dst.executemany(
                "INSERT INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (?, ?, ?, ?, ?)",
                [(pid, f.path, f.label, f.is_primary, f.added_at) for f in project.folders],
            )
            if project.id == active:
                _upsert_meta_locked(dst, _ACTIVE_META_KEY, pid)

def detach_profile(profile: str) -> int:
    """Forget *profile* in the host's shared project store; return how many projects it orphaned.

    Projects still attached to another profile are kept untouched (only the membership row is
    removed). Projects left with no agent at all are deleted. The legacy per-profile ``projects.db``
    is not this function's concern and is never touched here.
    """
    name = profiles.normalize_profile_name(profile)
    if name == "default":
        return 0
    home = profiles.get_profile_dir(name)
    root, _ = shared_projects_root(home)
    db_path = root / "projects.db"
    if not db_path.is_file():
        return 0
    with connect_closing(db_path=db_path, profile=name, migrate=False) as conn:
        with write_txn(conn):
            conn.execute("DELETE FROM profile_repos WHERE profile = ?", (name,))
            conn.execute("DELETE FROM project_meta WHERE key = ?", (_policy_slot(name),))
            conn.execute("DELETE FROM project_agents WHERE profile = ?", (name,))
            orphaned = [row["id"] for row in conn.execute(
                "SELECT p.id FROM projects p WHERE NOT EXISTS "
                "(SELECT 1 FROM project_agents pa WHERE pa.project_id = p.id)",
            ).fetchall()]
            if orphaned:
                conn.executemany("DELETE FROM projects WHERE id = ?", [(pid,) for pid in orphaned])
            conn.execute("DELETE FROM project_active_by_profile WHERE profile = ?", (name,))
            conn.execute("DELETE FROM project_meta WHERE key = ?", (f"migrated_profile:{name}",))
            active = _get_meta(conn, _ACTIVE_META_KEY)
            if active and conn.execute("SELECT 1 FROM projects WHERE id = ?", (active,)).fetchone() is None:
                conn.execute("DELETE FROM project_meta WHERE key = ?", (_ACTIVE_META_KEY,))
    return len(orphaned)


def rename_profile_agents(old_profile: str, new_profile: str) -> None:
    """Move *old_profile*'s project attachments and active pointer to *new_profile*."""
    old = profiles.normalize_profile_name(old_profile)
    new = profiles.normalize_profile_name(new_profile)
    if old == "default" or new == "default" or old == new:
        return
    home = profiles.get_profile_dir(new)
    root, _ = shared_projects_root(home)
    db_path = root / "projects.db"
    if not db_path.is_file():
        return
    with connect_closing(db_path=db_path, profile=new, migrate=False) as conn:
        with write_txn(conn):
            conn.execute(
                "INSERT OR IGNORE INTO project_agents (project_id, profile, added_at) "
                "SELECT project_id, ?, added_at FROM project_agents WHERE profile = ?",
                (new, old),
            )
            conn.execute("DELETE FROM project_agents WHERE profile = ?", (old,))
            conn.execute(
                "INSERT OR IGNORE INTO project_active_by_profile (profile, project_id) "
                "SELECT ?, project_id FROM project_active_by_profile WHERE profile = ?",
                (new, old),
            )
            conn.execute("DELETE FROM project_active_by_profile WHERE profile = ?", (old,))
            conn.execute("UPDATE OR REPLACE profile_repos SET profile = ? WHERE profile = ?", (new, old))
            conn.execute(
                "UPDATE OR REPLACE project_meta SET key = ? WHERE key = ?",
                (_policy_slot(new), _policy_slot(old)),
            )
            marker = _get_meta(conn, f"migrated_profile:{old}")
            if marker and _get_meta(conn, f"migrated_profile:{new}") is None:
                _upsert_meta_locked(conn, f"migrated_profile:{new}", marker)
            conn.execute("DELETE FROM project_meta WHERE key = ?", (f"migrated_profile:{old}",))


def try_detach_profile(profile: str) -> bool:
    """Best-effort :func:`detach_profile` for the delete workflow (False on a failed cleanup)."""
    try:
        detach_profile(profile)
    except (sqlite3.Error, OSError, ValueError):
        return False
    return True


def try_rename_profile_agents(old_profile: str, new_profile: str) -> bool:
    """Best-effort :func:`rename_profile_agents` for the rename workflow."""
    try:
        rename_profile_agents(old_profile, new_profile)
    except (sqlite3.Error, OSError, ValueError):
        return False
    return True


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


def set_active(conn: sqlite3.Connection, project_id: Optional[str], *, profile: Optional[str] = None) -> None:
    """Set (or clear, when ``None``) *profile*'s active project pointer.

    ``default`` is mirrored into ``project_meta.active_id`` so older readers and pre-sharing
    databases keep resolving the same active project.
    """
    name = _profile_name(profile)
    if project_id is not None and get_project(conn, project_id, profile=name) is None:
        raise ValueError(f"no such project: {project_id}")
    with write_txn(conn):
        if project_id is None:
            conn.execute("DELETE FROM project_active_by_profile WHERE profile = ?", (name,))
        else:
            conn.execute(
                "INSERT INTO project_active_by_profile (profile, project_id) VALUES (?, ?) "
                "ON CONFLICT(profile) DO UPDATE SET project_id = excluded.project_id",
                (name, project_id),
            )
        if name == "default":
            if project_id is None:
                conn.execute("DELETE FROM project_meta WHERE key = ?", (_ACTIVE_META_KEY,))
            else:
                _upsert_meta_locked(conn, _ACTIVE_META_KEY, project_id)


def get_active_id(conn: sqlite3.Connection, *, profile: Optional[str] = None) -> Optional[str]:
    """*profile*'s active project id; the legacy ``project_meta`` pointer answers for ``default``
    when no per-profile row exists yet (a DB written before sharing, read before its backfill)."""
    name = _profile_name(profile)
    row = conn.execute(
        "SELECT project_id FROM project_active_by_profile WHERE profile = ?", (name,),
    ).fetchone()
    if row is not None:
        return row["project_id"]
    return _get_meta(conn, _ACTIVE_META_KEY) if name == "default" else None


def _policy_slot(profile: str) -> str:
    return _DISCOVERY_POLICY_META_KEY if profile == "default" else f"repo_discovery_policy:{profile}"


def get_discovery_policy_key(conn: sqlite3.Connection) -> Optional[str]:
    return _get_meta(conn, _policy_slot(current_profile()))


def _clear_repos_locked(conn: sqlite3.Connection, clear: bool, policy_key: Optional[str]) -> None:
    """Optionally wipe the scan cache, then record the policy key when given (caller holds a write txn)."""
    if clear:
        conn.execute("DELETE FROM profile_repos WHERE profile = ?", (current_profile(),))
    if policy_key is not None:
        _upsert_meta_locked(conn, _policy_slot(current_profile()), policy_key)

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
            _clear_repos_locked(conn, True, None)
        if rows:
            conn.executemany(
                "INSERT INTO profile_repos (profile, root, label, last_seen) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(profile, root) DO UPDATE SET label = excluded.label, last_seen = excluded.last_seen",
                [(current_profile(), *row) for row in rows],
            )
        _clear_repos_locked(conn, False, policy_key)
    return len(rows)


def list_discovered_repos(conn: sqlite3.Connection) -> list[dict]:
    """All cached discovered repo roots, most-recently-seen first."""
    return [dict(r) for r in conn.execute(
        "SELECT root, label, last_seen FROM profile_repos WHERE profile = ? ORDER BY last_seen DESC",
        (current_profile(),),
    )]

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


def project_for_path(
    conn: sqlite3.Connection, path: str, *, include_archived: bool = False, profile: Optional[str] = None,
) -> Optional[Project]:
    """Return the project owning ``path`` that *profile* can see: a folder owns it when equal or an
    ancestor, and the longest folder wins so nested projects resolve to the innermost one. A linked
    git worktree outside every folder resolves as the same path inside its main clone, so a project
    keeps its chats across ``git worktree add``/``remove`` wherever the worktree lives."""
    if not str(path or "").strip():
        return None
    name = _profile_name(profile)
    rows = conn.execute(
        "SELECT pf.project_id AS pid, pf.path AS folder, p.archived FROM project_folders pf "
        "JOIN projects p ON p.id = pf.project_id "
        "WHERE EXISTS (SELECT 1 FROM project_agents pa "
        "WHERE pa.project_id = pf.project_id AND pa.profile = ?)",
        (name,),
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
    return get_project(conn, pid, profile=profile) if pid else None


def branch_name_for(project: Project, task_id: str, *, title: str = "") -> str:
    """Deterministic ``<project-slug>/<task-id>[-<title-slug>]`` branch name for a project-linked kanban
    task (stable and human-meaningful, replacing the random ``wt/<task-id>`` fallback)."""
    base = f"{project.slug or _slugify(project.name)}/{task_id}"
    tslug = _BRANCH_SAFE_RE.sub("-", str(title).strip().lower()).strip("-")[:40].strip("-") if title else ""
    return f"{base}-{tslug}" if tslug else base


# --- Project sources (approved files and saved replies) ----------------------

SOURCE_KIND_FILE = "file"
SOURCE_KIND_REPLY = "reply"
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
            "origin_message_id", "origin_folder")}
        if self.kind == SOURCE_KIND_FILE:
            d.update(self.file_status())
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
            "added_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, project_id, kind, _unique_label(conn, project_id, label), cols.get("path"), cols.get("body"),
             cols.get("origin_session_id"), cols.get("origin_message_id"), now, now),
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
        meta = f"{project.name} · {src.kind}" + ("" if status["available"] else " · missing")
        out.append((src.label, meta))
    return out


def detach_source(conn: sqlite3.Connection, project_id: str, source_id: str) -> bool:
    """Remove a source from the project. The file it names is never touched."""
    src = get_source(conn, project_id, source_id)
    if src is None:
        return False
    return _execute_rowcount(conn, "DELETE FROM project_sources WHERE id = ? AND project_id = ?", (src.id, project_id)) > 0
