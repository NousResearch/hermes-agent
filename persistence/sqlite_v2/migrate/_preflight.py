"""Phase P0 of the migration (and the shared guards of a rollback): the provider and stamp checks, the legacy schema
version, the declared-schema probe, the disk headroom, the holder scans and the quiet-WAL check.

Every check here only reads the live store, on ``mode=ro`` ``query_only`` connections: no legacy holder opens it, so
main's open-time upkeep never runs on it. ``normalise`` runs that upkeep on the migration's private copy only. A
refusal raises ``MigrationRefused`` before anything of the migration is written.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Iterable

from sqlite_support import WalUnsupportedError

from .. import _ddl
from ._layout import V2_FILES
from .errors import MigrationRefused

__all__ = [
    "COPY_HEADROOM", "HEADROOM", "SWITCH_HEADROOM", "application_id", "backfill_unfinished", "check_disk",
    "check_holders", "check_provider", "check_v2_holders", "connect_ro", "drift", "finish_uid_backfill", "header",
    "identity", "is_v2", "legacy_row_counts", "legacy_store", "normalise", "outdated", "parent_gone", "require_quiet_wal",
    "v2_admin",
    "v2_current", "v2_files",
    "v2_row_counts", "v2_store", "wal_empty", "wal_usable",
]

# backup 1.0 + sqlite-v2 files 0.45 + work.db 0.1, as multiples of the source; the switch keeps the legacy inode alive in legacy/.
HEADROOM = 1.55
# A source older than this Hermes's schema, lacking a declared table or column, or holding a session whose parent is
# gone also needs its private normalised copy.
COPY_HEADROOM = 1.0
SWITCH_HEADROOM = 1.05
_SQLITE_MAGIC = b"SQLite format 3\x00"


def header(path: Path) -> bytes:
    """The first 100 bytes of a SQLite file (b"" when shorter or absent)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(100)
    except FileNotFoundError:
        return b""
    return head if len(head) == 100 else b""


def application_id(path: Path) -> int | None:
    """The header's application_id (bytes 68 to 71), None when the file is not a SQLite database."""
    head = header(path)
    if not head.startswith(_SQLITE_MAGIC):
        return None
    return int.from_bytes(head[68:72], "big")


def connect_ro(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    """A ``mode=ro`` ``query_only`` connection: it never creates, writes or checkpoints ``path``. ``immutable`` is for
    the migration's own files, which nothing else opens (no -wal or -shm is created beside them)."""
    suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}{suffix}", uri=True, isolation_level=None)
    conn.execute("PRAGMA query_only = 1")
    return conn


def _wal_size(path: Path) -> int:
    try:
        return Path(f"{os.path.realpath(path)}-wal").stat().st_size  # beside a linked store's target
    except FileNotFoundError:
        return 0


def identity(path: Path) -> dict[str, Any]:
    """The source fingerprint the backup and the switch recheck: device, inode, size, mtime_ns, the header change
    counter and the WAL's size (a WAL-mode commit lands in the WAL before any checkpoint touches the file)."""
    st = path.stat()
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "change_counter": header(path)[24:28].hex(), "wal_size": _wal_size(path)}


def check_provider(home: Path, provider_of: Callable[[Path], str], expected: str) -> None:
    """Refuse unless the home's configured ``persistence.provider`` is ``expected``."""
    configured = provider_of(home)
    if configured != expected:
        raise MigrationRefused("wrong_provider", (
            f"the configured persistence.provider for {home} is {configured!r}; this needs {expected!r}"))


def legacy_store(state_db: Path) -> int:
    """Refuse unless ``state_db`` is a legacy store at the schema this Hermes writes; returns its schema version."""
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION

    if not state_db.exists():
        raise MigrationRefused("no_store", f"there is no session store at {state_db}")
    app_id = application_id(state_db)
    if app_id is None:
        raise MigrationRefused("not_legacy", f"{state_db} is not a SQLite database")
    # A legacy file's application_id is its random generation stamp (0 before the first writer open).
    if app_id == _ddl.STAMPS["state.db"].application_id:
        v2_current(state_db)
        raise MigrationRefused("not_legacy", f"{state_db} is already a migrated (sqlite-v2) store")
    with closing(connect_ro(state_db)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "schema_version" not in tables or "sessions" not in tables:
            raise MigrationRefused("not_legacy", f"{state_db} is not a Hermes legacy store (no schema_version table)")
        try:
            version = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
        except sqlite3.DatabaseError as exc:
            raise MigrationRefused("schema", f"{state_db} has no readable schema_version ({exc})") from exc
    if not isinstance(version, int) or version > SCHEMA_VERSION:
        raise MigrationRefused("schema", (
            f"{state_db} is at schema version {version}; this Hermes reads legacy stores up to version "
            f"{SCHEMA_VERSION}. Migrate it with the Hermes that wrote it"))
    return int(version)


def wal_usable(home: Path) -> None:
    """Refuse where the current store would keep a new file out of WAL (the configuration, the folder or this SQLite):
    a sqlite-v2 store has no other journal mode, so creating its files would be refused after the backup was made."""
    # ``_ddl`` gains the check with step 1's fix; without it the creation of the files decides, as before.
    refuse = getattr(_ddl, "refuse_unsafe_wal", None)
    try:
        if refuse is not None:
            refuse(home / V2_FILES[0])
    except WalUnsupportedError as exc:
        raise MigrationRefused("wal", f"{exc}. Nothing was changed; this profile stays on its current store") from exc


def outdated(state_db: Path, *, immutable: bool = False) -> str | None:
    """``"schema version N"`` when ``state_db`` is a legacy store older than the schema this Hermes writes (its private
    copy is brought up to date by ``normalise``), else None."""
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION

    with closing(connect_ro(state_db, immutable=immutable)) as conn:
        version = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    return f"schema version {version}" if isinstance(version, int) and version < SCHEMA_VERSION else None


def is_v2(path: Path) -> bool:
    """Whether ``path`` carries the sqlite-v2 ``state.db`` stamp. A young sqlite-v2 file can hold its stamp only in its WAL (the
    provider's connections do not checkpoint on close), so a header without it is asked through SQLite."""
    stamp = _ddl.STAMPS["state.db"].application_id
    if application_id(path) == stamp:
        return True
    if not path.exists() or application_id(path) is None:
        return False
    try:
        with closing(connect_ro(path)) as conn:
            return conn.execute("PRAGMA application_id").fetchone()[0] == stamp
    except sqlite3.DatabaseError:
        return False


def v2_current(state_db: Path, *, also: str = "") -> None:
    """Refuse a sqlite-v2 ``state_db`` stamped at a schema version other than this Hermes's (no upgrade ladder exists
    between sqlite-v2 versions); an unreadable stamp is refused the same way. ``also`` adds a second way out."""
    try:
        with closing(connect_ro(state_db)) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError:
        version = None
    if version != _ddl.SCHEMA_VERSION:
        raise MigrationRefused("schema", _ddl.version_refusal(state_db.name, version) + also)


def v2_files_current(paths: dict[str, Path], *, also: str = "") -> None:
    """Refuse unless every present sqlite-v2 file in ``paths`` (its name to where it is now) carries its own kind's
    stamp at this Hermes's schema version: the three files are opened together, so one sibling at another version
    makes the store unopenable. The header is read first (the migration's files hold their stamp there); a file whose
    header lacks the stamp is asked through SQLite, as its stamp may still sit in its WAL."""
    for name, path in sorted(paths.items()):
        if not path.exists():
            continue
        stamp = _ddl.STAMPS[name]
        head = header(path)
        if application_id(path) == stamp.application_id:
            app, version = stamp.application_id, int.from_bytes(head[60:64], "big")
        else:
            try:
                with closing(connect_ro(path)) as conn:
                    app = conn.execute("PRAGMA application_id").fetchone()[0]
                    version = conn.execute("PRAGMA user_version").fetchone()[0]
            except sqlite3.DatabaseError:
                app = version = None
        if app != stamp.application_id:
            raise MigrationRefused("schema", (
                f"{_ddl.version_refusal(path.name, None)} (it does not carry the sqlite-v2 {name} stamp: "
                f"{path})" + also))
        if version != stamp.user_version:
            raise MigrationRefused("schema", f"{_ddl.version_refusal(path.name, version)} ({path})" + also)


def v2_store(home: Path) -> None:
    """Refuse unless the home holds a sqlite-v2 store (its state.db carries the sqlite-v2 stamp)."""
    state_db = home / "state.db"
    if not state_db.exists():
        raise MigrationRefused("no_store", f"there is no session store at {state_db}")
    if not is_v2(state_db):
        raise MigrationRefused("not_v2", f"{state_db} is not a sqlite-v2 store")


def v2_admin(state_db: Path):
    """The sqlite-v2 admin door on ``state_db`` and the two files beside it."""
    import persistence_assembly

    return persistence_assembly.open_store_admin(state_db, provider="sqlite-v2")


def check_v2_holders(state_db: Path, *, command: str = "migrate-store") -> None:
    """Refuse when another process holds any file of the sqlite-v2 store at ``state_db`` (the admin door's scan)."""
    if (refusal := v2_admin(state_db).held_refusal(command=command, force_hint=None)):
        raise MigrationRefused("held", refusal)


def _counts(path: Path, sql: str) -> dict[str, int]:
    if not Path(path).is_file():
        return {"sessions": 0, "messages": 0}
    try:
        with closing(connect_ro(path)) as conn:
            sessions, messages = conn.execute(sql).fetchone()
    except sqlite3.Error:
        return {"sessions": 0, "messages": 0}
    return {"sessions": int(sessions), "messages": int(messages)}


def v2_row_counts(state_db: Path) -> dict[str, int]:
    """The sqlite-v2 store's sessions and messages as M1 counts them against the legacy store it came from: one session
    per legacy session, one message per stored row the provider presents (row entries and prune twins); 0 when
    unreadable."""
    return _counts(state_db, "SELECT (SELECT COUNT(*) FROM sessions),"
                             " (SELECT COUNT(*) FROM messages WHERE kind IN ('message', 'observation', 'compaction')"
                             " OR (kind = 'edit' AND edit_op = 'prune_rewrite'))")


def legacy_row_counts(state_db: Path) -> dict[str, int]:
    """A legacy store's sessions and the messages of those sessions, as M1 counts them (orphan rows are not
    carried); 0 when unreadable."""
    return _counts(state_db, "SELECT (SELECT COUNT(*) FROM sessions),"
                             " (SELECT COUNT(*) FROM messages WHERE session_id IN (SELECT id FROM sessions))")


def check_disk(home: Path, source_bytes: int, factor: float = HEADROOM) -> None:
    """Refuse unless the home's filesystem has ``factor`` times the source free."""
    free = shutil.disk_usage(home).free
    need = int(source_bytes * factor)
    if free < need:
        raise MigrationRefused("disk", (
            f"not enough free disk in {home}: {free / 2**20:,.0f} MB free, about {need / 2**20:,.0f} MB needed "
            f"({factor:g} x the {source_bytes / 2**20:,.1f} MB store). Free up space, then re-run"))


def check_holders(paths: Iterable[Path], *, command: str = "migrate-store") -> None:
    """Refuse when another process holds any of ``paths`` (the fail-closed legacy holder scan, per file)."""
    from persistence.sqlite._state.holders import held_store_refusal

    for path in paths:
        if path.exists() and (refusal := held_store_refusal(path, command=command, force_hint=None)):
            raise MigrationRefused("held", refusal)


def drift(state_db: Path, *, immutable: bool = False) -> str | None:
    """The read error naming a declared table or column ``state_db`` lacks (main's reader probe), or None."""
    from persistence.sqlite._schema import declared_schema_drift

    with closing(connect_ro(state_db, immutable=immutable)) as conn:
        return declared_schema_drift(conn)


def normalise(home: Path) -> None:
    """One legacy writer open and close of ``home/state.db``: main's open-time schema additions and upkeep, then its
    message-uid backfill run to the end and each link to a session that is gone cleared, as main clears it when it
    deletes a parent or recovers a store. Only ever run on the migration's private copy (``Layout.source_copy``), never
    on the live store."""
    import persistence_assembly

    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True):
        pass
    persistence_assembly.close_all_stores()
    finish_uid_backfill(home / "state.db")
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as conn:
        conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE {_PARENT_GONE}")


# A session whose parent row is gone, the link still set (an older release left it). Main hides one without a branch or
# reset marker; sqlite-v2 cannot store the link, so the session is shown, as main shows one whose parent it deletes.
_PARENT_GONE = ("parent_session_id IS NOT NULL AND NOT EXISTS"
                " (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id)")


def parent_gone(state_db: Path, *, immutable: bool = False) -> bool:
    """Whether a session of ``state_db`` names a parent the store no longer holds."""
    with closing(connect_ro(state_db, immutable=immutable)) as conn:
        return conn.execute(f"SELECT 1 FROM sessions WHERE {_PARENT_GONE} LIMIT 1").fetchone() is not None


def backfill_unfinished(state_db: Path, *, immutable: bool = False) -> bool:
    """Whether main's message-uid backfill has not finished on ``state_db``: no done marker and a row without uid."""
    with closing(connect_ro(state_db, immutable=immutable)) as conn:
        if conn.execute("SELECT 1 FROM state_meta WHERE key = 'message_uid_backfill'").fetchone() is not None:
            return False
        return conn.execute("SELECT 1 FROM messages WHERE message_uid IS NULL LIMIT 1").fetchone() is not None


class _InlineMeta:
    """The one holder call main's backfill makes, inline on the caller's cursor."""

    @staticmethod
    def set_meta(key: str, value: str, *, cursor: sqlite3.Cursor) -> None:
        cursor.execute("INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET"
                       " value = excluded.value", (key, value))


def finish_uid_backfill(state_db: Path) -> None:
    """Run main's message-uid backfill on ``state_db`` until its done marker is written: the bounded slices main's
    later opens would run, back to back, so every row holds the uid main would mint for it."""
    from persistence.sqlite import _schema

    with closing(sqlite3.connect(str(state_db), isolation_level=None)) as conn:
        cursor = conn.cursor()
        while _schema._meta_row(cursor, _schema._MESSAGE_UID_BACKFILL_DONE) is None:
            _schema._advance_message_uid_backfill(_InlineMeta(), cursor)  # ty: ignore[invalid-argument-type]  # set_meta only


def wal_empty(path: Path) -> bool:
    wal = Path(f"{os.path.realpath(path)}-wal")  # SQLite keeps it beside a linked store's target
    return not wal.exists() or wal.stat().st_size == 0


def require_quiet_wal(path: Path) -> None:
    """Refuse unless ``path``'s WAL is absent or empty: frames in it are writes no checkpoint has folded in, and
    the migration never checkpoints the live store itself."""
    if not wal_empty(path):
        raise MigrationRefused("held", (
            f"{path}-wal holds writes not yet checkpointed into the store. Stop every Hermes process using this "
            "profile, then re-run; a WAL left by a killed process is folded in by the next Hermes that writes the "
            "store"))


def v2_files(home: Path) -> list[Path]:
    return [home / name for name in V2_FILES]
