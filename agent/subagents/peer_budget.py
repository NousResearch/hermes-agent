"""Durable peer-wake budget: at most N admitted peer wakes per (profile, owner session, target subagent).

The in-memory counter a peer wake used to keep lived on the owner AIAgent object, so a rebuilt owner (route change,
``/model``, credential refresh, gateway restart) started from zero. This budget lives in the owner's PROFILE, keyed by
the owner's durable session id and the target subagent id, so it survives owner reconstruction and process restarts.

Two-phase, so a wake the owner's continue REFUSES is never charged:

- ``reserve(owner, target_sid, limit)`` atomically holds one slot when ``used + live holds < limit`` and returns a
  :class:`Reservation`, else ``None`` (nothing is written for a refusal);
- ``finish(handle, admitted=...)`` releases the hold and, only when the wake was actually admitted, charges it.

Both run as one ``BEGIN IMMEDIATE`` transaction on a small SQLite file in the profile directory, so concurrent
reservers (threads or processes of the same profile) can never overshoot the limit. A hold carries a lease: a
reserver that dies between ``reserve`` and ``finish`` stops counting once the lease lapses, instead of pinning the
budget forever. ``finish`` is idempotent (the hold row is the settle token); finishing an admitted wake whose lease
already lapsed still charges it (the wake happened), which is the only way ``used`` can exceed ``limit``.

Nothing is opened at import or for ``limit <= 0``: the file is touched only when a peer wake asks for budget.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

DB_NAME = "peer_wake_budget.sqlite"
LEASE_SECONDS = 900.0  # a hold outliving this is a dead reserver's: it stops counting against the limit
_BUSY_TIMEOUT_S = 10.0
_HOLD_RETENTION_S = 86400.0  # a lapsed hold is forgotten (no longer settleable) a day after its lease ended

_SCHEMA = """
CREATE TABLE IF NOT EXISTS peer_wake_budget (
    owner_session TEXT NOT NULL,
    target_sid    TEXT NOT NULL,
    used          INTEGER NOT NULL DEFAULT 0,
    updated_at    REAL NOT NULL,
    PRIMARY KEY (owner_session, target_sid)
);
CREATE TABLE IF NOT EXISTS peer_wake_holds (
    handle        TEXT PRIMARY KEY,
    owner_session TEXT NOT NULL,
    target_sid    TEXT NOT NULL,
    expires_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS peer_wake_holds_key ON peer_wake_holds (owner_session, target_sid);
"""


@dataclass(frozen=True)
class Reservation:
    """One held budget slot; pass it to :func:`finish` exactly once (later calls are no-ops)."""

    handle: str
    owner_session: str
    target_sid: str
    db_path: Path


def _owner_session(owner: Any) -> Optional[str]:
    """Share charges across compression successors, not separate forks or delegate children."""
    from agent.runtime_session_store import is_worker_process
    if is_worker_process():  # compute-only workers cannot write an owner ledger
        return None
    sid = owner if isinstance(owner, str) else getattr(owner, "session_id", None)
    if not isinstance(sid, str) or not sid.strip():
        return None
    store = getattr(owner, "persistence", None)
    db = getattr(owner, "_session_db", None)
    lookup = getattr(getattr(store, "lineage", None), "lineage", None) or getattr(db, "get_compression_lineage", None)
    if callable(lookup):
        try:
            chain = lookup(sid)
        except Exception:  # health: allow BLE001 -- no fresh budget when the owner lineage cannot be checked
            logger.warning("Peer wake owner lineage unavailable", exc_info=True)
            return None
        if isinstance(chain, (list, tuple)) and chain and isinstance(chain[0], str):
            return chain[0]
    return sid.strip()


def _profile_dir(owner: Any) -> Path:
    """The profile whose store the owner writes: its storage handle's scope, its ``state.db`` folder, else this
    process's profile (the same resolution order the resumable-subagent ledger uses)."""
    from persistence_assembly import Persistence, profile_scope
    db = getattr(owner, "_session_db", None)
    if isinstance(db, Persistence):
        return Path(db.scope.profile_dir)
    path = getattr(db, "db_path", None)
    if isinstance(path, (str, Path)):
        return Path(path).parent
    return Path(profile_scope().profile_dir)


def db_path_for(owner: Any) -> Path:
    return _profile_dir(owner) / DB_NAME


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=_BUSY_TIMEOUT_S, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


def _live_holds(conn: sqlite3.Connection, owner_session: str, target_sid: str, now: float) -> int:
    """Unlapsed holds of the key. Lapsed ones stop counting but stay settleable until ``_HOLD_RETENTION_S``."""
    conn.execute("DELETE FROM peer_wake_holds WHERE expires_at <= ?", (now - _HOLD_RETENTION_S,))
    return conn.execute("SELECT COUNT(*) FROM peer_wake_holds WHERE owner_session = ? AND target_sid = ?"
                        " AND expires_at > ?", (owner_session, target_sid, now)).fetchone()[0]


def _used(conn: sqlite3.Connection, owner_session: str, target_sid: str) -> int:
    row = conn.execute("SELECT used FROM peer_wake_budget WHERE owner_session = ? AND target_sid = ?",
                       (owner_session, target_sid)).fetchone()
    return int(row[0]) if row else 0


def reserve(owner: str | Any, target_sid: str, limit: int, *,
            lease_seconds: float = LEASE_SECONDS) -> Optional[Reservation]:
    """Hold one peer-wake slot for (*owner*'s session, *target_sid*) when fewer than *limit* are used or held.

    *owner* is the owner agent (keyed by its ``session_id`` in its own profile) or a session id string (keyed in
    the current profile). ``None``: the budget is spent, *limit* is not positive, the owner has no durable session
    id, or the store could not be written; a ``None`` never writes or charges anything."""
    owner_session, target_sid = _owner_session(owner), (target_sid or "").strip()
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0 or not owner_session or not target_sid:
        return None
    path = db_path_for(owner)
    handle = "pwb_" + uuid.uuid4().hex
    try:
        conn = _connect(path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                if _used(conn, owner_session, target_sid) + _live_holds(conn, owner_session, target_sid, now) >= limit:
                    conn.execute("COMMIT")  # keeps the retention sweep; no charge, no hold
                    return None
                conn.execute("INSERT INTO peer_wake_holds (handle, owner_session, target_sid, expires_at) "
                             "VALUES (?, ?, ?, ?)", (handle, owner_session, target_sid, now + lease_seconds))
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        logger.warning("peer wake budget reserve failed (%s)", path, exc_info=True)
        return None
    return Reservation(handle=handle, owner_session=owner_session, target_sid=target_sid, db_path=path)


def finish(handle: Reservation, *, admitted: bool) -> bool:
    """Release *handle*'s hold; charge one wake only when *admitted*. True when this call settled the handle
    (False: already finished, or the store could not be written)."""
    if not isinstance(handle, Reservation):
        return False
    try:
        conn = _connect(handle.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                # The hold row is the settle token: a second finish finds none and changes nothing. A lapsed but
                # retained hold still settles, so an admitted wake is charged even after its lease ended.
                if conn.execute("DELETE FROM peer_wake_holds WHERE handle = ?", (handle.handle,)).rowcount == 0:
                    conn.execute("COMMIT")
                    return False
                if admitted:
                    conn.execute(
                        "INSERT INTO peer_wake_budget (owner_session, target_sid, used, updated_at) VALUES (?, ?, 1, ?)"
                        " ON CONFLICT(owner_session, target_sid) DO UPDATE SET used = used + 1,"
                        " updated_at = excluded.updated_at",
                        (handle.owner_session, handle.target_sid, time.time()))
                conn.execute("COMMIT")
                return True
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        logger.warning("peer wake budget finish failed (%s)", handle.db_path, exc_info=True)
        return False


def used(owner: str | Any, target_sid: str) -> int:
    """Admitted peer wakes charged so far for (*owner*'s session, *target_sid*); 0 when none or no store yet."""
    owner_session = _owner_session(owner)
    path = db_path_for(owner)
    if not owner_session or not path.exists():
        return 0
    try:
        conn = _connect(path)
        try:
            return _used(conn, owner_session, (target_sid or "").strip())
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return 0
