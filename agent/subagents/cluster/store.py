"""Device-bound grants. Only the pairing API ever sees pending private keys."""
from __future__ import annotations

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import time

from hermes_constants import get_hermes_home


def database() -> Path:
    return get_hermes_home() / "linked-devices" / "grants.db"


@contextmanager
def grants(*, create: bool = False):
    path = database()
    if create:
        # A deleted profile must not be recreated by a late Settings request.
        path.parent.mkdir(mode=0o700, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=1)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        if create:
            db.execute("""CREATE TABLE IF NOT EXISTS grants (
                peer TEXT PRIMARY KEY, name TEXT, project TEXT, root TEXT, terminal INTEGER, url TEXT,
                code TEXT UNIQUE, expires INTEGER, linked INTEGER, material BLOB NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, direction TEXT NOT NULL, status TEXT NOT NULL, name TEXT, peer TEXT,
                project TEXT, root TEXT, revision TEXT, terminal INTEGER, expires INTEGER,
                connection_id TEXT, fingerprint TEXT, proof TEXT, code TEXT, material BLOB)""")
        now = int(time.time())
        db.execute("DELETE FROM grants WHERE linked=0 AND expires<=?", (now,))
        if _has_requests(db):
            db.execute("DELETE FROM requests WHERE direction='incoming' AND status='pending' AND expires<=?", (now,))
            db.execute("""UPDATE requests SET status='expired', material=NULL, proof='' WHERE direction='outgoing'
                          AND status='pending' AND expires<=?""", (now,))
        yield db


def _has_requests(db: sqlite3.Connection) -> bool:
    # Existing code-based pairs have no requests table. Never migrate on a read-only worker.
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='requests'").fetchone() is not None


def compatible_grant(db, name, peer, project, root, terminal, *, direction=None, request_id=""):
    """Cluster policy exposes one set of capabilities per direction, never their union."""
    rows = db.execute("SELECT name,project,root,terminal,peer FROM grants").fetchall()
    if _has_requests(db):
        rows.extend(db.execute("""SELECT name,project,root,terminal,peer FROM requests
            WHERE (direction=? OR ? IS NULL) AND id!=? AND (status='linked' OR
            (status='pending' AND direction='outgoing'))""", (direction, direction, request_id)))
    if len(rows) >= 16 or any(row["peer"] == peer or tuple(row[:4]) != (name, project, root, terminal)
                              for row in rows):
        raise ValueError("conflict")


def links(*, incoming: bool = False) -> list[sqlite3.Row]:
    path = database()
    if not path.is_file():
        return []
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            rows = db.execute("SELECT *, 0 AS saved, '' AS connection_id, '' AS fingerprint "
                              "FROM grants WHERE linked=1").fetchall()
            if _has_requests(db):
                rows.extend(db.execute("SELECT *, 1 AS saved, '' AS url FROM requests "
                                       "WHERE status='linked' AND direction=?",
                                       ("incoming" if incoming else "outgoing",)))
            return rows
    except sqlite3.Error:
        # A concurrent first write or a damaged store confers no authority.
        return []
