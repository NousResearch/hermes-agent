"""Durable mission and approval lifecycle ledger.

This module is deliberately small and SQLite-only.  The gateway remains the
runtime authority, while this database is the restart-safe record of dispatch,
worker acknowledgement, evidence, verification, and delivery.
"""

from __future__ import annotations

import sqlite3
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

MISSION_STATES = (
    "CREATED", "DISPATCHED", "ACKED", "RUNNING", "AWAITING_APPROVAL",
    "EFFECT", "EVIDENCED", "VERIFIED", "DELIVERED", "FAILED_RETRYABLE",
    "DEAD_LETTER",
)

APPROVAL_STATES = (
    "PENDING", "APPROVED", "DENIED", "EXPIRED", "CONSUMED", "CANCELLED",
)


class LedgerError(Exception):
    """Base class for durable-ledger contract failures."""


class IdempotencyConflict(LedgerError, ValueError):
    """An idempotency key was reused with a different payload or action."""


class InvalidTransition(LedgerError, ValueError):
    """A mission transition is not allowed by the state machine."""


class ApprovalTransitionError(LedgerError, ValueError):
    """An approval status transition is not allowed by the approval state machine."""


class LeaseConflict(LedgerError, RuntimeError):
    """A lease is held by another owner, expired, or has the wrong token."""

_TRANSITIONS = {
    "CREATED": {"DISPATCHED", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "DISPATCHED": {"ACKED", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "ACKED": {"RUNNING", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "RUNNING": {"AWAITING_APPROVAL", "EFFECT", "EVIDENCED", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "AWAITING_APPROVAL": {"RUNNING", "EFFECT", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "EFFECT": {"EVIDENCED", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "EVIDENCED": {"VERIFIED", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "VERIFIED": {"DELIVERED", "FAILED_RETRYABLE", "DEAD_LETTER"},
    "DELIVERED": set(),
    "FAILED_RETRYABLE": {"CREATED", "DISPATCHED", "DEAD_LETTER"},
    "DEAD_LETTER": set(),
}

_APPROVAL_TRANSITIONS = {
    "PENDING": {"APPROVED", "DENIED", "EXPIRED", "CANCELLED"},
    "APPROVED": {"CONSUMED", "EXPIRED", "CANCELLED"},
    "DENIED": set(),
    "EXPIRED": set(),
    "CONSUMED": set(),
    "CANCELLED": set(),
}


def payload_hash(payload: Any) -> str:
    """Return a deterministic SHA-256 digest for a dispatch/approval payload."""
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        try:
            encoded = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("payload must be JSON-serializable, text, or bytes") from exc
        raw = encoded.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def default_db_path() -> Path:
    """Return the operator's canonical approvals/mission database."""
    return Path.home() / "Documents" / "Novaaaa Vault" / "_system" / "approvals" / "approvals.db"


def _connect(path: Optional[Path | str] = None) -> sqlite3.Connection:
    db_path = Path(path) if path is not None else default_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=15000")
    mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if str(mode).lower() != "wal":
        conn.close()
        raise RuntimeError(f"mission ledger requires WAL journal mode, got {mode!r}")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_column_if_missing(
    conn: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _install_transition_rules(conn: sqlite3.Connection) -> None:
    conn.executemany(
        "INSERT OR IGNORE INTO mission_transition_rules(from_state, to_state) VALUES (?, ?)",
        [(source, target) for source, targets in _TRANSITIONS.items() for target in targets],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO mission_approval_transition_rules(from_status, to_status) VALUES (?, ?)",
        [(source, target) for source, targets in _APPROVAL_TRANSITIONS.items() for target in targets],
    )


def ensure_schema(path: Optional[Path | str] = None) -> Path:
    """Create or additively migrate the durable ledger schema.

    Existing mission rows and the legacy ``approvals`` table are preserved.  The
    migration only adds columns/tables/indexes required by this module.
    """
    db_path = Path(path) if path is not None else default_db_path()
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS missions (
                run_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                owner_profile TEXT NOT NULL,
                parent_run_id TEXT,
                state TEXT NOT NULL CHECK(state IN (
                    'CREATED', 'DISPATCHED', 'ACKED', 'RUNNING',
                    'AWAITING_APPROVAL', 'EFFECT', 'EVIDENCED', 'VERIFIED',
                    'DELIVERED', 'FAILED_RETRYABLE', 'DEAD_LETTER'
                )),
                payload_hash TEXT,
                checkpoint_path TEXT,
                evidence_path TEXT,
                error_code TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at INTEGER,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                heartbeat_at INTEGER
            );
            CREATE TABLE IF NOT EXISTS mission_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES missions(run_id),
                from_state TEXT,
                state TEXT NOT NULL,
                event_type TEXT NOT NULL DEFAULT 'transition',
                at INTEGER NOT NULL,
                detail TEXT,
                checkpoint_path TEXT,
                evidence_path TEXT,
                error_code TEXT,
                actor TEXT,
                payload_hash TEXT
            );
            CREATE TABLE IF NOT EXISTS mission_approvals (
                approval_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES missions(run_id),
                owner_profile TEXT NOT NULL,
                idempotency_key TEXT,
                action TEXT NOT NULL,
                status TEXT NOT NULL,
                request_hash TEXT,
                payload_hash TEXT,
                evidence_path TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                granted_at INTEGER,
                consumed_at INTEGER,
                expires_at INTEGER,
                principal TEXT,
                source TEXT
            );
            CREATE TABLE IF NOT EXISTS mission_approval_events (
                approval_event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                approval_id TEXT NOT NULL REFERENCES mission_approvals(approval_id),
                from_status TEXT,
                to_status TEXT NOT NULL,
                event_type TEXT NOT NULL,
                at INTEGER NOT NULL,
                detail TEXT,
                principal TEXT,
                source TEXT,
                evidence_path TEXT
            );
            CREATE TABLE IF NOT EXISTS mission_transition_rules (
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                PRIMARY KEY(from_state, to_state)
            );
            CREATE TABLE IF NOT EXISTS mission_approval_transition_rules (
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                PRIMARY KEY(from_status, to_status)
            );
            CREATE TABLE IF NOT EXISTS mission_ledger_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        # The tables above may already exist in the user's untracked ledger.
        # These additive migrations keep its historical rows intact.
        for column, definition in (
            ("payload_hash", "TEXT"),
            ("retry_count", "INTEGER NOT NULL DEFAULT 0"),
            ("lease_owner", "TEXT"),
            ("lease_token", "TEXT"),
            ("lease_expires_at", "INTEGER"),
        ):
            _add_column_if_missing(conn, "missions", column, definition)
        for column, definition in (
            ("from_state", "TEXT"),
            ("event_type", "TEXT NOT NULL DEFAULT 'transition'"),
            ("actor", "TEXT"),
            ("payload_hash", "TEXT"),
        ):
            _add_column_if_missing(conn, "mission_events", column, definition)
        _add_column_if_missing(conn, "mission_approvals", "payload_hash", "TEXT")

        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_missions_state_updated
                ON missions(state, updated_at);
            CREATE INDEX IF NOT EXISTS idx_missions_owner_state
                ON missions(owner_profile, state);
            CREATE INDEX IF NOT EXISTS idx_missions_lease_expiry
                ON missions(lease_expires_at);
            CREATE INDEX IF NOT EXISTS idx_mission_events_run_at
                ON mission_events(run_id, at, event_id);
            CREATE INDEX IF NOT EXISTS idx_mission_approvals_run_status
                ON mission_approvals(run_id, status);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_mission_approvals_idempotency
                ON mission_approvals(run_id, idempotency_key)
                WHERE idempotency_key IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_mission_approval_events_id
                ON mission_approval_events(approval_id, at, approval_event_id);
            CREATE TRIGGER IF NOT EXISTS mission_state_transition_guard
            BEFORE UPDATE OF state ON missions
            WHEN OLD.state <> NEW.state
              AND NOT EXISTS (
                SELECT 1 FROM mission_transition_rules
                WHERE from_state = OLD.state AND to_state = NEW.state
              )
            BEGIN
                SELECT RAISE(ABORT, 'invalid mission transition');
            END;
            CREATE TRIGGER IF NOT EXISTS mission_approval_transition_guard
            BEFORE UPDATE OF status ON mission_approvals
            WHEN OLD.status <> NEW.status
              AND NOT EXISTS (
                SELECT 1 FROM mission_approval_transition_rules
                WHERE from_status = OLD.status AND to_status = NEW.status
              )
            BEGIN
                SELECT RAISE(ABORT, 'invalid approval transition');
            END;
            """
        )
        _install_transition_rules(conn)
        conn.execute(
            """INSERT INTO mission_ledger_meta(key, value)
               VALUES ('schema_version', '2')
               ON CONFLICT(key) DO UPDATE SET value=excluded.value"""
        )
        conn.execute(
            """INSERT INTO mission_ledger_meta(key, value)
               VALUES ('authority', 'sqlite:approvals.db')
               ON CONFLICT(key) DO UPDATE SET value=excluded.value"""
        )
    return db_path


def create_mission(
    *,
    owner_profile: str,
    idempotency_key: str,
    run_id: Optional[str] = None,
    parent_run_id: Optional[str] = None,
    payload_hash: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    evidence_path: Optional[str] = None,
    path: Optional[Path | str] = None,
) -> str:
    """Insert CREATED before dispatch; replay only when the payload matches."""
    if not idempotency_key:
        raise ValueError("idempotency_key is required")
    ensure_schema(path)
    rid = run_id or f"run_{uuid.uuid4().hex}"
    now = int(time.time())
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT run_id, payload_hash FROM missions WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            existing_hash = existing["payload_hash"]
            if payload_hash is not None and existing_hash is not None and payload_hash != existing_hash:
                raise IdempotencyConflict(
                    f"mission idempotency key reused with a different payload: {idempotency_key}"
                )
            conn.commit()
            return str(existing["run_id"])
        conn.execute(
            """INSERT INTO missions(
                run_id, idempotency_key, owner_profile, parent_run_id, state,
                payload_hash, checkpoint_path, evidence_path, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'CREATED', ?, ?, ?, ?, ?)""",
            (rid, idempotency_key, owner_profile or "default", parent_run_id,
             payload_hash, checkpoint_path, evidence_path, now, now),
        )
        conn.execute(
            """INSERT INTO mission_events(
                run_id, from_state, state, event_type, at, checkpoint_path,
                evidence_path, payload_hash
            ) VALUES (?, NULL, 'CREATED', 'created', ?, ?, ?, ?)""",
            (rid, now, checkpoint_path, evidence_path, payload_hash),
        )
        conn.commit()
    return rid


def transition(
    run_id: str,
    state: str,
    *,
    detail: Optional[str] = None,
    error_code: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    evidence_path: Optional[str] = None,
    actor: Optional[str] = None,
    lease_token: Optional[str] = None,
    path: Optional[Path | str] = None,
) -> bool:
    """Advance one mission atomically and append an immutable transition event."""
    if state not in MISSION_STATES:
        raise InvalidTransition(f"invalid mission state: {state}")
    ensure_schema(path)
    now = int(time.time())
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT state, evidence_path, retry_count, lease_token, lease_expires_at "
            "FROM missions WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"mission not found: {run_id}")
        current = str(row["state"])
        if current == state or state not in _TRANSITIONS.get(current, set()):
            raise InvalidTransition(f"invalid mission transition {current} -> {state}")
        if row["lease_token"] and row["lease_expires_at"] and row["lease_expires_at"] > now:
            if lease_token != row["lease_token"]:
                raise LeaseConflict(f"mission {run_id} is leased by another owner")
        if state == "EVIDENCED" and not (evidence_path or row["evidence_path"]):
            raise ValueError("EVIDENCED requires evidence_path")
        set_parts = ["state = ?", "updated_at = ?"]
        values: list[Any] = [state, now]
        for column, value in (("error_code", error_code), ("checkpoint_path", checkpoint_path),
                              ("evidence_path", evidence_path)):
            if value is not None:
                set_parts.append(f"{column} = ?")
                values.append(value)
        if state == "FAILED_RETRYABLE":
            set_parts.append("retry_count = ?")
            values.append(int(row["retry_count"] or 0) + 1)
        if state in {"DELIVERED", "DEAD_LETTER"}:
            set_parts.extend(["lease_owner = NULL", "lease_token = NULL", "lease_expires_at = NULL"])
        values.append(run_id)
        conn.execute(f"UPDATE missions SET {', '.join(set_parts)} WHERE run_id = ?", values)
        conn.execute(
            """INSERT INTO mission_events(
                run_id, from_state, state, event_type, at, detail, checkpoint_path,
                evidence_path, error_code, actor
            ) VALUES (?, ?, ?, 'transition', ?, ?, ?, ?, ?, ?)""",
            (run_id, current, state, now, detail, checkpoint_path, evidence_path, error_code, actor),
        )
        conn.commit()
    return True


def record_approval(
    *,
    run_id: str,
    owner_profile: str,
    action: str,
    status: str = "PENDING",
    idempotency_key: Optional[str] = None,
    request_hash: Optional[str] = None,
    payload_hash: Optional[str] = None,
    evidence_path: Optional[str] = None,
    principal: Optional[str] = None,
    source: Optional[str] = None,
    expires_at: Optional[int] = None,
    path: Optional[Path | str] = None,
) -> str:
    """Insert or replay an approval request without rewriting legacy approvals."""
    if not action:
        raise ValueError("approval action is required")
    normalized_status = _normalize_approval_status(status)
    if request_hash and payload_hash and request_hash != payload_hash:
        raise ValueError("request_hash and payload_hash disagree")
    request_digest = payload_hash or request_hash
    ensure_schema(path)
    approval_id = f"approval_{uuid.uuid4().hex}"
    now = int(time.time())
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM missions WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise KeyError(f"mission not found: {run_id}")
        if idempotency_key:
            existing = conn.execute(
                """SELECT approval_id, action, request_hash, payload_hash
                   FROM mission_approvals
                   WHERE run_id = ? AND idempotency_key = ?""",
                (run_id, idempotency_key),
            ).fetchone()
            if existing:
                existing_hash = existing["payload_hash"] or existing["request_hash"]
                if (request_digest is not None and existing_hash is not None
                        and request_digest != existing_hash) or existing["action"] != action:
                    raise IdempotencyConflict(
                        f"approval idempotency key reused with a different request: {idempotency_key}"
                    )
                conn.commit()
                return str(existing["approval_id"])
        conn.execute(
            """INSERT INTO mission_approvals(
                approval_id, run_id, owner_profile, idempotency_key, action, status,
                request_hash, payload_hash, evidence_path, created_at, updated_at,
                granted_at, consumed_at, expires_at, principal, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (approval_id, run_id, owner_profile or "default", idempotency_key, action,
             normalized_status, request_digest, request_digest, evidence_path, now, now,
             now if normalized_status == "APPROVED" else None,
             now if normalized_status == "CONSUMED" else None,
             expires_at, principal, source),
        )
        conn.execute(
            """INSERT INTO mission_approval_events(
                approval_id, from_status, to_status, event_type, at, principal, source,
                evidence_path
            ) VALUES (?, NULL, ?, 'created', ?, ?, ?, ?)""",
            (approval_id, normalized_status, now, principal, source, evidence_path),
        )
        conn.commit()
    return approval_id


def _normalize_approval_status(status: str) -> str:
    aliases = {"ACTIVE": "PENDING", "GRANTED": "APPROVED"}
    normalized = aliases.get(str(status).upper(), str(status).upper())
    if normalized not in APPROVAL_STATES:
        raise ApprovalTransitionError(f"invalid approval status: {status}")
    return normalized


def resolve_approval(
    approval_id: str,
    status: str,
    *,
    detail: Optional[str] = None,
    evidence_path: Optional[str] = None,
    principal: Optional[str] = None,
    source: Optional[str] = None,
    path: Optional[Path | str] = None,
) -> bool:
    """Apply one validated approval status transition and append its history."""
    target = _normalize_approval_status(status)
    ensure_schema(path)
    now = int(time.time())
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT status, evidence_path FROM mission_approvals WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"approval not found: {approval_id}")
        current = str(row["status"])
        if current == target or target not in _APPROVAL_TRANSITIONS.get(current, set()):
            raise ApprovalTransitionError(f"invalid approval transition {current} -> {target}")
        assignments = ["status = ?", "updated_at = ?"]
        values: list[Any] = [target, now]
        if target == "APPROVED":
            assignments.append("granted_at = ?")
            values.append(now)
        if target == "CONSUMED":
            assignments.append("consumed_at = ?")
            values.append(now)
        if evidence_path is not None:
            assignments.append("evidence_path = ?")
            values.append(evidence_path)
        if principal is not None:
            assignments.append("principal = ?")
            values.append(principal)
        if source is not None:
            assignments.append("source = ?")
            values.append(source)
        values.append(approval_id)
        conn.execute(
            f"UPDATE mission_approvals SET {', '.join(assignments)} WHERE approval_id = ?",
            values,
        )
        conn.execute(
            """INSERT INTO mission_approval_events(
                approval_id, from_status, to_status, event_type, at, detail, principal,
                source, evidence_path
            ) VALUES (?, ?, ?, 'transition', ?, ?, ?, ?, ?)""",
            (approval_id, current, target, now, detail, principal, source, evidence_path),
        )
        conn.commit()
    return True


def acquire_lease(
    run_id: str,
    lease_owner: str,
    *,
    ttl_seconds: int = 60,
    lease_token: Optional[str] = None,
    path: Optional[Path | str] = None,
) -> str:
    """Acquire or renew an exclusive mission lease."""
    if not lease_owner:
        raise ValueError("lease_owner is required")
    if int(ttl_seconds) <= 0:
        raise ValueError("ttl_seconds must be positive")
    ensure_schema(path)
    now = int(time.time())
    requested_token = lease_token or f"lease_{uuid.uuid4().hex}"
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT state, lease_owner, lease_token, lease_expires_at FROM missions WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"mission not found: {run_id}")
        active = bool(row["lease_token"] and row["lease_expires_at"] and row["lease_expires_at"] > now)
        if active:
            if row["lease_owner"] != lease_owner:
                raise LeaseConflict(f"mission {run_id} is leased by {row['lease_owner']}")
            if lease_token is not None and lease_token != row["lease_token"]:
                raise LeaseConflict(f"wrong lease token for mission {run_id}")
            requested_token = str(row["lease_token"])
        conn.execute(
            """UPDATE missions
               SET lease_owner = ?, lease_token = ?, lease_expires_at = ?,
                   heartbeat_at = ?, updated_at = ?
               WHERE run_id = ?""",
            (lease_owner, requested_token, now + int(ttl_seconds), now, now, run_id),
        )
        conn.execute(
            """INSERT INTO mission_events(
                run_id, from_state, state, event_type, at, detail, actor
            ) VALUES (?, ?, ?, 'lease_acquired', ?, ?, ?)""",
            (run_id, row["state"], row["state"], now, "lease renewed" if active else None, lease_owner),
        )
        conn.commit()
    return requested_token


def heartbeat(
    run_id: str,
    lease_token: str,
    *,
    ttl_seconds: Optional[int] = None,
    path: Optional[Path | str] = None,
) -> int:
    """Refresh a live lease and record a heartbeat event."""
    if not lease_token:
        raise LeaseConflict("lease_token is required")
    if ttl_seconds is not None and int(ttl_seconds) <= 0:
        raise ValueError("ttl_seconds must be positive")
    ensure_schema(path)
    now = int(time.time())
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT state, lease_token, lease_expires_at FROM missions WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"mission not found: {run_id}")
        if row["lease_token"] != lease_token or not row["lease_expires_at"] or row["lease_expires_at"] <= now:
            raise LeaseConflict(f"invalid or expired lease for mission {run_id}")
        expiry = now + int(ttl_seconds) if ttl_seconds is not None else int(row["lease_expires_at"])
        conn.execute(
            "UPDATE missions SET heartbeat_at = ?, lease_expires_at = ?, updated_at = ? WHERE run_id = ?",
            (now, expiry, now, run_id),
        )
        conn.execute(
            """INSERT INTO mission_events(
                run_id, from_state, state, event_type, at, actor
            ) SELECT ?, state, state, 'heartbeat', ?, lease_owner
              FROM missions WHERE run_id = ?""",
            (run_id, now, run_id),
        )
        conn.commit()
    return now


def release_lease(
    run_id: str,
    lease_token: str,
    *,
    path: Optional[Path | str] = None,
) -> bool:
    """Release a mission lease if the token matches."""
    ensure_schema(path)
    now = int(time.time())
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT state, lease_token, lease_owner FROM missions WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"mission not found: {run_id}")
        if row["lease_token"] != lease_token:
            raise LeaseConflict(f"wrong lease token for mission {run_id}")
        conn.execute(
            """UPDATE missions
               SET lease_owner = NULL, lease_token = NULL, lease_expires_at = NULL,
                   updated_at = ?
               WHERE run_id = ?""",
            (now, run_id),
        )
        conn.execute(
            """INSERT INTO mission_events(
                run_id, from_state, state, event_type, at, actor
            ) VALUES (?, ?, ?, 'lease_released', ?, ?)""",
            (run_id, row["state"], row["state"], now, row["lease_owner"]),
        )
        conn.commit()
    return True


def _row_dict(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row is not None else None


def get_mission(run_id: str, *, path: Optional[Path | str] = None) -> dict[str, Any]:
    ensure_schema(path)
    with _connect(path) as conn:
        row = conn.execute("SELECT * FROM missions WHERE run_id = ?", (run_id,)).fetchone()
    result = _row_dict(row)
    if result is None:
        raise KeyError(f"mission not found: {run_id}")
    return result


def history(run_id: str, *, path: Optional[Path | str] = None) -> list[dict[str, Any]]:
    ensure_schema(path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM mission_events WHERE run_id = ? ORDER BY event_id", (run_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def get_approval(approval_id: str, *, path: Optional[Path | str] = None) -> dict[str, Any]:
    ensure_schema(path)
    with _connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM mission_approvals WHERE approval_id = ?", (approval_id,)
        ).fetchone()
    result = _row_dict(row)
    if result is None:
        raise KeyError(f"approval not found: {approval_id}")
    return result


def approval_history(
    approval_id: str, *, path: Optional[Path | str] = None
) -> list[dict[str, Any]]:
    ensure_schema(path)
    with _connect(path) as conn:
        rows = conn.execute(
            """SELECT * FROM mission_approval_events
               WHERE approval_id = ? ORDER BY approval_event_id""",
            (approval_id,),
        ).fetchall()
    return [dict(row) for row in rows]


__all__ = [
    "APPROVAL_STATES", "ApprovalTransitionError", "IdempotencyConflict",
    "InvalidTransition", "LeaseConflict", "LedgerError", "MISSION_STATES",
    "acquire_lease", "approval_history", "create_mission", "default_db_path",
    "ensure_schema", "get_approval", "get_mission", "heartbeat", "history",
    "payload_hash", "record_approval", "release_lease", "resolve_approval",
    "transition",
]
