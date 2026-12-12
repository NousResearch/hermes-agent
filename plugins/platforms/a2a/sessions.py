"""A2A delegation sessions — the durable session core behind ``contextId``.

One row per delegation session in SQLite (WAL) under the active Hermes home, next to the
existing A2A state. In-memory structures are caches only: continuity has to survive a gateway
restart, so the durable row is always the authority. Ownership is the triple (peer identity,
agent route, handle) — a foreign handle is reported *not found*, never forbidden, so a peer
cannot probe for another peer's sessions.

See ``ADR-001-delegation-sessions.md`` for the model, the lifecycle and the frozen wire
contract. ``SessionManager`` is what the adapter drives; ``SessionRegistry`` is the storage.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from hermes_constants import get_hermes_home

HANDLE_PREFIX = "hs_"
# Prefix of the owner-scoped live identity (``a2a:<skey>``). Two peers may pick the same legacy
# contextId, so nothing internal may key on the bare handle: the gateway chat_id, the turn counter
# and every in-memory cache use this instead. Peers still see only their own handle on the wire.
LIVE_PREFIX = "a2a:"
DB_FILENAME = "a2a_sessions.db"

# Session states on the wire (hermes.session.*), distinct from A2A task states.
OPEN, RUNNING, IDLE, CLOSED, EXPIRED = "open", "running", "idle", "closed", "expired"
LIVE_STATES = (OPEN, RUNNING, IDLE)
SETTLED_STATES = (CLOSED, EXPIRED)

MODE_EPHEMERAL, MODE_CONTINUAL = "ephemeral", "continual"
MODES = (MODE_EPHEMERAL, MODE_CONTINUAL)

# Terminal A2A task states that close an ephemeral session. INPUT_REQUIRED is deliberately
# absent: a clarification round-trip is still the same unit of work.
_CLOSING_TASK_STATES = "TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"


def new_handle() -> str:
    """Server-issued session handle (the value peers see as ``contextId``)."""
    return HANDLE_PREFIX + secrets.token_urlsafe(24)


def is_server_handle(value: str) -> bool:
    """True for handles this server issued. Anything else is a legacy client-chosen id."""
    return str(value or "").startswith(HANDLE_PREFIX)


def iso(ts: Optional[float]) -> str:
    """ISO-8601 UTC with millisecond precision; "" for an absent timestamp."""
    if not ts:
        return ""
    return datetime.fromtimestamp(float(ts), UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _seconds(value: Any, default: float) -> float:
    """Duration from an int/float seconds count or a ``90m``/``2h``/``7d`` string."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip().lower()
    if not text:
        return default
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    try:
        return float(text[:-1]) * units[text[-1]] if text[-1] in units else float(text)
    except (ValueError, IndexError):
        return default


def duration(value: Any, default: float = 0.0) -> float:
    """Public spelling of :func:`_seconds` for callers outside this module."""
    return _seconds(value, default)


def _flag(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False, "off": False}.get(text, default)


@dataclass(frozen=True)
class SessionLimits:
    """Lifecycle bounds. Config first (``platforms.a2a.sessions``), then the profile's env."""

    idle_ttl: float = 7200.0
    max_lifetime: float = 604800.0
    max_concurrent_per_peer: int = 20
    retention_ephemeral: float = 604800.0
    retention_continual: float = 2592000.0
    idempotency_window: float = 86400.0
    require_server_handles: bool = False
    sweep_interval: float = 60.0
    default_mode: str = MODE_EPHEMERAL

    _ENV = {
        "idle_ttl": "A2A_SESSION_IDLE_TTL",
        "max_lifetime": "A2A_SESSION_MAX_LIFETIME",
        "max_concurrent_per_peer": "A2A_SESSION_MAX_CONCURRENT_PER_PEER",
        "retention_ephemeral": "A2A_SESSION_RETENTION_EPHEMERAL",
        "retention_continual": "A2A_SESSION_RETENTION_CONTINUAL",
        "idempotency_window": "A2A_SESSION_IDEMPOTENCY_WINDOW",
        "require_server_handles": "A2A_SESSION_REQUIRE_SERVER_HANDLES",
        "sweep_interval": "A2A_SESSION_SWEEP_INTERVAL",
    }

    @classmethod
    def resolve(cls, extra: Optional[dict], secret: Optional[Callable[[str], str]] = None) -> SessionLimits:
        """``extra`` is the A2A platform block; ``sessions:`` inside it overrides the env."""
        block = (extra or {}).get("sessions") if isinstance(extra, dict) else None
        block = block if isinstance(block, dict) else {}
        read = secret or (lambda name: "")

        def raw(key: str) -> Any:
            if key in block:
                return block[key]
            return read(cls._ENV[key]) or ""

        base = cls()
        mode = str(raw("default_mode") if "default_mode" in block else MODE_EPHEMERAL).strip().lower()
        return replace(
            base,
            idle_ttl=max(1.0, _seconds(raw("idle_ttl"), base.idle_ttl)),
            max_lifetime=max(1.0, _seconds(raw("max_lifetime"), base.max_lifetime)),
            max_concurrent_per_peer=max(1, int(_seconds(raw("max_concurrent_per_peer"), base.max_concurrent_per_peer))),
            retention_ephemeral=max(0.0, _seconds(raw("retention_ephemeral"), base.retention_ephemeral)),
            retention_continual=max(0.0, _seconds(raw("retention_continual"), base.retention_continual)),
            idempotency_window=max(0.0, _seconds(raw("idempotency_window"), base.idempotency_window)),
            require_server_handles=_flag(raw("require_server_handles"), base.require_server_handles),
            sweep_interval=max(5.0, _seconds(raw("sweep_interval"), base.sweep_interval)),
            default_mode=mode if mode in MODES else MODE_EPHEMERAL,
        )


_SESSIONS_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS a2a_sessions (
        skey TEXT PRIMARY KEY,
        handle TEXT NOT NULL,
        peer TEXT NOT NULL,
        agent TEXT NOT NULL DEFAULT '',
        profile TEXT NOT NULL DEFAULT '',
        hermes_session_id TEXT NOT NULL DEFAULT '',
        mode TEXT NOT NULL,
        state TEXT NOT NULL,
        created_at REAL NOT NULL,
        last_active_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        closed_at REAL
    )""",
    "CREATE INDEX IF NOT EXISTS a2a_sessions_owner ON a2a_sessions(peer, agent, state)",
    "CREATE UNIQUE INDEX IF NOT EXISTS a2a_sessions_handle ON a2a_sessions(peer, agent, handle)",
    # The reaper's two scans — retention purge by close time, idle expiry by activity — each take a
    # range over one state set; without these both were table scans over every session ever made.
    "CREATE INDEX IF NOT EXISTS a2a_sessions_state_closed ON a2a_sessions(state, closed_at)",
    "CREATE INDEX IF NOT EXISTS a2a_sessions_state_active ON a2a_sessions(state, last_active_at)",
)

# Idempotency claims are owned by the (peer, agent route, requestId) triple. Two served agents may
# legitimately see the same client request id, and one route's task must never answer for another:
# a replay reads the task back through the same route that claimed it.
_REQUESTS_TABLE = """CREATE TABLE IF NOT EXISTS a2a_requests (
    peer TEXT NOT NULL,
    agent TEXT NOT NULL DEFAULT '',
    request_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    handle TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (peer, agent, request_id)
)"""
_REQUESTS_INDEXES = (
    "CREATE INDEX IF NOT EXISTS a2a_requests_handle ON a2a_requests(handle)",
    "CREATE INDEX IF NOT EXISTS a2a_requests_task ON a2a_requests(task_id)",
)
_REQUESTS_COLUMNS = "peer, agent, request_id, task_id, handle, state, created_at"


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the schema and migrate a pre-ADR-001 database into it (idempotent).

    ``CREATE TABLE IF NOT EXISTS`` cannot widen a primary key, so an ``a2a_requests`` table
    written before the (peer, agent, requestId) key is rebuilt in place: its rows are still valid
    claims, they simply predate agent routes and therefore belong to the root route (''). Columns
    this build adds (``agent``, ``state``) are filled from the defaults when the old table lacks
    them, so a table from any earlier shape migrates rather than raising.
    """
    for stmt in _SESSIONS_SCHEMA:
        conn.execute(stmt)
    conn.execute(_REQUESTS_TABLE)
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(a2a_requests)")}
    if "agent" not in columns:
        conn.execute("ALTER TABLE a2a_requests RENAME TO a2a_requests_pre_agent")
        for name in ("a2a_requests_handle", "a2a_requests_task"):
            conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.execute(_REQUESTS_TABLE)
        # Only carry the columns the old table actually has; the rest take the new table's defaults.
        keep = [name for name in ("peer", "agent", "request_id", "task_id", "handle", "state", "created_at")
                if name in columns or name in ("peer", "agent", "request_id", "task_id", "created_at")]
        select = ", ".join(
            name if name in columns else ("''" if name in ("agent", "handle", "state") else "0")
            for name in keep)
        conn.execute(f"INSERT OR IGNORE INTO a2a_requests ({', '.join(keep)}) "
                     f"SELECT {select} FROM a2a_requests_pre_agent")
        conn.execute("DROP TABLE a2a_requests_pre_agent")
    for stmt in _REQUESTS_INDEXES:
        conn.execute(stmt)


def _skey(peer: str, agent: str, handle: str) -> str:
    """Storage key: a handle is unique per (peer, agent route), not globally (ADR-001)."""
    raw = "\0".join((str(peer or ""), str(agent or ""), str(handle or "")))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def skey(peer: str, agent: str, handle: str) -> str:
    """Public spelling of the owner-scoped storage key."""
    return _skey(peer, agent, handle)


def live_id(peer: str, agent: str, handle: str) -> str:
    """Owner-scoped identity of the live conversation behind a handle.

    Everything the adapter keys in memory or hands to the gateway (chat_id, turn counter, pending
    reply order) must use this, never the bare handle: two peers may choose the same legacy
    contextId, and only owner-scoping keeps their runs and transcripts apart.
    """
    return LIVE_PREFIX + _skey(peer, agent, handle)


def live_id_for(row: dict) -> str:
    """``live_id`` for an already-loaded registry row."""
    return LIVE_PREFIX + str(row["skey"])


def default_db_path() -> Path:
    return get_hermes_home() / DB_FILENAME


# Refusal messages that carry their own wire code (the adapter maps them, ADR-001 §Wire contract).
LIMIT_REFUSAL = "session limit reached"
NOT_FOUND_REFUSAL = "context not found"


def _readonly_rows(sql: str, params: tuple = ()) -> list[dict]:
    """Rows from the registry file opened read-only; ``[]`` when there is no registry yet.

    The A2A client tools run next to the adapter but on a worker thread with no session context,
    and a namespaced transcript stem is lossy: the durable registry is the only authority for who
    a handle's turns belong to. Read-only, so a recall never creates or migrates the state file.
    """
    path = default_db_path()
    if not path.exists():
        return []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return []
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [dict(row) for row in rows]


def handle_owners(handle: str) -> list[dict]:
    """Every owner row (any peer, any agent route) for a wire handle, most recently active first."""
    if not str(handle or ""):
        return []
    return _readonly_rows("SELECT * FROM a2a_sessions WHERE handle=? ORDER BY last_active_at DESC",
                          (str(handle),))


def handle_is_registered(handle: str) -> bool:
    """True when this handle belongs to an ADR-001 session (so it owns a namespaced transcript)."""
    return bool(handle_owners(handle))


def live_session_rows() -> list[dict]:
    """Every live session row, any owner (the transcript index's owner lookup)."""
    return _readonly_rows("SELECT * FROM a2a_sessions WHERE state IN ('open','running','idle')")


class SessionRegistry:
    """Durable session + idempotency rows. WAL, short transactions, one lock per process."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            _ensure_schema(self._conn)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # -- sessions -----------------------------------------------------------------

    def open(self, *, peer: str, agent: str, profile: str = "", mode: str = MODE_CONTINUAL,
             handle: str = "", hermes_session_id: str = "", now: Optional[float] = None,
             lifetime: Optional[float] = None, max_live: Optional[int] = None) -> tuple[Optional[dict], bool]:
        """Create (or re-open) a session row: ``(row, admitted)``.

        ``lifetime`` comes from the resolved limits, never from this module's dataclass default.
        With ``max_live`` the per-peer count and the insert happen inside one locked transaction:
        N concurrent opens cannot each pass a check that the next one invalidates.
        """
        if lifetime is None:
            raise ValueError("SessionRegistry.open needs an explicit lifetime (the resolved limits own it)")
        stamp = now if now is not None else time.time()
        handle = handle or new_handle()
        key = _skey(peer, agent, handle)
        expires = stamp + float(lifetime)
        with self._lock, self._conn:
            row = self._conn.execute("SELECT * FROM a2a_sessions WHERE skey=?", (key,)).fetchone()
            if row is None and max_live is not None and self._count_live_locked(peer) >= int(max_live):
                return None, False
            if row is not None:
                self._conn.execute(
                    "UPDATE a2a_sessions SET state=?, last_active_at=?, expires_at=?, closed_at=NULL, "
                    "hermes_session_id=COALESCE(NULLIF(?, ''), hermes_session_id), mode=? WHERE skey=?",
                    (IDLE, stamp, min(expires, row["expires_at"]), hermes_session_id, mode, key))
            else:
                self._conn.execute(
                    "INSERT INTO a2a_sessions (skey, handle, peer, agent, profile, hermes_session_id, mode,"
                    " state, created_at, last_active_at, expires_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (key, handle, peer, agent, profile, hermes_session_id, mode, IDLE, stamp, stamp, expires))
        return self.get(peer, agent, handle), True

    def get(self, peer: str, agent: str, handle: str) -> Optional[dict]:
        """The row when it belongs to this (peer, agent) triple; None otherwise."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM a2a_sessions WHERE skey=?",
                                     (_skey(peer, agent, str(handle or "")),)).fetchone()
        return dict(row) if row is not None else None

    def list_sessions(self, peer: str, agent: Optional[str] = None, include_settled: bool = False,
                      page_size: int = 0, offset: int = 0, with_total: bool = False):
        """This peer's rows (newest activity first), or ``(rows, total)`` with ``with_total``.

        ``agent`` narrows the list to one served-agent route, and ``""`` is a real route: the
        root/default agent (ADR-001 §Wire contract — "the caller's own sessions on that agent
        route only"). Only ``None`` means "no route filter", which is what the reaper's
        owner-less scans want; treating ``""`` as "every route" leaked another route's handles
        to a root-route caller.

        ``page_size`` of 0 means "no page" — the caller wants them all.
        """
        sql = "SELECT * FROM a2a_sessions WHERE peer=?"
        params: list[Any] = [peer]
        if agent is not None:
            sql += " AND agent=?"
            params.append(agent)
        if not include_settled:
            sql += " AND state IN ('open','running','idle')"
        sql += " ORDER BY last_active_at DESC"
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql, params).fetchall()]
        if not page_size:
            return (rows, len(rows)) if with_total else rows
        total = len(rows)
        page = rows[max(0, offset):max(0, offset) + int(page_size)]
        return (page, total) if with_total else page

    def count_live(self, peer: str) -> int:
        with self._lock:
            return self._count_live_locked(peer)

    def _count_live_locked(self, peer: str) -> int:
        """Live rows for a peer. Caller holds the lock (see :meth:`open`'s cap check)."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM a2a_sessions WHERE peer=? AND state IN ('open','running','idle')",
            (peer,)).fetchone()
        return int(row[0]) if row else 0

    def by_skey(self, skey: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM a2a_sessions WHERE skey=?", (str(skey or ""),)).fetchone()
        return dict(row) if row else None

    def list_live(self) -> list[dict]:
        """Every live row, any owner — the reaper's orphan scan."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM a2a_sessions WHERE state IN ('open','running','idle')").fetchall()
        return [dict(r) for r in rows]

    def gauge_counts(self) -> dict[tuple[str, str], int]:
        """Live rows aggregated by ``(mode, state)``: one grouped pass for the /metrics gauges."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT mode, state, COUNT(*) AS n FROM a2a_sessions "
                "WHERE state IN ('open','running','idle') GROUP BY mode, state").fetchall()
        return {(str(r["mode"]), str(r["state"])): int(r["n"]) for r in rows}

    def reset_running(self, now: Optional[float] = None) -> int:
        """Crash recovery: every ``running`` row predates this process, so it is a lie.

        The previous process died mid-run; its rows would otherwise pin a session for
        ``max_lifetime`` and count against ``max_concurrent_per_peer`` until then. This process
        owns every live run by definition, so a ``running`` row at boot is an idle one.
        """
        stamp = now if now is not None else time.time()
        with self._lock, self._conn:
            return self._conn.execute(
                "UPDATE a2a_sessions SET state=?, last_active_at=? WHERE state=?",
                (IDLE, stamp, RUNNING)).rowcount

    # ``target`` is a row dict (owner-scoped) or an owner-scoped key: a live id (``a2a:<skey>``)
    # or a bare skey. A wire handle is never a valid target here — it identifies no single owner.
    @staticmethod
    def _where(target: Any) -> tuple[str, tuple]:
        if isinstance(target, dict):
            return "skey=?", (str(target["skey"]),)
        key = str(target or "")
        key = key.removeprefix(LIVE_PREFIX)
        if len(key) != 32:
            raise ValueError("session target must be an owner-scoped row or key, not a bare handle")
        return "skey=?", (key,)

    def touch(self, target: Any, now: Optional[float] = None) -> None:
        stamp = now if now is not None else time.time()
        clause, params = self._where(target)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE a2a_sessions SET last_active_at=? WHERE {clause}", (stamp, *params))

    def set_state(self, target: Any, state: str, now: Optional[float] = None) -> bool:
        """Move a live row to ``state``; False when the row is already settled.

        A settle (close/expire) is terminal: nothing that was in flight for that session may move
        it again, so every state write is guarded ``state NOT IN ('closed','expired')`` rather than
        racing the reaper or another request.
        """
        stamp = now if now is not None else time.time()
        clause, params = self._where(target)
        with self._lock, self._conn:
            return self._conn.execute(
                f"UPDATE a2a_sessions SET state=?, last_active_at=? WHERE {clause} AND state NOT IN (?,?)",
                (state, stamp, *params, CLOSED, EXPIRED)).rowcount == 1

    def settle(self, target: Any, state: str, now: Optional[float] = None) -> None:
        """Mark a session closed/expired (terminal)."""
        stamp = now if now is not None else time.time()
        clause, params = self._where(target)
        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE a2a_sessions SET state=?, closed_at=?, last_active_at=? WHERE {clause}",
                (state, stamp, stamp, *params))

    def set_hermes_session(self, target: Any, session_id: str) -> None:
        clause, params = self._where(target)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE a2a_sessions SET hermes_session_id=? WHERE {clause}",
                               (str(session_id or ""), *params))

    def expire_due(self, limits: SessionLimits, now: Optional[float] = None,
                   *, peer: str = "", agent: Optional[str] = None) -> list[dict]:
        """Rows past ``idle_ttl`` (no run in progress) or ``max_lifetime``, moved to ``expired``.

        The same rule :meth:`SessionManager.resolve` applies on access: a run in progress is
        activity, so only ``max_lifetime`` retires it; idle time retires an idle row. With
        ``peer`` the scan is narrowed to that owner, which is what ``hermes.session.list`` uses:
        a list call must never expire (or purge) another caller's rows. ``agent`` narrows it
        further to one served-agent route — ``""`` is the root/default route, and only ``None``
        means "every route of this peer" (the owner-less sweep).
        """
        stamp = now if now is not None else time.time()
        sql = ("SELECT * FROM a2a_sessions WHERE state IN ('open','running','idle') AND "
               "(created_at + ? < ? OR (state <> 'running' AND last_active_at + ? < ?))")
        params: list[Any] = [limits.max_lifetime, stamp, limits.idle_ttl, stamp]
        if peer:
            sql += " AND peer=?"
            params.append(peer)
            if agent is not None:
                sql += " AND agent=?"
                params.append(agent)
        with self._lock:
            due = [dict(r) for r in self._conn.execute(sql, params).fetchall()]
            if due:
                with self._conn:
                    self._conn.executemany(
                        "UPDATE a2a_sessions SET state=?, closed_at=?, last_active_at=? WHERE skey=? "
                        "AND state NOT IN (?,?)",
                        [(EXPIRED, stamp, stamp, r["skey"], CLOSED, EXPIRED) for r in due])
        return due

    def purge(self, limits: SessionLimits, now: Optional[float] = None) -> list[dict]:
        """Delete settled rows past their mode's retention; returned so transcripts can go too."""
        stamp = now if now is not None else time.time()
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(
                "SELECT * FROM a2a_sessions WHERE state IN ('closed','expired') AND "
                "((mode=? AND closed_at + ? < ?) OR (mode<>? AND closed_at + ? < ?))",
                (MODE_EPHEMERAL, limits.retention_ephemeral, stamp,
                 MODE_EPHEMERAL, limits.retention_continual, stamp)).fetchall()]
            if rows:
                with self._conn:
                    self._conn.executemany("DELETE FROM a2a_sessions WHERE skey=?", [(r["skey"],) for r in rows])
                    # Requests are owner-scoped by peer: two peers may share a legacy handle.
                    self._conn.executemany("DELETE FROM a2a_requests WHERE peer=? AND handle=?",
                                           [(r["peer"], r["handle"]) for r in rows])
        return rows

    # -- idempotency --------------------------------------------------------------

    def _request(self, peer: str, agent: str, request_id: str) -> Optional[dict]:
        """The raw (peer, agent, requestId) row, inside or outside the window. Caller holds the lock."""
        row = self._conn.execute("SELECT * FROM a2a_requests WHERE peer=? AND agent=? AND request_id=?",
                                 (peer, str(agent or ""), request_id)).fetchone()
        return dict(row) if row is not None else None

    def claim_request(self, peer: str, agent: str, request_id: str, task_id: str, handle: str,
                      window: float = 0.0, now: Optional[float] = None) -> tuple[bool, Optional[dict]]:
        """Atomically claim ``(peer, agent route, requestId)`` for ``task_id`` before dispatch.

        The agent route is part of the key: one served agent's task must never answer a request id
        that a different route of the same peer sent. ``(True, row)`` means this caller owns the
        request and may dispatch. ``(False, row)`` carries the winner's row: the caller answers
        with that task id and never starts a second run. A claim older than ``window`` is replaced,
        so a retry after the window runs again.
        """
        stamp = now if now is not None else time.time()
        agent = str(agent or "")
        with self._lock, self._conn:
            won = self._conn.execute(
                "INSERT INTO a2a_requests (peer, agent, request_id, task_id, handle, created_at) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(peer, agent, request_id) DO NOTHING",
                (peer, agent, request_id, task_id, handle, stamp)).rowcount == 1
            row = self._request(peer, agent, request_id)
            if won or row is None:
                return won, row
            if stamp <= row["created_at"] + window:
                return False, row
            replaced = self._conn.execute(
                "UPDATE a2a_requests SET task_id=?, handle=?, state='', created_at=? "
                "WHERE peer=? AND agent=? AND request_id=? AND created_at=?",
                (task_id, handle, stamp, peer, agent, request_id, row["created_at"])).rowcount == 1
            return replaced, self._request(peer, agent, request_id)

    def lookup_request(self, peer: str, agent: str, request_id: str, window: float,
                       now: Optional[float] = None) -> Optional[dict]:
        """The row for this (peer, agent route, requestId) inside the idempotency window."""
        stamp = now if now is not None else time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM a2a_requests WHERE peer=? AND agent=? AND request_id=? AND created_at + ? >= ?",
                (peer, str(agent or ""), request_id, window, stamp)).fetchone()
        return dict(row) if row else None

    def note_request_state(self, task_id: str, state: str) -> None:
        """Remember a task's state so a replay after cache eviction still answers correctly."""
        with self._lock, self._conn:
            self._conn.execute("UPDATE a2a_requests SET state=? WHERE task_id=?", (state, task_id))

    def prune_requests(self, window: float, now: Optional[float] = None) -> int:
        stamp = now if now is not None else time.time()
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM a2a_requests WHERE created_at + ? < ?",
                                      (window, stamp)).rowcount


class SessionManager:
    """Lifecycle policy over one registry: resolution, modes, closing, reaping.

    ``cancel_run`` drops any A2A task still producing a reply for a session row; ``end_session``
    retires the Hermes session behind it. Both are adapter callbacks, so this module stays
    transport- and gateway-agnostic. Every lifecycle entry point takes a **row** (or its
    owner-scoped key), never a bare wire handle: the same handle can belong to two peers.
    """

    def __init__(self, limits: SessionLimits, registry: SessionRegistry, *, profile: str = "",
                 cancel_run: Optional[Callable[[dict], None]] = None,
                 end_session: Optional[Callable[[dict], bool]] = None,
                 on_sweep: Optional[Callable[[dict], None]] = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.limits = limits
        self.registry = registry
        self.profile = profile
        self._cancel_run = cancel_run or (lambda _row: None)
        self._end_session = end_session or (lambda _row: False)
        self._on_sweep = on_sweep
        self.clock = clock
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()
        # Live-task bookkeeping, per owner-scoped key: adapter-owned caches, rebuilt on restart.
        self._live_tasks: dict[str, set[str]] = {}
        self._lock = threading.RLock()
        self._started_at = self.clock()
        # Crash recovery: this process owns every live run, so a `running` row at construction is a
        # leftover from the previous process. Left alone it pins a session for max_lifetime and
        # counts against the per-peer cap; the boot reset is what makes "running" mean "in flight".
        registry.reset_running(self._started_at)

    # -- caches ---------------------------------------------------------------------

    @staticmethod
    def _cache_key(target: Any) -> str:
        """Owner-scoped cache key: a row's ``skey``, or a live id / skey. Never a bare handle."""
        if isinstance(target, dict):
            return str(target.get("skey") or "")
        return str(target or "").removeprefix(LIVE_PREFIX)

    def track_task(self, session: Any, task_id: str) -> None:
        key = self._cache_key(session)
        if not key:
            return
        with self._lock:
            self._live_tasks.setdefault(key, set()).add(task_id)

    def release_task(self, session: Any, task_id: str) -> None:
        key = self._cache_key(session)
        with self._lock:
            tasks = self._live_tasks.get(key)
            if tasks is not None:
                tasks.discard(task_id)
                if not tasks:
                    self._live_tasks.pop(key, None)

    def has_live_task(self, session: Any) -> bool:
        key = self._cache_key(session)
        with self._lock:
            return bool(key) and bool(self._live_tasks.get(key))

    def _forget(self, session: Any) -> None:
        """Evict the in-memory run caches for a session; durable rows outlive them by design."""
        with self._lock:
            self._live_tasks.pop(self._cache_key(session), None)

    # -- resolution -----------------------------------------------------------------

    def open(self, peer: str, agent: str, *, mode: Optional[str] = None, ttl: Optional[float] = None,
             handle: str = "") -> tuple[Optional[dict], Optional[str]]:
        """Create a session. ``(row, None)`` or ``(None, refusal-message)``.

        The per-peer cap is enforced inside :meth:`SessionRegistry.open`'s locked transaction —
        counting here and inserting there let N concurrent opens all pass the check.
        """
        mode = (mode or MODE_CONTINUAL).strip().lower()
        if mode not in MODES:
            return None, f"unsupported mode: {mode!r}"
        now = self.clock()
        lifetime = min(ttl, self.limits.max_lifetime) if ttl else self.limits.max_lifetime
        row, admitted = self.registry.open(peer=peer, agent=agent, profile=self.profile, mode=mode,
                                           handle=handle, now=now, lifetime=lifetime,
                                           max_live=self.limits.max_concurrent_per_peer)
        if not admitted or row is None:
            return None, LIMIT_REFUSAL
        return row, None

    def resolve(self, peer: str, agent: str, context_id: str, *, mode: Optional[str] = None,
                request_id: str = "") -> tuple[Optional[dict], Optional[str], bool]:
        """The session for an inbound send, creating it when the peer sent no ``contextId``.

        Returns ``(row, refusal, created)``. A foreign, closed, or already-due handle is refused the
        same way an unknown one is: the caller learns nothing about another peer's sessions.
        """
        context_id = str(context_id or "").strip()
        if context_id:
            if not is_server_handle(context_id) and self.limits.require_server_handles:
                return None, NOT_FOUND_REFUSAL, False
            row = self.registry.get(peer, agent, context_id)
            if row is None:
                if is_server_handle(context_id):
                    # A handle we never issued, or one owned by another peer/agent route.
                    return None, NOT_FOUND_REFUSAL, False
                # A legacy client-chosen id: first use registers it, namespaced to this owner and
                # continual (ADR-001), so two peers may use the same string independently.
                row, refusal = self.open(peer, agent, mode=MODE_CONTINUAL, handle=context_id)
                return row, refusal, row is not None
            if row["state"] in SETTLED_STATES:
                return None, NOT_FOUND_REFUSAL, False
            now = self.clock()
            if self._is_due(row, now):
                # The sweep has not reached it yet, but it is over: expire on access, never resume.
                self._expire(row, now)
                return None, NOT_FOUND_REFUSAL, False
            self.registry.touch(row, now)
            return row, None, False
        row, refusal = self.open(peer, agent, mode=mode or self.limits.default_mode)
        return row, refusal, row is not None

    def _is_due(self, row: dict, now: float) -> bool:
        """Past its lifetime, or idle past ``idle_ttl`` — the same rule :meth:`reap` sweeps on."""
        if now >= float(row["expires_at"]) or now >= float(row["created_at"]) + self.limits.max_lifetime:
            return True
        # A run in progress is activity even if its last recorded touch is older than the TTL.
        return row["state"] != RUNNING and now - float(row["last_active_at"]) > self.limits.idle_ttl

    def _expire(self, row: dict, now: Optional[float] = None) -> None:
        """Expire through the reap path: settle the row, cancel the run, retire the session."""
        self.registry.settle(row, EXPIRED, now if now is not None else self.clock())
        self._cancel_run(row)
        self._end_session(row)
        self._forget(row)

    def replay(self, peer: str, agent: str, request_id: str) -> Optional[dict]:
        """The task row for an already-seen (peer, agent route, requestId) inside the window."""
        if not request_id:
            return None
        return self.registry.lookup_request(peer, agent, request_id, self.limits.idempotency_window, self.clock())

    def claim_request(self, peer: str, agent: str, request_id: str, task_id: str,
                      handle: str) -> tuple[bool, Optional[dict]]:
        """Atomically claim (peer, agent route, requestId) for ``task_id`` *before* dispatching.

        ``(True, None)`` when there is nothing to claim (no requestId) or this caller won; the run
        may start. ``(False, row)`` when a concurrent retry already owns it: answer that task.
        """
        if not request_id:
            return True, None
        return self.registry.claim_request(peer, agent, request_id, task_id, handle,
                                           self.limits.idempotency_window, self.clock())

    def note_task_state(self, task_id: str, state: str) -> None:
        self.registry.note_request_state(task_id, state)

    # -- lifecycle ------------------------------------------------------------------

    def mark_running(self, session: Any) -> bool:
        """Promote a session to ``running`` before its run is dispatched.

        False when the session settled underneath the caller (closed or expired between ``resolve``
        and here): the send must be refused, not resurrect a dead session.
        """
        row = self._row(session)
        if row is None or row["state"] in SETTLED_STATES:
            return False
        return self.registry.set_state(row, RUNNING, self.clock())

    def finish(self, session: Any, task_state: str) -> None:
        """A run ended: keep the session (idle) or auto-close an ephemeral one.

        The caller releases the task *before* calling this. An ephemeral session with another run
        still in flight must not be closed here: closing cancels the sibling run, so the close has
        to wait until this was the session's last live task.
        """
        row = self._row(session)
        if row is None or row["state"] in SETTLED_STATES:
            return
        if (row["mode"] == MODE_EPHEMERAL and task_state in _CLOSING_TASK_STATES
                and not self.has_live_task(row)):
            self.close(row, state=CLOSED)
        else:
            self.registry.set_state(row, IDLE, self.clock())

    def close(self, session: Any, state: str = CLOSED) -> bool:
        """Cancel the in-flight run, retire the Hermes session, drop the in-memory caches.

        Idempotency entries are deliberately kept: a client that retries a send which already
        completed (the common case for an auto-closed ephemeral run) must get that task back
        rather than a second run. They are pruned by ``idempotency_window`` in :meth:`reap`.
        """
        row = self._row(session)
        if row is None:
            return False
        already = row["state"] in SETTLED_STATES
        self.registry.settle(row, state, self.clock())
        self._cancel_run(row)
        self._end_session(row)
        self._forget(row)
        return not already

    def close_owned(self, peer: str, agent: str, handle: str) -> Optional[bool]:
        """Close a session this owner holds; ``None`` when it is unknown, foreign, or already due."""
        row = self.registry.get(peer, agent, str(handle or "").strip())
        if row is None:
            return None
        if row["state"] not in SETTLED_STATES:
            now = self.clock()
            if self._is_due(row, now):
                self._expire(row, now)
                return None
        return self.close(row)

    def reap(self) -> dict[str, int]:
        """Lazy/periodic sweep: expire, purge, prune, and count orphans."""
        counts = {"expired": 0, "purged": 0, "orphaned": 0}
        now = self.clock()
        for row in self.registry.expire_due(self.limits, now):
            counts["expired"] += 1
            self._cancel_run(row)
            self._end_session(row)
            self._forget(row)
        for row in self.registry.purge(self.limits, now):
            counts["purged"] += 1
            self._purge_transcripts(row)
        counts["orphaned"] = sum(
            1 for row in self.registry.list_live()
            if row["state"] == RUNNING and not self.has_live_task(row)
            and float(row["created_at"]) >= self._started_at)
        self.registry.prune_requests(self.limits.idempotency_window, now)
        if self._on_sweep is not None:
            # Publish here, not in the loop: whoever sweeps owns the counters, and the thread is
            # the only caller in production — the counters used to die with the loop's local scope.
            try:
                self._on_sweep(counts)
            except Exception:
                logging.getLogger(__name__).debug("A2A: sweep counter publish failed", exc_info=True)
        return counts

    def expire_owned(self, peer: str, agent: Optional[str] = None) -> int:
        """Expire only this owner's due rows, on access.

        The owner is ``(peer, agent route)``: ``""`` is the root/default route, and only ``None``
        means "every route of this peer". Deliberately not :meth:`reap`: ``hermes.session.list``
        must not sweep — let alone purge — rows that belong to another peer or route.
        """
        now = self.clock()
        rows = self.registry.expire_due(self.limits, now, peer=peer, agent=agent)
        for row in rows:
            self._cancel_run(row)
            self._end_session(row)
            self._forget(row)
        return len(rows)

    def _purge_transcripts(self, row: dict) -> None:
        from . import protocol
        protocol.drop_conversation(row["handle"], peer=row["peer"], agent=row["agent"])

    def _row(self, session: Any) -> Optional[dict]:
        """The row for an already-loaded row, a live id (``a2a:<skey>``), or a bare skey.

        A wire handle is not a valid identity here: it names no single owner.
        """
        if isinstance(session, dict):
            return session
        key = self._cache_key(session)
        return self.registry.by_skey(key) if key else None

    # -- background sweep ------------------------------------------------------------

    def start(self) -> None:
        """Start the sweep thread. Idempotent while it is alive: a reconnect must not double-sweep."""
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="a2a-session-reaper", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the sweep thread and join it (bounded, so a wedged sweep cannot block shutdown)."""
        with self._thread_lock:
            thread, self._thread = self._thread, None
            self._stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self.limits.sweep_interval + 5.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.limits.sweep_interval):
            try:
                self.reap()
            except Exception:  # a bad sweep must never kill the adapter
                import logging
                logging.getLogger(__name__).debug("A2A: session sweep failed", exc_info=True)
