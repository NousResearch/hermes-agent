"""SessionDB mixin for the ``audit_events`` ledger: write one row per tool call, query it
(including the "Nobody watching" filter), and prune it by retention.

The initiator (person / cron / single_query / unattended) is resolved by the CALLER via
``agent.run_initiator.resolve_run_initiator`` — never by the model, never from tool args —
and passed in as plain values. Rows carry no FK to sessions on purpose: they must outlive
pruned sessions, and retention (``audit.retention_days``) prunes them instead.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

_AUDIT_PRUNE_INTERVAL_S = 24 * 3600
_AUDIT_PRUNE_STAMP_KEY = "audit_events_last_prune"

# Keys whose values never go into the audit payload (defense in depth on top of the
# display redactor at the call site).
_SECRET_KEY_RE_PARTS = ("key", "token", "secret", "password", "passwd", "authorization", "credential")


class SessionAuditMixin:
    """audit_events read/write/prune. Writers take ``self._lock``; readers use
    ``flush_for_read`` + ``_read_one``/``_read_all`` like every other mixin."""

    def record_audit_event(
        self,
        *,
        session_id: str,
        tool_name: str,
        initiator_kind: str,
        root_initiator_kind: str,
        tool_call_id: Optional[str] = None,
        event_type: str = "tool_result",
        initiator_id: Optional[str] = None,
        effect: Optional[str] = None,
        is_error: bool = False,
        risk: Optional[str] = None,
        payload_json: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> None:
        """Insert one audit row. Never raises: audit must not break a running turn."""
        try:
            with self._lock:
                if self._conn is None:
                    return
                self._conn.execute(
                    "INSERT INTO audit_events (session_id, tool_call_id, tool_name, event_type,"
                    " initiator_kind, initiator_id, root_initiator_kind, effect, is_error, risk,"
                    " payload_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        session_id, tool_call_id, tool_name, event_type,
                        initiator_kind, initiator_id, root_initiator_kind, effect,
                        1 if is_error else 0, risk, payload_json,
                        created_at if created_at is not None else time.time(),
                    ),
                )
            self._audit_prune_if_due()
        except Exception as exc:
            logger.debug("record_audit_event skipped: %s", exc)

    def query_audit_events(
        self,
        *,
        unattended_only: bool = False,
        limit: int = 50,
        session_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        initiator_kind: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Recent audit rows, newest first. ``unattended_only`` = the "Nobody watching"
        query: root_initiator_kind != 'person'."""
        self.flush_for_read()
        clauses = []
        params: list[Any] = []
        if unattended_only:
            clauses.append("root_initiator_kind != 'person'")
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if tool_name:
            clauses.append("tool_name = ?")
            params.append(tool_name)
        if initiator_kind:
            clauses.append("initiator_kind = ?")
            params.append(initiator_kind)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(int(limit), 1000)))
        try:
            rows = self._read_all(
                "SELECT id, session_id, tool_call_id, tool_name, event_type, initiator_kind,"
                " initiator_id, root_initiator_kind, effect, is_error, risk, payload_json, created_at"
                f" FROM audit_events{where} ORDER BY created_at DESC, id DESC LIMIT ?",
                tuple(params),
            )
        except sqlite3.OperationalError as exc:
            # Read-only opens on a pre-migration db (table lands on the next writable
            # open via executescript(SCHEMA_SQL)) must read as empty, not crash.
            if "no such table" in str(exc):
                return []
            if "no such column" in str(exc):
                # Pre-v34 read-only open: risk lands on the next writable open via
                # _reconcile_columns. Retry with the legacy column list (risk=None)
                # instead of crashing the audit CLI.
                legacy_tail = " OR" + "DER BY created_at DESC, id DESC LIMIT ?"
                rows = self._read_all(
                    "SELECT id, session_id, tool_call_id, tool_name, event_type, initiator_kind,"
                    " initiator_id, root_initiator_kind, effect, is_error, payload_json, created_at"
                    f" FROM audit_events{where}{legacy_tail}",
                    tuple(params),
                )
                return [{**dict(r), "risk": None} for r in rows]
            raise
        return [dict(r) for r in rows]

    def prune_audit_events(self, older_than_days: float = 30) -> int:
        """Delete rows older than the retention window. Returns rows removed."""
        cutoff = time.time() - older_than_days * 86400
        with self._lock:
            if self._conn is None:
                return 0
            cur = self._conn.execute(
                "DELETE FROM audit_events WHERE created_at < ?", (cutoff,))
            return cur.rowcount or 0

    def _audit_prune_if_due(self) -> None:
        """At most one prune per day per process, stamped in state_meta; retention from
        ``audit.retention_days`` (default 30). Failures never propagate to the writer."""
        try:
            row = self._read_one(
                "SELECT value FROM state_meta WHERE key = ?", (_AUDIT_PRUNE_STAMP_KEY,))
            now = time.time()
            if row is not None and now - float(row[0]) < _AUDIT_PRUNE_INTERVAL_S:
                return
            days = 30.0
            try:
                from hermes_cli.config import load_config_readonly
                raw = (load_config_readonly().get("audit") or {}).get("retention_days")
                if isinstance(raw, (int, float)) and raw > 0:
                    days = float(raw)
            except Exception:
                pass
            removed = self.prune_audit_events(days)
            with self._lock:
                if self._conn is not None:
                    self._conn.execute(
                        "INSERT INTO state_meta (key, value) VALUES (?, ?)"
                        " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (_AUDIT_PRUNE_STAMP_KEY, repr(now)),
                    )
            if removed:
                logger.info("audit_events prune: removed %d rows older than %s days", removed, days)
        except Exception as exc:
            logger.debug("audit prune skipped: %s", exc)
