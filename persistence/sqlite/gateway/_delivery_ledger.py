"""The SQLite ``CoordinationRepository`` verbs for delivery obligations, input links and reply receipts.

The ledger creates its own tables: before a verb's transaction, the table step runs on the store's writer outside any
transaction, once per writer connection. The sweeps take the owner probe as data and claim each row guarded on its
previous owner stamp."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Optional, TypeVar

from persistence.authority.coordination import (
    OBLIGATION_FLOOD_MARKER, OBLIGATION_MAX_ATTEMPTS, OBLIGATION_MAX_ROWS, OBLIGATION_RECONNECTED_MARKER,
    OBLIGATION_RETENTION_SECONDS, OBLIGATION_STALE_AFTER_SECONDS, ClaimedObligation, FailedObligationRow, OwnerStamp,
    RecordedOwner, RetryCandidate, RetryDue, flood_not_before, is_flood_error, is_peer_wait,
)
from sqlite_support import add_column_if_missing

from .._backend import translated

__all__ = ["LEDGER_PATIENCE_S", "DeliveryObligationVerbs"]

T = TypeVar("T")

# The lock wait, in seconds, of every write and read on the obligations table.
LEDGER_PATIENCE_S = 10.0


def _ensure_obligations_table(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS delivery_obligations (
            obligation_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            thread_id TEXT,
            content TEXT NOT NULL,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            last_error TEXT,
            adapter_profile TEXT,
            routing_metadata TEXT,
            output_payload TEXT
        )"""
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(delivery_obligations)")}
    for column in ("adapter_profile", "routing_metadata", "output_payload"):
        if column not in columns:
            add_column_if_missing(conn, "delivery_obligations", column, f"{column} TEXT")
    conn.execute("""CREATE TABLE IF NOT EXISTS delivery_input_links (
        session_key TEXT NOT NULL, inbound_id TEXT NOT NULL, obligation_id TEXT NOT NULL,
        PRIMARY KEY (session_key, inbound_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS delivery_receipts (
        obligation_id TEXT NOT NULL, message_id TEXT NOT NULL, PRIMARY KEY (obligation_id, message_id))""")
    conn.execute("CREATE INDEX IF NOT EXISTS delivery_receipt_message ON delivery_receipts(message_id)")


# Drops settled rows past retention, then trims settled rows toward the row cap.
# Undelivered obligations remain recoverable even when they exceed that target.
def _prune_unlocked(conn, now: float) -> None:
    """Retention DELETEs on the caller's open connection; must run inside the caller's transaction."""
    conn.execute(
        """DELETE FROM delivery_obligations
           WHERE state IN ('delivered', 'abandoned') AND updated_at < ?""", (now - OBLIGATION_RETENTION_SECONDS,))
    total = conn.execute("SELECT COUNT(*) FROM delivery_obligations").fetchone()[0]
    if total > OBLIGATION_MAX_ROWS:
        conn.execute(
            """DELETE FROM delivery_obligations WHERE obligation_id IN (
                 SELECT obligation_id FROM delivery_obligations
                 WHERE state IN ('delivered', 'abandoned')
                 ORDER BY CASE state
                            WHEN 'delivered' THEN 0
                            WHEN 'abandoned' THEN 1
                          END, updated_at ASC
                 LIMIT ?)""", (total - OBLIGATION_MAX_ROWS,))

    conn.execute("DELETE FROM delivery_receipts WHERE obligation_id NOT IN (SELECT obligation_id FROM delivery_obligations)")


def _claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts, profile, *,
                 needs_marker: bool, runtime: bool = False, flood: bool = False,
                 last_error: Optional[str] = None, routing_metadata: Optional[str] = None) -> ClaimedObligation:
    """A claimed row for redelivery. A marked row names its own cause: ``flood`` gets the flood marker at boot or at
    runtime, a ``runtime`` reconnect replay the reconnect marker, and a boot-recovered crash the caller's restart
    marker default (``marker`` None). ``last_error`` is the row's pre-claim error."""
    marker = OBLIGATION_FLOOD_MARKER if flood else (OBLIGATION_RECONNECTED_MARKER if runtime else None)
    return ClaimedObligation(
        obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id, thread_id=thread_id,
        content=content, needs_marker=needs_marker, marker=marker if needs_marker and marker else None,
        profile=profile, runtime_recovery=runtime, last_error=last_error or None, attempts=attempts + 1,
        routing_metadata=routing_metadata)


def _expected_profile(profile: Optional[str]) -> str:
    return "default" if not profile or profile == "default" else str(profile)


class DeliveryObligationVerbs:
    """The obligation verbs; the host class provides ``_ledger_write``, ``_ledger_read``, ``_ledger_probe_read`` and ``_ledger_setup``."""

    _ledger_write: Callable[..., Any]
    _ledger_read: Callable[..., Any]
    _ledger_probe_read: Callable[..., Any]
    _ledger_setup: Callable[..., Any]

    def _obligation_write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """``fn(conn)`` through ``_ledger_write``, after the table step."""
        self._ledger_setup(_ensure_obligations_table)
        return self._ledger_write(fn)

    def _obligation_read(self, read: Callable[[sqlite3.Connection], T]) -> T:
        """``read(conn)`` through ``_ledger_read``, after the table step."""
        self._ledger_setup(_ensure_obligations_table)
        return self._ledger_read(read)

    def record_delivery_obligation(
        self, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
        thread_id: Optional[str], content: str, adapter_profile: Optional[str] = None,
        owner: OwnerStamp, routing_metadata: Optional[str] = None, preserve_existing: bool = False,
        inbound_ids: Optional[list[str]] = None, output_payload: Optional[dict[str, Any]] = None,
        text_receipt_ids: Optional[list[str]] = None,
    ) -> bool:
        now, (pid, started) = time.time(), (owner.pid, owner.started_at)
        members = tuple(inbound_ids or ())
        encoded_payload = json.dumps(output_payload) if output_payload is not None else None

        def _do(conn: sqlite3.Connection) -> bool:
            for inbound_id in members:
                row = conn.execute(
                    "SELECT obligation_id FROM delivery_input_links WHERE session_key=? AND inbound_id=?",
                    (session_key, inbound_id),
                ).fetchone()
                if row and row[0] != obligation_id:
                    raise ValueError("input already belongs to another output")
            action = "IGNORE" if preserve_existing else "REPLACE"
            cursor = conn.execute(
                f"""INSERT OR {action} INTO delivery_obligations
                (obligation_id, session_key, platform, chat_id, thread_id, content, state, attempts,
                 created_at, updated_at, owner_pid, owner_started_at, adapter_profile, routing_metadata, output_payload)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?, ?, ?, ?, ?)""",
                (obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None,
                 content, now, now, pid, started, str(adapter_profile).strip() if adapter_profile else "default",
                 routing_metadata, encoded_payload),
            )
            conn.executemany(
                "INSERT OR IGNORE INTO delivery_input_links (session_key, inbound_id, obligation_id) VALUES (?, ?, ?)",
                ((session_key, inbound_id, obligation_id) for inbound_id in members),
            )
            if cursor.rowcount and text_receipt_ids is not None:
                self._record_component_receipt_unlocked(conn, obligation_id, None, text_receipt_ids)
            _prune_unlocked(conn, now)
            return bool(cursor.rowcount)

        with translated():
            return self._obligation_write(_do)

    def obligation_state(self, obligation_id: str) -> Optional[str]:
        if not obligation_id:
            return None
        with translated():
            row = self._obligation_read(lambda conn: conn.execute(
                "SELECT state FROM delivery_obligations WHERE obligation_id=?", (obligation_id,),
            ).fetchone())
        return str(row[0]) if row else None

    def inbound_transfer_state(self, session_key: str, inbound_id: str) -> Optional[str]:
        with translated():
            row = self._obligation_read(lambda conn: conn.execute(
                """SELECT COALESCE(o.state, 'transferred') FROM delivery_input_links i
                   LEFT JOIN delivery_obligations o ON o.obligation_id=i.obligation_id
                   WHERE i.session_key=? AND i.inbound_id=?""", (session_key, inbound_id),
            ).fetchone())
        return str(row[0]) if row else None

    def output_payload(self, obligation_id: str) -> Optional[dict[str, Any]]:
        with translated():
            row = self._obligation_read(lambda conn: conn.execute(
                "SELECT output_payload FROM delivery_obligations WHERE obligation_id=?", (obligation_id,),
            ).fetchone())
        return json.loads(row[0]) if row and row[0] else None

    def record_component_receipt(
        self, obligation_id: str, component: Optional[int] = None, message_ids: Optional[list[str]] = None,
    ) -> None:
        with translated():
            self._obligation_write(lambda conn: self._record_component_receipt_unlocked(
                conn, obligation_id, component, message_ids))

    @staticmethod
    def _record_component_receipt_unlocked(
        conn: sqlite3.Connection, obligation_id: str, component: Optional[int], message_ids: Optional[list[str]],
    ) -> None:
        row = conn.execute("SELECT output_payload FROM delivery_obligations WHERE obligation_id=?", (obligation_id,)).fetchone()
        if not row:
            return
        payload = json.loads(row[0]) if row[0] else None
        complete = True
        if payload is not None:
            if component is None:
                payload["text_complete"] = True
            else:
                payload["attachments"][component]["complete"] = True
            complete = payload["text_complete"] and all(item.get("complete", False) for item in payload["attachments"])
        for message_id in message_ids or []:
            if isinstance(message_id, (str, int)) and str(message_id):
                conn.execute("INSERT OR IGNORE INTO delivery_receipts VALUES (?, ?)", (obligation_id, str(message_id)))
        conn.execute(
            """UPDATE delivery_obligations
               SET output_payload=?, state=CASE WHEN ? THEN 'delivered' ELSE state END,
                   last_error=CASE WHEN ? THEN NULL ELSE last_error END, updated_at=?
               WHERE obligation_id=?""",
            (json.dumps(payload) if payload is not None else None, complete, complete, time.time(), obligation_id),
        )

    def resolve_reply_receipt(
        self, session_key: str, platform: str, chat_id: str, thread_id: Optional[str], message_id: str,
    ) -> Optional[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> Optional[dict[str, Any]]:
            rows = conn.execute("""SELECT o.obligation_id, o.state FROM delivery_receipts r
                JOIN delivery_obligations o ON o.obligation_id=r.obligation_id WHERE r.message_id=?
                AND o.session_key=? AND o.platform=? AND o.chat_id=? AND COALESCE(o.thread_id, '')=?""",
                (str(message_id), session_key, platform, str(chat_id), str(thread_id or ""))).fetchall()
            if len(rows) != 1:
                return None
            oid, state = rows[0]
            members = conn.execute("SELECT inbound_id FROM delivery_input_links WHERE obligation_id=? ORDER BY inbound_id", (oid,)).fetchall()
            return {"obligation_id": oid, "delivery_state": state, "inbound_ids": [row[0] for row in members]}
        with translated():
            return self._obligation_read(_read)

    def record_crash_left_reply(
        self, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
        thread_id: Optional[str], content: str, since: float, adapter_profile: Optional[str] = None,
        inbound_ids: Optional[list[str]] = None, output_payload: Optional[dict[str, Any]] = None,
        fallback_recovery_id: Optional[str] = None,
    ) -> None:
        """Prefer the persisted input links. A queued turn can repeat an earlier answer verbatim."""
        now = time.time()
        members = tuple(dict.fromkeys(inbound_ids or ()))

        def _do(conn):
            for inbound_id in members:
                if conn.execute(
                    "SELECT 1 FROM delivery_input_links WHERE session_key=? AND inbound_id=?",
                    (session_key, inbound_id),
                ).fetchone():
                    return
            if not members and conn.execute(
                """SELECT 1 FROM delivery_obligations WHERE session_key = ? AND (
                       json_extract(output_payload, '$.recovery_id') = ? OR
                       (created_at >= ? AND (
                           json_extract(output_payload, '$.recovery_id') = ? OR
                           (json_extract(output_payload, '$.recovery_id') IS NULL AND content = ?))))""",
                (session_key, obligation_id, since, fallback_recovery_id, content),
            ).fetchone():
                return
            cursor = conn.execute(
                """INSERT OR IGNORE INTO delivery_obligations
                   (obligation_id, session_key, platform, chat_id, thread_id,
                    content, state, attempts, created_at, updated_at,
                    owner_pid, owner_started_at, adapter_profile, output_payload)
                   VALUES (?, ?, ?, ?, ?, ?, 'attempting', 0, ?, ?, NULL, NULL, ?, ?)""",
                (obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None,
                 content, now, now, str(adapter_profile).strip() if adapter_profile else "default",
                 json.dumps(output_payload) if output_payload is not None else None))
            if cursor.rowcount:
                conn.executemany(
                    "INSERT INTO delivery_input_links (session_key, inbound_id, obligation_id) VALUES (?, ?, ?)",
                    ((session_key, inbound_id, obligation_id) for inbound_id in members),
                )
        with translated():
            self._obligation_write(_do)

    # Sets one row's state and error whatever its owner; the error keeps its first 500 characters.
    def _update_state(self, obligation_id: str, state: str, error: str = "") -> None:
        def _do(conn):
            conn.execute(
                """UPDATE delivery_obligations
                   SET state=?, updated_at=?, last_error=?
                   WHERE obligation_id=?""",
                (state, time.time(), error[:500] if error else None, obligation_id))
        with translated():
            self._obligation_write(_do)

    def mark_obligation_attempting(self, *, obligation_id: str) -> None:
        self._update_state(obligation_id, "attempting")

    def mark_obligation_delivered(self, *, obligation_id: str, message_ids: Optional[list[str]] = None) -> None:
        self.record_component_receipt(obligation_id, message_ids=message_ids)

    def mark_obligation_failed(self, *, obligation_id: str, error: str = '') -> None:
        self._update_state(obligation_id, "failed", error=error)

    def mark_obligation_abandoned(self, *, obligation_id: str, error: str = '') -> None:
        self._update_state(obligation_id, "abandoned", error=error)

    def release_runtime_obligation_claim(self, *, obligation_id: str, error: str = '', owner: OwnerStamp) -> bool:
        """Return an unsent runtime claim to ``failed`` without spending an attempt, fail-closed to the exact
        process instance and ``attempting`` state."""
        pid, started = owner.pid, owner.started_at
        if started is None:
            return False
        def _do(conn):
            cursor = conn.execute(
                """UPDATE delivery_obligations
                   SET state='failed', attempts=CASE
                           WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                       updated_at=?, last_error=?
                   WHERE obligation_id=? AND state='attempting'
                     AND owner_pid IS ? AND owner_started_at IS ?""",
                (time.time(), error[:500] if error else None, obligation_id, pid, started))
            return bool(cursor.rowcount)
        with translated():
            return self._obligation_write(_do)

    # The caller probes owner liveness and passes the dead owners as ``dead_owners``.
    def sweep_recoverable_obligations(self, *, now: Optional[float] = None,
                                      deliverable_platforms: Optional[frozenset[str]] = None,
                                      deliverable_targets: Optional[frozenset[tuple[str, str]]] = None,
                                      owner: OwnerStamp,
                                      dead_owners: frozenset[RecordedOwner]) -> tuple[ClaimedObligation, ...]:
        """Claim undelivered rows of dead owners: each claim re-stamps the owner, moves the row to ``attempting`` and
        spends an attempt, guarded on the previous owner stamp. Exhausted or stale rows become ``abandoned``; a
        flood row inside its wait is adopted without spending an attempt, and so is a row waiting for its peer to
        write, whether or not its platform is connected yet; other rows of a platform or target the caller cannot
        send on are left alone."""
        now, (pid, started) = now if now is not None else time.time(), (owner.pid, owner.started_at)
        def _do(conn):
            claimed: list[ClaimedObligation] = []
            rows = conn.execute(
                """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                          content, state, attempts, created_at,
                          owner_pid, owner_started_at, adapter_profile, last_error, updated_at, routing_metadata
                   FROM delivery_obligations
                   WHERE state IN ('pending', 'attempting', 'failed')"""
            ).fetchall()
            for (oid, session_key, platform, chat_id, thread_id, content, state, attempts, created_at,
                 owner_pid, owner_started_at, adapter_profile, last_error, updated_at, routing_metadata) in rows:
                if RecordedOwner(pid=owner_pid, started_at=owner_started_at) not in dead_owners:
                    continue  # a live gateway still owns this row
                if attempts >= OBLIGATION_MAX_ATTEMPTS or (now - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                    conn.execute(
                        """UPDATE delivery_obligations
                           SET state='abandoned', updated_at=? WHERE obligation_id=?""", (now, oid))
                    continue
                peer_wait = state == "failed" and is_peer_wait(last_error)
                if not peer_wait and (
                        (deliverable_platforms is not None and platform not in deliverable_platforms)
                        or (deliverable_targets is not None
                            and (platform, adapter_profile) not in deliverable_targets)):
                    continue  # no adapter this boot: claiming would spend an attempt on a no-op
                flood_row = state == "failed" and is_flood_error(last_error)
                not_before = flood_not_before(updated_at, last_error) if flood_row else None
                if peer_wait or (not_before is not None and now < not_before):
                    # Still inside the platform's wait: adopt the dead owner's row without spending an attempt.
                    cursor = conn.execute(
                        """UPDATE delivery_obligations
                           SET owner_pid=?, owner_started_at=?,
                               adapter_profile=COALESCE(adapter_profile, 'default')
                           WHERE obligation_id=? AND (owner_pid IS ? OR owner_pid=?)""",
                        (pid, started, oid, owner_pid, owner_pid))
                    if cursor.rowcount:
                        claimed.append(ClaimedObligation(
                            obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id,
                            thread_id=thread_id, content=content, profile=adapter_profile or "default",
                            attempts=attempts, adopted=True, not_before=not_before,
                            held_since=created_at if peer_wait else None))
                    continue
                # Every claim starts a send, so the row leaves 'pending'/'failed' for 'attempting' in the same CAS; a
                # claimed flood row also drops its stale refusal.
                cursor = conn.execute(
                    """UPDATE delivery_obligations
                       SET owner_pid=?, owner_started_at=?, attempts=attempts+1, updated_at=?,
                           adapter_profile=COALESCE(adapter_profile, 'default'), state='attempting',
                           last_error=CASE WHEN ? THEN NULL ELSE last_error END
                       WHERE obligation_id=? AND (owner_pid IS ? OR owner_pid=?)""",
                    (pid, started, now, 1 if flood_row else 0, oid, owner_pid, owner_pid))
                if cursor.rowcount:
                    # A never-claimed pending row was never sent: redeliver plainly; anything else carries a marker.
                    claimed.append(_claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts,
                                                adapter_profile or "default",
                                                needs_marker=state != "pending" or attempts > 0, flood=flood_row,
                                                last_error=last_error,
                                                routing_metadata=routing_metadata))
            return tuple(claimed)
        with translated():
            return self._obligation_write(_do)

    # The caller computes each row's deadline and passes it in ``due``; a row is claimed only while it is as the
    # candidate read saw it.
    def sweep_failed_obligations_for_runtime(self, platform: str, *, now: Optional[float] = None,
                                             profile: Optional[str] = None, owner: OwnerStamp,
                                             due: Sequence[RetryDue]) -> tuple[ClaimedObligation, ...]:
        """Claim this process's failed rows that are due for another send, for one adapter: only rows stamped to
        this exact process instance and profile, every update guarded by the prior owner stamp and ``failed``
        state. Claimed rows always carry a marker: the reconnect one, or the flood one."""
        now, (pid, started) = now if now is not None else time.time(), (owner.pid, owner.started_at)
        if started is None:  # PID alone cannot tell this process from a stale row left after PID reuse
            return ()
        expected_profile = _expected_profile(profile)
        def _do(conn):
            claimed: list[ClaimedObligation] = []
            rows = conn.execute(
                """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                          content, attempts, created_at, owner_pid,
                          owner_started_at, last_error, adapter_profile, updated_at, routing_metadata
                   FROM delivery_obligations
                   WHERE state='failed' AND platform=?""", (platform,)).fetchall()
            current = {row[0]: row for row in rows}
            for item in due:
                row = current.get(item.obligation_id)
                if row is None:
                    continue
                (oid, session_key, row_platform, chat_id, thread_id, content, attempts, created_at,
                 owner_pid, owner_started_at, last_error, adapter_profile, updated_at, routing_metadata) = row
                # Exact process-start matching prevents PID reuse from stealing work.
                if adapter_profile != expected_profile or owner_pid != pid or owner_started_at != started:
                    continue
                if (updated_at, last_error, attempts) != (item.updated_at, item.last_error, item.attempts):
                    continue  # changed since the candidate read
                owner_guard = (now, oid, owner_pid, owner_started_at)
                if item.drop or attempts >= OBLIGATION_MAX_ATTEMPTS or (now - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                    conn.execute(
                        """UPDATE delivery_obligations
                           SET state='abandoned', updated_at=?
                           WHERE obligation_id=? AND state='failed'
                             AND owner_pid IS ? AND owner_started_at IS ?""", owner_guard)
                    continue
                if now < item.not_before:
                    continue  # the platform's wait or the backoff has not passed
                # The claim clears the stale error: this is a fresh attempt.
                cursor = conn.execute(
                    """UPDATE delivery_obligations
                       SET state='attempting', attempts=attempts+1, updated_at=?, last_error=NULL
                       WHERE obligation_id=? AND state='failed'
                         AND owner_pid IS ? AND owner_started_at IS ?""", owner_guard)
                if cursor.rowcount:
                    claimed.append(_claimed_row(oid, session_key, row_platform, chat_id, thread_id, content,
                                                attempts, adapter_profile, needs_marker=True, runtime=True,
                                                flood=is_flood_error(last_error), last_error=last_error,
                                                routing_metadata=routing_metadata))
            return tuple(claimed)
        with translated():
            return self._obligation_write(_do)

    # The read behind the retry schedule; the caller aggregates it per adapter.
    def list_owned_failed_obligations(self, *, owner: OwnerStamp) -> tuple[FailedObligationRow, ...]:
        pid, started = owner.pid, owner.started_at
        if started is None:
            return ()
        def _read(conn):
            return conn.execute(
                """SELECT platform, adapter_profile, updated_at, last_error, attempts, created_at
                   FROM delivery_obligations
                   WHERE state='failed' AND owner_pid IS ? AND owner_started_at IS ?""", (pid, started)).fetchall()
        with translated():
            rows = self._obligation_read(_read)
        return tuple(FailedObligationRow(platform=platform, adapter_profile=adapter_profile, updated_at=updated_at,
                                         last_error=last_error, attempts=attempts, created_at=created_at)
                     for platform, adapter_profile, updated_at, last_error, attempts, created_at in rows)

    # The owner stamps of rows still awaiting delivery: pending, attempting or failed.
    def list_obligation_owners(self) -> frozenset[RecordedOwner]:
        def _read(conn):
            return conn.execute(
                """SELECT DISTINCT owner_pid, owner_started_at
                   FROM delivery_obligations
                   WHERE state IN ('pending', 'attempting', 'failed')""").fetchall()
        with translated():
            rows = self._obligation_read(_read)
        return frozenset(RecordedOwner(pid=pid, started_at=started) for pid, started in rows)

    # The candidate read of ``sweep_failed_obligations_for_runtime``, kept to this process instance and profile.
    def list_runtime_retry_candidates(self, platform: str, *, profile: Optional[str] = None,
                                      owner: OwnerStamp) -> tuple[RetryCandidate, ...]:
        pid, started = owner.pid, owner.started_at
        if started is None:
            return ()
        expected_profile = _expected_profile(profile)
        def _read(conn):
            return conn.execute(
                """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                          content, attempts, created_at, owner_pid,
                          owner_started_at, last_error, adapter_profile, updated_at
                   FROM delivery_obligations
                   WHERE state='failed' AND platform=?""", (platform,)).fetchall()
        with translated():
            rows = self._obligation_read(_read)
        return tuple(RetryCandidate(obligation_id=oid, updated_at=updated_at, last_error=last_error, attempts=attempts,
                                    session_key=session_key, chat_id=chat_id, created_at=created_at)
                     for (oid, session_key, _platform, chat_id, _thread_id, _content, attempts, created_at,
                          owner_pid, owner_started_at, last_error, adapter_profile, updated_at) in rows
                     if adapter_profile == expected_profile and owner_pid == pid and owner_started_at == started)

    # Non-creating probe read: sessions with an undelivered obligation, keeping the handle's own lock wait.
    def list_pending_obligation_sessions(self, *, turn_starts: Optional[Mapping[str, float]] = None) -> frozenset[str]:
        def _read(conn):
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_obligations'"
            ).fetchone():
                return ()
            return conn.execute(
                """SELECT session_key, created_at, last_error FROM delivery_obligations
                   WHERE state IN ('pending', 'attempting', 'failed')""").fetchall()
        with translated():
            rows = self._ledger_probe_read(_read)
        starts = turn_starts or {}
        return frozenset(key for key, created_at, last_error in rows
                         if not (is_peer_wait(last_error) and created_at < starts.get(key, 0.0)))
