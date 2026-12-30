"""The delivery-obligation verbs of the sqlite-v2 ``CoordinationRepository`` (``DeliveryObligationVerbs``): the
address-keyed rows of ``deliveries`` (``platform`` set, no subscription, no turn), each verb one ledger write or one
read on state.db.

An obligation's ``sending`` state is the contract's ``attempting``. Every statement names ``platform IS NOT NULL``, so
it reads and writes obligation rows only, through ``deliveries_obligations``. The sweeps take the owner probe as data
and claim each row guarded on its previous owner stamp.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from persistence.authority.coordination import (
    OBLIGATION_FLOOD_MARKER, OBLIGATION_MAX_ATTEMPTS, OBLIGATION_MAX_ROWS, OBLIGATION_RECONNECTED_MARKER,
    OBLIGATION_RETENTION_SECONDS, OBLIGATION_STALE_AFTER_SECONDS, ClaimedObligation, FailedObligationRow, OwnerStamp,
    RecordedOwner, RetryCandidate, RetryDue, flood_not_before, is_flood_error, is_peer_wait,
)

from .. import sql_registry
from ._shared import LEDGER_PATIENCE_S, read, write

__all__ = ["DeliveryObligationVerbs"]

_BOUNDED = ("the obligation rows are capped at OBLIGATION_MAX_ROWS by the prune every record runs, so a pass over "
            "them is bounded by that cap")

_RECORD = sql_registry.declare(
    "obligations.record", "hot write",
    """INSERT OR REPLACE INTO deliveries (id, session_key, platform, chat_id, thread_id, content, state, attempts,
                                          created_at, updated_at, owner_pid, owner_started_at, adapter_profile,
                                          routing_metadata)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'pending', 0, ?7, ?7, ?8, ?9, ?10, ?11)""",
)
_PRUNE_SETTLED = sql_registry.declare(
    "obligations.prune.settled", "maintenance",
    "DELETE FROM deliveries WHERE platform IS NOT NULL AND state IN ('delivered', 'abandoned') AND updated_at < ?1",
)
_COUNT = sql_registry.declare(
    "obligations.prune.count", "maintenance",
    "SELECT COUNT(*) FROM deliveries WHERE platform IS NOT NULL",
    reason="counts the obligation rows through their partial index: " + _BOUNDED,
    expect="deliveries_obligations",
)
_PRUNE_OVERFLOW = sql_registry.declare(
    "obligations.prune.overflow", "maintenance",
    """DELETE FROM deliveries WHERE id IN (
           SELECT id FROM deliveries WHERE platform IS NOT NULL
           ORDER BY CASE state WHEN 'delivered' THEN 0 WHEN 'abandoned' THEN 1 ELSE 2 END, updated_at
           LIMIT ?1 + 0)""",
    reason="orders the obligation rows (settled first) to drop the overflow: " + _BOUNDED,
    expect="deliveries_obligations",
)
_CRASH_LEFT = sql_registry.declare(
    "obligations.crash_left", "hot write",
    """INSERT OR IGNORE INTO deliveries (id, session_key, platform, chat_id, thread_id, content, state, attempts,
                                         created_at, updated_at, owner_pid, owner_started_at, adapter_profile)
       SELECT ?1, ?2, ?3, ?4, ?5, ?6, 'sending', 0, ?7, ?7, NULL, NULL, ?8
       WHERE NOT EXISTS (SELECT 1 FROM deliveries WHERE session_key = ?2 AND platform IS NOT NULL
                         AND content = ?6 AND created_at >= ?9)""",
)
_SET_STATE = sql_registry.declare(
    "obligations.set_state", "hot write",
    "UPDATE deliveries SET state = ?1, updated_at = ?2, last_error = ?3 WHERE id = ?4 AND platform IS NOT NULL",
)
_RELEASE = sql_registry.declare(
    "obligations.release_runtime_claim", "hot write",
    """UPDATE deliveries SET state = 'failed', attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
           updated_at = ?1, last_error = ?2
       WHERE id = ?3 AND platform IS NOT NULL AND state = 'sending' AND owner_pid IS ?4 AND owner_started_at IS ?5""",
)
_UNDELIVERED = sql_registry.declare(
    "obligations.undelivered", "maintenance",
    """SELECT id, session_key, platform, chat_id, thread_id, content, state, attempts, created_at, owner_pid,
              owner_started_at, adapter_profile, last_error, updated_at, routing_metadata
       FROM deliveries WHERE platform IS NOT NULL AND state IN ('pending', 'sending', 'failed')""",
)
_ABANDON = sql_registry.declare(
    "obligations.abandon", "maintenance",
    "UPDATE deliveries SET state = 'abandoned', updated_at = ?1 WHERE id = ?2 AND platform IS NOT NULL",
)
_ADOPT = sql_registry.declare(
    "obligations.adopt", "maintenance",
    """UPDATE deliveries SET owner_pid = ?1, owner_started_at = ?2, adapter_profile = COALESCE(adapter_profile, 'default')
       WHERE id = ?3 AND platform IS NOT NULL AND (owner_pid IS ?4 OR owner_pid = ?4)""",
)
_CLAIM = sql_registry.declare(
    "obligations.claim", "maintenance",
    """UPDATE deliveries SET owner_pid = ?1, owner_started_at = ?2, attempts = attempts + 1, updated_at = ?3,
           adapter_profile = COALESCE(adapter_profile, 'default'), state = 'sending',
           last_error = CASE WHEN ?4 THEN NULL ELSE last_error END
       WHERE id = ?5 AND platform IS NOT NULL AND (owner_pid IS ?6 OR owner_pid = ?6)""",
)
_FAILED_ON = sql_registry.declare(
    "obligations.failed_on_platform", "maintenance",
    """SELECT id, session_key, platform, chat_id, thread_id, content, attempts, created_at, owner_pid,
              owner_started_at, last_error, adapter_profile, updated_at, routing_metadata
       FROM deliveries WHERE platform IS NOT NULL AND state = 'failed' AND platform = ?1""",
)
_ABANDON_OWNED = sql_registry.declare(
    "obligations.abandon_owned", "maintenance",
    """UPDATE deliveries SET state = 'abandoned', updated_at = ?1
       WHERE id = ?2 AND platform IS NOT NULL AND state = 'failed' AND owner_pid IS ?3 AND owner_started_at IS ?4""",
)
_CLAIM_OWNED = sql_registry.declare(
    "obligations.claim_owned", "maintenance",
    """UPDATE deliveries SET state = 'sending', attempts = attempts + 1, updated_at = ?1, last_error = NULL
       WHERE id = ?2 AND platform IS NOT NULL AND state = 'failed' AND owner_pid IS ?3 AND owner_started_at IS ?4""",
)
_OWNED_FAILED = sql_registry.declare(
    "obligations.owned_failed", "maintenance",
    """SELECT platform, adapter_profile, updated_at, last_error, attempts, created_at FROM deliveries
       WHERE platform IS NOT NULL AND state = 'failed' AND owner_pid IS ?1 AND owner_started_at IS ?2""",
)
_OWNERS = sql_registry.declare(
    "obligations.owners", "maintenance",
    """SELECT DISTINCT owner_pid, owner_started_at FROM deliveries
       WHERE platform IS NOT NULL AND state IN ('pending', 'sending', 'failed')""",
    reason="the distinct owner stamps of the undelivered obligation rows: " + _BOUNDED,
    expect="deliveries_obligations",
)
_PENDING_SESSIONS = sql_registry.declare(
    "obligations.pending_sessions", "maintenance",
    """SELECT session_key, created_at, last_error FROM deliveries
       WHERE platform IS NOT NULL AND state IN ('pending', 'sending', 'failed')""",
)


def _prune(conn: Any, now: float) -> None:
    """Drop settled rows past retention, then the oldest rows over the row cap, settled ones first; on the caller's
    transaction."""
    conn.execute(_PRUNE_SETTLED, (now - OBLIGATION_RETENTION_SECONDS,))
    (total,) = conn.execute(_COUNT).fetchone()
    if total > OBLIGATION_MAX_ROWS:
        conn.execute(_PRUNE_OVERFLOW, (total - OBLIGATION_MAX_ROWS,))


def _claimed_row(oid: str, session_key: str, platform: str, chat_id: str, thread_id: Optional[str], content: str,
                 attempts: int, profile: str, *, needs_marker: bool, runtime: bool = False, flood: bool = False,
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


def _profile(adapter_profile: Optional[str]) -> str:
    return str(adapter_profile).strip() if adapter_profile else "default"


class DeliveryObligationVerbs:
    """The obligation verbs; the host class provides ``_store``."""

    _store: Any

    def _obligation_write(self, fn: Any) -> Any:
        return write(self._store, fn, patience_s=LEDGER_PATIENCE_S)

    def _obligation_read(self, fn: Any) -> Any:
        return read(self._store, fn, patience_s=LEDGER_PATIENCE_S)

    def record_delivery_obligation(self, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
                                   thread_id: Optional[str], content: str, adapter_profile: Optional[str] = None,
                                   owner: OwnerStamp, routing_metadata: Optional[str] = None) -> None:
        now = time.time()

        def _do(conn: Any) -> None:
            conn.execute(_RECORD, (obligation_id, session_key, platform, str(chat_id),
                                   str(thread_id) if thread_id else None, content, now, owner.pid, owner.started_at,
                                   _profile(adapter_profile), routing_metadata))
            _prune(conn, now)
        self._obligation_write(_do)

    def record_crash_left_reply(self, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
                                thread_id: Optional[str], content: str, since: float,
                                adapter_profile: Optional[str] = None) -> None:
        """Adopt a reply a killed process persisted but never ledgered: unowned and ``attempting``, a no-op when the
        same reply was ledgered since ``since``."""
        now = time.time()
        self._obligation_write(lambda conn: conn.execute(_CRASH_LEFT, (
            obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None, content, now,
            _profile(adapter_profile), since)))

    def _set_state(self, obligation_id: str, state: str, error: str = "") -> None:
        """One row's state and error whatever its owner; the error keeps its first 500 characters."""
        self._obligation_write(lambda conn: conn.execute(
            _SET_STATE, (state, time.time(), error[:500] if error else None, obligation_id)))

    def mark_obligation_attempting(self, *, obligation_id: str) -> None:
        self._set_state(obligation_id, "sending")

    def mark_obligation_delivered(self, *, obligation_id: str) -> None:
        self._set_state(obligation_id, "delivered")

    def mark_obligation_failed(self, *, obligation_id: str, error: str = '') -> None:
        self._set_state(obligation_id, "failed", error=error)

    def mark_obligation_abandoned(self, *, obligation_id: str, error: str = '') -> None:
        self._set_state(obligation_id, "abandoned", error=error)

    def release_runtime_obligation_claim(self, *, obligation_id: str, error: str = '', owner: OwnerStamp) -> bool:
        """Return an unsent runtime claim to ``failed`` without spending an attempt, fail-closed to the exact process
        instance and ``attempting`` state."""
        if owner.started_at is None:
            return False
        return bool(self._obligation_write(lambda conn: conn.execute(_RELEASE, (
            time.time(), error[:500] if error else None, obligation_id, owner.pid, owner.started_at)).rowcount))

    def sweep_recoverable_obligations(self, *, now: Optional[float] = None,
                                      deliverable_platforms: Optional[frozenset[str]] = None,
                                      deliverable_targets: Optional[frozenset[tuple[str, str]]] = None,
                                      owner: OwnerStamp,
                                      dead_owners: frozenset[RecordedOwner]) -> tuple[ClaimedObligation, ...]:
        """Claim undelivered rows of dead owners: each claim re-stamps the owner, moves the row to ``attempting`` and
        spends an attempt, guarded on the previous owner stamp. Exhausted or stale rows become ``abandoned``; a flood
        row inside its wait is adopted without spending an attempt; rows of a platform or target the caller cannot
        send on are left alone."""
        at = time.time() if now is None else now
        pid, started = owner.pid, owner.started_at
        if not dead_owners:
            return ()                                 # every row belongs to a live gateway: nothing to read or claim

        def actionable(row: Sequence[Any]) -> bool:
            """Whether the sweep would write ``row``: a dead owner's row it abandons, or one it may send on or adopt."""
            platform, state, attempts, created_at, owner_pid, owner_started_at, adapter_profile, last_error = (
                row[2], row[6], row[7], row[8], row[9], row[10], row[11], row[12])
            if RecordedOwner(pid=owner_pid, started_at=owner_started_at) not in dead_owners:
                return False
            if attempts >= OBLIGATION_MAX_ATTEMPTS or (at - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                return True
            if state == "failed" and is_peer_wait(last_error):
                return True
            return not ((deliverable_platforms is not None and platform not in deliverable_platforms)
                        or (deliverable_targets is not None and (platform, adapter_profile) not in deliverable_targets))
        # Read first on a pooled reader: the common sweep finds no dead owner's row and takes no writer. The write
        # re-reads the rows and every write in it stays guarded on the previous owner stamp.
        if not any(actionable(row) for row in self._obligation_read(
                lambda conn: conn.execute(_UNDELIVERED).fetchall())):
            return ()

        def _do(conn: Any) -> tuple[ClaimedObligation, ...]:
            claimed: list[ClaimedObligation] = []
            for (oid, session_key, platform, chat_id, thread_id, content, state, attempts, created_at, owner_pid,
                 owner_started_at, adapter_profile, last_error, updated_at,
                 routing_metadata) in conn.execute(_UNDELIVERED).fetchall():
                if RecordedOwner(pid=owner_pid, started_at=owner_started_at) not in dead_owners:
                    continue  # a live gateway still owns this row
                if attempts >= OBLIGATION_MAX_ATTEMPTS or (at - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                    conn.execute(_ABANDON, (at, oid))
                    continue
                peer_wait = state == "failed" and is_peer_wait(last_error)
                if not peer_wait and (
                        (deliverable_platforms is not None and platform not in deliverable_platforms)
                        or (deliverable_targets is not None
                            and (platform, adapter_profile) not in deliverable_targets)):
                    continue  # no adapter this boot: claiming would spend an attempt on a no-op
                flood_row = state == "failed" and is_flood_error(last_error)
                not_before = flood_not_before(updated_at, last_error) if flood_row else None
                if peer_wait or (not_before is not None and at < not_before):
                    # Still inside the platform's wait or waiting for peer: adopt without spending an attempt.
                    if conn.execute(_ADOPT, (pid, started, oid, owner_pid)).rowcount:
                        claimed.append(ClaimedObligation(
                            obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id,
                            thread_id=thread_id, content=content, profile=adapter_profile or "default",
                            attempts=attempts, adopted=True, not_before=not_before,
                            held_since=created_at if peer_wait else None))
                    continue
                # Every claim starts a send, so the row leaves 'pending'/'failed' for 'sending' in the same CAS; a
                # claimed flood row also drops its stale refusal.
                if conn.execute(_CLAIM, (pid, started, at, int(flood_row), oid, owner_pid)).rowcount:
                    # A never-claimed pending row was never sent: redeliver plainly; anything else carries a marker.
                    claimed.append(_claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts,
                                                adapter_profile or "default",
                                                needs_marker=state != "pending" or attempts > 0, flood=flood_row,
                                                last_error=last_error, routing_metadata=routing_metadata))
            return tuple(claimed)
        return self._obligation_write(_do)

    def sweep_failed_obligations_for_runtime(self, platform: str, *, now: Optional[float] = None,
                                             profile: Optional[str] = None, owner: OwnerStamp,
                                             due: Sequence[RetryDue]) -> tuple[ClaimedObligation, ...]:
        """Claim this process's failed rows that are due for another send, for one adapter: only rows stamped to this
        exact process instance and profile, every update guarded by the prior owner stamp and ``failed`` state.
        Claimed rows always carry a marker: the reconnect one, or the flood one."""
        at = time.time() if now is None else now
        pid, started = owner.pid, owner.started_at
        if started is None:  # PID alone cannot tell this process from a stale row left after PID reuse
            return ()
        expected_profile = _expected_profile(profile)

        def _do(conn: Any) -> tuple[ClaimedObligation, ...]:
            claimed: list[ClaimedObligation] = []
            current = {row[0]: row for row in conn.execute(_FAILED_ON, (platform,)).fetchall()}
            for item in due:
                row = current.get(item.obligation_id)
                if row is None:
                    continue
                (oid, session_key, row_platform, chat_id, thread_id, content, attempts, created_at, owner_pid,
                 owner_started_at, last_error, adapter_profile, updated_at, routing_metadata) = row
                # Exact process-start matching prevents PID reuse from stealing work.
                if adapter_profile != expected_profile or owner_pid != pid or owner_started_at != started:
                    continue
                if (updated_at, last_error, attempts) != (item.updated_at, item.last_error, item.attempts):
                    continue  # changed since the candidate read
                if item.drop or attempts >= OBLIGATION_MAX_ATTEMPTS or (at - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                    conn.execute(_ABANDON_OWNED, (at, oid, owner_pid, owner_started_at))
                    continue
                if at < item.not_before:
                    continue  # the platform's wait or the backoff has not passed
                # The claim clears the stale error: this is a fresh attempt.
                if conn.execute(_CLAIM_OWNED, (at, oid, owner_pid, owner_started_at)).rowcount:
                    claimed.append(_claimed_row(oid, session_key, row_platform, chat_id, thread_id, content,
                                                attempts, adapter_profile, needs_marker=True, runtime=True,
                                                flood=is_flood_error(last_error), last_error=last_error,
                                                routing_metadata=routing_metadata))
            return tuple(claimed)
        return self._obligation_write(_do)

    def list_owned_failed_obligations(self, *, owner: OwnerStamp) -> tuple[FailedObligationRow, ...]:
        if owner.started_at is None:
            return ()
        rows = self._obligation_read(
            lambda conn: conn.execute(_OWNED_FAILED, (owner.pid, owner.started_at)).fetchall())
        return tuple(FailedObligationRow(platform=platform, adapter_profile=adapter_profile, updated_at=updated_at,
                                         last_error=last_error, attempts=attempts, created_at=created_at)
                     for platform, adapter_profile, updated_at, last_error, attempts, created_at in rows)

    def list_obligation_owners(self) -> frozenset[RecordedOwner]:
        rows = self._obligation_read(lambda conn: conn.execute(_OWNERS).fetchall())
        return frozenset(RecordedOwner(pid=pid, started_at=started) for pid, started in rows)

    def list_runtime_retry_candidates(self, platform: str, *, profile: Optional[str] = None,
                                      owner: OwnerStamp) -> tuple[RetryCandidate, ...]:
        if owner.started_at is None:
            return ()
        expected_profile = _expected_profile(profile)
        rows = self._obligation_read(lambda conn: conn.execute(_FAILED_ON, (platform,)).fetchall())
        return tuple(RetryCandidate(obligation_id=oid, updated_at=updated_at, last_error=last_error, attempts=attempts,
                                    session_key=session_key, chat_id=chat_id, created_at=created_at)
                     for (oid, session_key, _platform, chat_id, _thread, _content, attempts, created_at, owner_pid,
                          owner_started_at, last_error, adapter_profile, updated_at, _routing) in rows
                     if adapter_profile == expected_profile and owner_pid == owner.pid
                     and owner_started_at == owner.started_at)

    def list_pending_obligation_sessions(self, *, turn_starts: Optional[Mapping[str, float]] = None) -> frozenset[str]:
        """The distinct session keys with an obligation ``pending``, ``attempting`` or ``failed``; the obligation rows
        live in ``deliveries``, which every v2 store holds. The probe keeps the handle's own lock wait, not the
        ledgers'."""
        rows = read(self._store, lambda conn: conn.execute(_PENDING_SESSIONS).fetchall())
        starts = turn_starts or {}
        return frozenset(key for key, created_at, last_error in rows
                         if not (is_peer_wait(last_error) and created_at < starts.get(key, 0.0)))
