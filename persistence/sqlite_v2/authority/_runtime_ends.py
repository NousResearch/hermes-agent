"""The store-wide epoch, the pending viewer closes, the two ledger-gated ends and the retirement reads of the
sqlite-v2 runtime authority, each on the caller's connection.

A pending viewer close is the ``viewer_close_record`` (with ``viewer_closed_at``) of the session's ``session_runtime``
row; the ``session_runtime_close`` partial index holds exactly the rows carrying one. A retired id is the
``retired_session`` receipt at ``retired_session:<id>`` (``expiring`` for a sweep's marker); a retired turn's identity
is its ``turn_tombstone`` receipt, found by the session's ``receipts_session`` range.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .. import sql_registry
from ..conversation._session_rows import read_rows
from ..conversation._session_writes import RESET_END_REASONS, advance_peer_generation, is_retired
from ..conversation.sessions import _END
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._local import local_lineage_owner
from ._runtime_compat import activate_for_running_build
from ._runtime_core import check_epoch, current_epoch

__all__ = [
    "archived", "begin_epoch", "end_after_settlement", "end_unless_ledger_busy", "expiring_retirements", "forget_close",
    "forget_finished_closes", "generation_row", "holds_tombstone", "pending_status", "require_profile_owned", "retired",
    "set_ownership_check", "store_close", "stored_close", "stored_closes",
]

#: The injected profile-ownership check ``begin_epoch`` runs (``check(store_dir)`` raises
#: ``AuthorityRefusal('ownership_conflict', field='runtime_epoch')`` while another process owns the profile). The
#: application wires it; a provider without one has no owner to fence out and never refuses.
_ownership_check: list[Optional[Callable[[Path], None]]] = [None]

# The next epoch is one past the newest (read in the same write); a VALUES insert keeps the parent-key check off the
# tables that reference epochs.
_NEXT_EPOCH = sql_registry.declare(
    "runtime.epoch.next", "admin", "INSERT INTO epochs(epoch, instance_id, started_at) VALUES (?1, ?2, ?3)",
)
_STORE_CLOSE = sql_registry.declare(
    "runtime.close.store", "hot write",
    """INSERT INTO session_runtime(session_id, viewer_close_record, viewer_closed_at, updated_at) VALUES (?1, ?2, ?3, ?3)
    ON CONFLICT(session_id) DO UPDATE SET viewer_close_record = excluded.viewer_close_record,
        viewer_closed_at = excluded.viewer_closed_at, updated_at = excluded.updated_at""",
)
_FORGET_CLOSE = sql_registry.declare(
    "runtime.close.forget", "hot write",
    """UPDATE session_runtime SET viewer_close_record = NULL, viewer_closed_at = NULL, updated_at = ?3
    WHERE session_id = ?1 AND viewer_close_record = ?2""",
)
_CLOSE = sql_registry.declare(
    "runtime.close", "user read", "SELECT r.viewer_close_record FROM session_runtime r WHERE r.session_id = ?1",
)
_CLOSES = sql_registry.declare(
    "runtime.closes", "maintenance",
    """SELECT session_id, viewer_close_record FROM session_runtime INDEXED BY session_runtime_close
    WHERE viewer_close_record IS NOT NULL ORDER BY session_id""",
    reason="every stored close: the session_runtime_close partial index holds exactly the rows carrying one, in "
           "session_id order",
    expect="SCAN session_runtime USING INDEX session_runtime_close",
)
# The stored closes boot would restore a session for only to forget them: the close's local receipt decodes and names
# a target row that is ended (not by compression), the session has no queued, started or unknown turn, and neither it
# nor that row a live run. A receipt that does not decode names no row, so its close stays.
_FORGET_FINISHED = sql_registry.declare(
    "runtime.close.forget_finished", "maintenance",
    """UPDATE session_runtime SET viewer_close_record = NULL, viewer_closed_at = NULL, updated_at = ?1
    WHERE session_id IN (
        SELECT c.session_id FROM session_runtime c INDEXED BY session_runtime_close
        CROSS JOIN receipts r ON r.key = 'create:' || c.session_id AND r.kind = 'create'
        CROSS JOIN sessions s
            ON s.id = r.r_target
        WHERE c.viewer_close_record IS NOT NULL AND s.ended_at IS NOT NULL
          AND COALESCE(s.end_reason, '') != 'compression'
          AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.session_id = c.session_id AND t.status != 'terminal'
                          AND t.status IN ('queued', 'started', 'unknown'))
          AND NOT EXISTS (SELECT 1 FROM runs w WHERE w.session_id IN (c.session_id, s.id)
                          AND w.status IN ('registered', 'running', 'unknown')))""",
    reason="the stored closes only (the session_runtime_close partial index); each joins its creation receipt and "
           "target row by primary key and probes the live ledger by index",
    expect="SCAN c USING INDEX session_runtime_close",
)
# The status of an unsettled turn or a live run on one session id.
_PENDING = sql_registry.declare(
    "runtime.pending", "hot read",
    """SELECT t.status FROM turns t WHERE t.session_id = ?1 AND t.status != 'terminal'
    UNION ALL SELECT r.status FROM runs r WHERE r.session_id = ?1 AND r.status IN ('registered', 'running', 'unknown')
    LIMIT 1""",
)
_ORIGIN_CHAT = sql_registry.declare(
    "runtime.origin_chat", "hot read", "SELECT o.chat_id FROM session_origins o WHERE o.session_id = ?1",
)
# One conditional end: the epoch is current, the session's runtime generation is ?4, the admission is terminal on this
# session at (generation, admission epoch) and nothing on the session is unsettled.
_END_SETTLED = sql_registry.declare(
    "runtime.end_settled", "hot write",
    """UPDATE sessions SET ended_at = ?2, end_reason = ?3
    WHERE id = ?1 AND ended_at IS NULL
      AND COALESCE((SELECT l.generation FROM leases l WHERE l.session_id = ?1 AND l.resource = 'turn'), 0) = ?4
      AND (SELECT MAX(epoch) FROM epochs) = ?5
      AND EXISTS (SELECT 1 FROM turns t WHERE t.id = ?6 AND t.session_id = ?1 AND t.status = 'terminal'
                  AND t.generation = ?4 AND t.owner_epoch = ?7)
      AND NOT EXISTS (SELECT 1 FROM turns q WHERE q.session_id = ?1 AND q.status != 'terminal')""",
)
_TOMBSTONE = sql_registry.declare(
    "runtime.tombstone", "hot read",
    """SELECT 1 FROM receipts INDEXED BY receipts_session
    WHERE session_id = ?1 AND kind = 'turn_tombstone' AND principal_id = ?2 AND request_id = ?3 LIMIT 1""",
)
_GENERATION_ROW = sql_registry.declare(
    "runtime.generation_row", "hot read",
    """SELECT s.title, o.source, v.archived IS NOT NULL FROM sessions s
    LEFT JOIN session_origins o ON o.session_id = s.id
    LEFT JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id
    WHERE s.id = ?1""",
)
_ARCHIVED = sql_registry.declare(
    "runtime.archived", "hot read",
    """SELECT v.archived IS NOT NULL FROM sessions s
    CROSS JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id
    WHERE s.id = ?1""",
)
_EXPIRING = sql_registry.declare(
    "runtime.expiring", "maintenance",
    """SELECT substr(key, 17) FROM receipts
    WHERE key IN (SELECT 'retired_session:' || value FROM json_each(?1)) AND kind = 'retired_session' AND expiring = 1""",
    reason="one primary-key seek per asked id (the caller's JSON array)",
    expect="SEARCH receipts USING",
)


def set_ownership_check(check: Optional[Callable[[Path], None]]) -> None:
    """Install (or, with None, remove) the profile-ownership check ``begin_epoch`` runs on the store's directory."""
    _ownership_check[0] = check


def require_profile_owned(store_path: Path) -> None:
    """Run the installed ownership check on the store's directory (a bump is a takeover of the profile)."""
    check = _ownership_check[0]
    if check is not None:
        check(Path(store_path).parent)


def begin_epoch(conn: Any, instance_id: str) -> int:
    """Append the next owner epoch. The takeover activates the store's saved state: inside the same write, before
    the epoch, this build must read every saved-state feature the store declares, else ``IncompatibleSavedState``
    rolls the write back with the epoch and the store unchanged (main 6b94e1f2f70)."""
    activate_for_running_build(conn)
    epoch = (current_epoch(conn) or 0) + 1
    conn.execute(_NEXT_EPOCH, (epoch, instance_id, time.time()))
    return epoch


# ── viewer closes ────────────────────────────────────────────────────────


def store_close(conn: Any, epoch: int, session_id: str, record: str) -> None:
    check_epoch(conn, epoch)
    conn.execute(_STORE_CLOSE, (session_id, record, time.time()))


def forget_close(conn: Any, epoch: int, session_id: str, record: str) -> bool:
    check_epoch(conn, epoch)
    return bool(conn.execute(_FORGET_CLOSE, (session_id, record, time.time())).rowcount)


def forget_finished_closes(conn: Any, epoch: int) -> int:
    check_epoch(conn, epoch)
    return int(conn.execute(_FORGET_FINISHED, (time.time(),)).rowcount or 0)


def stored_close(conn: Any, session_id: str) -> Optional[str]:
    row = conn.execute(_CLOSE, (session_id,)).fetchone()
    return None if row is None else row[0]


def stored_closes(conn: Any) -> list[tuple[str, str]]:
    return [(row[0], row[1]) for row in conn.execute(_CLOSES).fetchall()]


# ── the ledger-gated ends ────────────────────────────────────────────────


def pending_status(conn: Any, session_id: str) -> Optional[str]:
    row = conn.execute(_PENDING, (session_id,)).fetchone()
    return None if row is None else row[0]


def _ended(conn: Any, session_id: str, reason: str, now: float) -> None:
    """After the row ended: the peer's next conversation generation when ``reason`` is a reset boundary."""
    if reason in RESET_END_REASONS:
        found = read_rows(conn, [session_id])
        if found:
            advance_peer_generation(conn, found[0], reason, now)


def end_unless_ledger_busy(conn: Any, session_id: str, session_key: Optional[str], end_reason: str) -> bool:
    """End the row unless the ledger holds work for the id, the key, the row's ``local-`` chat id or its local owner;
    True when ended now, already ended, or absent."""
    ids = {session_id, str(session_key or "")}
    chat = conn.execute(_ORIGIN_CHAT, (session_id,)).fetchone()
    if chat is not None and str(chat[0] or "").startswith("local-"):
        ids.add(str(chat[0]))
    ids.add(local_lineage_owner(conn, session_id))
    if any(pending_status(conn, sid) is not None for sid in sorted(filter(None, ids))):
        return False
    now = time.time()
    if conn.execute(_END, (session_id, now, end_reason)).rowcount:
        bump_session_projection_revision(conn)
        _ended(conn, session_id, end_reason, now)
    return True


def end_after_settlement(conn: Any, *, epoch: int, session_id: str, admission_id: str, generation: int,
                         admission_epoch: int, reason: str) -> bool:
    now = time.time()
    if not conn.execute(_END_SETTLED, (session_id, now, reason, generation, epoch, admission_id,
                                       admission_epoch)).rowcount:
        return False
    bump_session_projection_revision(conn)
    _ended(conn, session_id, reason, now)
    return True


# ── retirement reads ─────────────────────────────────────────────────────


def retired(conn: Any, session_id: str) -> bool:
    return is_retired(conn, session_id)


def holds_tombstone(conn: Any, session_id: str, principal_id: str, request_id: str) -> bool:
    return conn.execute(_TOMBSTONE, (session_id, principal_id, request_id)).fetchone() is not None


def archived(conn: Any, session_id: str) -> bool:
    """Whether the session ``session_id`` names is archived on its owner's view."""
    row = conn.execute(_ARCHIVED, (session_id,)).fetchone()
    return bool(row is not None and row[0])


def generation_row(conn: Any, session_id: str) -> Optional[tuple[Optional[str], Optional[str], bool]]:
    row = conn.execute(_GENERATION_ROW, (session_id,)).fetchone()
    return None if row is None else (row[0], row[1], bool(row[2]))


def expiring_retirements(conn: Any, session_ids: Sequence[str]) -> set[str]:
    return {row[0] for row in conn.execute(_EXPIRING, (json.dumps([str(s) for s in session_ids]),)).fetchall()}
