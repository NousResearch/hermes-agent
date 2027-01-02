"""``sessions.turn_started_at``: when the turn now running on a conversation started, NULL while it is idle.

A turn the gateway owner claimed is timed by its admission (``session_admissions.started_at``, stamped in the
claim). The column mirrors that claim on the conversation's open rows, so a listing needs no ledger read. A turn
with no admission (an in-process agent) is timed by the start its own agent sends with each heartbeat: never by
"the first stamp since the column was empty", which after a crash would keep the dead turn's time. A started
claim always wins, so neither a heartbeat nor an agent that finishes before its claim settles moves the clock.

An ended row has no clock: the ``sessions_turn_clock_end`` trigger clears it with whichever write ends the row.
A write that clears an end stamp calls ``restore_turn_clock``: the turn may have outlived that stamp.
"""

from __future__ import annotations

from typing import Optional

from persistence.sqlite.conversation._store.local import local_conversation_ids
from persistence.sqlite.conversation._store.reply_clock import recompute, recompute_each
from persistence.sqlite.conversation._store.sql_common import _ANCESTORS_CTE, _CONTINUATION_EDGE_SQL
from session_rules.activity import ActivityProvenance, bound_activity_description, normalize_activity_provenance

_ANCESTORS_SQL = _ANCESTORS_CTE.format(seed="?") + " SELECT id FROM segment"
_CONTINUATIONS_SQL = (
    "WITH RECURSIVE segment(id) AS (SELECT ? UNION SELECT c.id FROM segment JOIN sessions p ON p.id = segment.id "
    f"JOIN sessions c ON c.parent_session_id = p.id WHERE {_CONTINUATION_EDGE_SQL}) SELECT id FROM segment")


def _conversation(conn, session_id: str, chain_sql: str) -> list[str]:
    ids = [session_id, *local_conversation_ids(conn, session_id)]
    ids.extend(row[0] for row in conn.execute(chain_sql, (session_id,)))
    return list(dict.fromkeys(ids))


def _running_claim_started_at(conn, session_id: str) -> Optional[float]:
    """The start of the claim now running on the conversation ``session_id`` is a segment of. The claim
    names the conversation's first row, while its agent stamps the current one."""
    ids = _conversation(conn, session_id, _ANCESTORS_SQL)
    return conn.execute(
        "SELECT MIN(started_at) FROM session_admissions WHERE status = 'started' "
        f"AND target_session_id IN ({','.join('?' * len(ids))})", ids).fetchone()[0]


def sync_turn_clock(conn, session_id: str) -> None:
    """In every transaction that moves an admission of ``session_id`` into or out of ``started``: the
    conversation's open rows read that claim's start, or no clock when none is left running."""
    ids = _conversation(conn, session_id, _CONTINUATIONS_SQL)
    conn.execute("UPDATE sessions SET turn_started_at = ? WHERE ended_at IS NULL AND id IN "
                 f"({','.join('?' * len(ids))})", (_running_claim_started_at(conn, session_id), *ids))
    recompute_each(conn, ids)


def restore_turn_clock(conn, session_id: str) -> None:
    """In the transaction that reopens ``session_id``: its row reads the running claim's start again. With no claim
    running it stays as it is: no clock on a row that had ended, the agent's own on one that was already open."""
    conn.execute("UPDATE sessions SET turn_started_at = COALESCE(?, turn_started_at) WHERE id = ? AND ended_at IS NULL",
                 (_running_claim_started_at(conn, session_id), session_id))
    recompute(conn, session_id)


def stamp_activity(conn, session_id: str, when: float, description: Optional[str], provenance: Optional[str],
                   turn_started_at: Optional[float] = None) -> None:
    """A heartbeat: the stamp and its labels when ``when`` is newer, and the clock of the turn that sent it
    (``turn_started_at`` None: sent outside a turn, the clock stays as it is)."""
    if turn_started_at is not None and (claimed := _running_claim_started_at(conn, session_id)) is not None:
        turn_started_at = claimed
    # A clock that starts now fences off every reply at or after it: re-derive the row's reply clock.
    current = (conn.execute("SELECT turn_started_at FROM sessions WHERE id = ?", (session_id,)).fetchone()
               if turn_started_at is not None else None)
    stamped = conn.execute(
        "UPDATE sessions SET last_activity_at = ?, last_activity_description = ?, last_activity_provenance = ?, "
        "turn_started_at = CASE WHEN ended_at IS NULL THEN COALESCE(?, turn_started_at) END "
        "WHERE id = ? AND (last_activity_at IS NULL OR last_activity_at < ?)",
        (when, bound_activity_description(description), normalize_activity_provenance(provenance).value,
         turn_started_at, session_id, when))
    # A clock that just started fences replies at or after it; a stamp that moved nothing needs no re-derivation.
    if stamped.rowcount and current is not None and current[0] != turn_started_at:
        recompute(conn, session_id)


def clear_activity(conn, session_id: str) -> None:
    """The agent's turn is over: drop its labels and its clock. ``last_activity_at`` stays."""
    row = conn.execute("SELECT turn_started_at FROM sessions WHERE id = ?", (session_id,)).fetchone()
    next_clock = _running_claim_started_at(conn, session_id)
    conn.execute(
        "UPDATE sessions SET last_activity_description = '', last_activity_provenance = ?, "
        "turn_started_at = CASE WHEN ended_at IS NULL THEN ? END WHERE id = ?",
        (ActivityProvenance.UNKNOWN.value, next_clock, session_id))
    # Only a clock that actually moved can change which replies count: this turn's own are no longer fenced.
    if row is not None and row[0] != next_clock:
        recompute(conn, session_id)
