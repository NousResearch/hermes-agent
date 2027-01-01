"""Shared plumbing of the sqlite-v2 authority repositories: the transaction doors, the conversation key a turn lease is
keyed by, the compression relatives of a session, and the idle guard every handoff and runtime fence runs.

A turn lease is keyed by the conversation: the root reached by walking up continuation links while the parent was ended
by compression and the child is no ``tool`` or ``subagent`` row (a branch, delegation or reset child stands alone). The
walk reads each parent's end reason as it stands now. A session's compression relatives are the sessions one such edge
away, either direction, expanded to a fixed point. Each walk ends at a session it already visited, so a malformed cycle
cannot loop. The key walk has no length limit; the relatives walk is bounded by ``CHAIN_CAP`` steps.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterable, Optional, TypeVar

from persistence import AuthorityRefusal
from process_identity import holder_process_is_dead

from .. import sql_registry
from .._backend import translated
from .._lineage import CHAIN_CAP

__all__ = [
    "CONVERSATION_KEY_REASON", "LEDGER_PATIENCE_S", "compression_relatives", "conversation_key", "conversation_key_of",
    "idle_refusal", "read", "require_idle", "write",
]

T = TypeVar("T")

#: The lock wait of every ledger write and read (delegations, subagents, delivery obligations).
LEDGER_PATIENCE_S = 10.0

#: Sources whose children never continue a parent's conversation.
_STANDALONE_SOURCES = "('tool', 'subagent')"


def conversation_key_of(raw: str) -> str:
    """The conversation key of the id bound at ``raw`` as one scalar subquery: a recursive walk up its compression
    chain seeded by the session the id names (an id naming no session is its own seed; the seed is the stored id, so
    its text form is the row's), so a statement keyed by the conversation costs no separate resolve or walk. The CTE
    sits inside the subquery, so a keyed UPDATE still starts with ``UPDATE`` (sqlite3 reports a rowcount only for a
    statement that does). The walk's queue holds one session at a time, so its rows come in chain order and the last one
    is the root; UNION drops a session already visited, which ends a malformed cycle before it repeats. There is no
    length limit, as in the current store's ``_session_turn_lease_key_on_conn``: a cut walk would split the key."""
    return f"""(WITH RECURSIVE key_up(id) AS (
            SELECT COALESCE((SELECT ks.id FROM sessions ks WHERE ks.id = {raw}), {raw})
            UNION
            SELECT l.from_session_id FROM key_up
              CROSS JOIN links l ON l.session_id = key_up.id
              CROSS JOIN sessions c ON c.id = key_up.id
              CROSS JOIN sessions p ON p.id = l.from_session_id
            WHERE l.kind = 'continuation' AND p.end_reason = 'compression'
              AND c.created_via NOT IN {_STANDALONE_SOURCES})
        SELECT last_value(id) OVER () FROM key_up LIMIT 1)"""


#: The plan-gate reason of every statement embedding :func:`conversation_key_of`.
CONVERSATION_KEY_REASON = ("recursive walk up one compression chain by the links primary key, seeded by one primary-key "
                           "resolve; the queue holds the chain's sessions only, each once, so its scan is bounded by the "
                           "chain length")

_CONVERSATION_KEY = sql_registry.declare(
    "authority.conversation_key", "hot read",
    f"SELECT {conversation_key_of('?1')}",
    reason=CONVERSATION_KEY_REASON,
    expect="SEARCH l USING",
)

# Every session a chain of compression edges joins to the seeds (the JSON array), either direction, in one walk: each
# step goes up to the compression parent or down to the continuation children, never straight back to the session it
# came from (``prev``). UNION drops a step already taken, so walks that meet share the rest and a cycle ends. The steps
# are returned; ``compression_relatives`` follows them from the seeds, CHAIN_CAP rounds at most.
_COMPRESSION_RELATIVES = sql_registry.declare(
    "authority.compression_relatives", "hot read",
    f"""WITH RECURSIVE rel(id, prev) AS (
            SELECT j.value, NULL FROM json_each(?1) j
            UNION
            SELECT l.from_session_id, rel.id FROM rel
              CROSS JOIN links l ON l.session_id = rel.id
              CROSS JOIN sessions c ON c.id = l.session_id
              CROSS JOIN sessions p ON p.id = l.from_session_id
            WHERE l.kind = 'continuation' AND p.end_reason = 'compression'
              AND c.created_via NOT IN {_STANDALONE_SOURCES}
              AND l.from_session_id IS NOT rel.prev
            UNION
            SELECT l.session_id, rel.id FROM rel
              CROSS JOIN sessions p ON p.id = rel.id
              CROSS JOIN links l ON l.from_session_id = p.id AND l.kind = 'continuation'
              CROSS JOIN sessions c ON c.id = l.session_id
            WHERE p.end_reason = 'compression' AND c.created_via NOT IN {_STANDALONE_SOURCES}
              AND l.session_id IS NOT rel.prev)
        SELECT prev, id FROM rel WHERE prev IS NOT NULL""",
    reason="the json_each seed is the few lineage ids the caller holds; every step seeks links by primary key or "
           "links_from, so the queue and its final scan hold the seeds' compression chains only, each "
           "step once",
    expect="SEARCH l USING",
)

_LIVE_TURNS = sql_registry.declare(
    "authority.idle.turns", "hot read",
    "SELECT status FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status IN ('queued', 'started', 'unknown')",
)
_LIVE_RUNS = sql_registry.declare(
    "authority.idle.runs", "hot read",
    "SELECT status FROM runs WHERE session_id = ?1 AND status IN ('registered', 'running', 'unknown')",
)
_COMPRESSION_CLOSED = sql_registry.declare(
    "authority.idle.compression_closed", "hot read",
    "SELECT 1 FROM sessions WHERE id = ?1 AND ended_at IS NOT NULL AND end_reason = 'compression'",
)
_LEASE_HOLDER = sql_registry.declare(
    "authority.idle.lease", "hot read",
    "SELECT holder FROM leases WHERE session_id = ?1 AND resource = ?2 AND holder IS NOT NULL AND expires_at > ?3",
)


def read(store: Any, fn: Callable[[Any], T], *, patience_s: Optional[float] = None) -> T:
    """``fn(conn)`` on one pooled read connection of ``store``, the store's failures raised as the contract's."""
    with translated():
        with store.holder().read(patience_s=patience_s) as conn:
            return fn(conn)


def write(store: Any, fn: Callable[[Any], T], *, patience_s: Optional[float] = None) -> T:
    """``fn(conn)`` in one state.db write transaction of ``store``; the store's failures raised as the contract's."""
    with translated():
        holder = store.holder()
        if patience_s is None:
            return holder.write(fn)
        return holder.write(fn, patience_s=patience_s)


def conversation_key(conn: Any, session_id: str) -> str:
    """The conversation ``session_id`` belongs to (see the module docstring); an id naming no session is its own key.
    One statement: the session seek is the walk's seed."""
    if not session_id:
        return session_id
    row = conn.execute(_CONVERSATION_KEY, (session_id,)).fetchone()
    return row[0] if row and row[0] else session_id


def compression_relatives(conn: Any, session_ids: Iterable[str]) -> set[str]:
    """``session_ids`` with every session a chain of compression edges joins to them, either direction (one
    statement; none for no ids). ``storage_unavailable`` when CHAIN_CAP rounds of steps do not reach the end, as the
    current store's ``runtime_lineage`` refuses."""
    found = {sid for sid in session_ids if sid}
    if not found:
        return found
    steps: dict[str, list[str]] = {}
    for prev, sid in conn.execute(_COMPRESSION_RELATIVES, (json.dumps(sorted(found)),)).fetchall():
        steps.setdefault(prev, []).append(sid)
    frontier = set(found)
    for _ in range(CHAIN_CAP):
        frontier = {sid for prev in frontier for sid in steps.get(prev, ())} - found
        if not frontier:
            return found
        found |= frontier
    raise AuthorityRefusal("storage_unavailable")


def idle_refusal(conn: Any, session_ids: Iterable[str], *, now: Optional[float] = None) -> Optional[str]:
    """The reason durable work owns one of ``session_ids`` (checked in sorted order, each session's turns and runs
    first, then its leases): ``unknown_execution`` for an unknown turn or run, ``session_busy`` for a queued or started
    turn, a registered or running run, or a live turn lease (on the session's conversation key) or compression lock
    held by a process not provably dead; None when all are idle. A session compression closed holds no lease: its live
    successor carries it."""
    at = time.time() if now is None else now
    for sid in sorted(set(session_ids)):
        states = {row[0] for row in conn.execute(_LIVE_TURNS, (sid,)).fetchall()}
        states |= {row[0] for row in conn.execute(_LIVE_RUNS, (sid,)).fetchall()}
        if "unknown" in states:
            return "unknown_execution"
        if states:
            return "session_busy"
        if conn.execute(_COMPRESSION_CLOSED, (sid,)).fetchone() is not None:
            continue
        for key, resource in ((conversation_key(conn, sid), "turn"), (sid, "compaction")):
            row = conn.execute(_LEASE_HOLDER, (key, resource, at)).fetchone()
            if row is not None and not holder_process_is_dead(row[0]):
                return "session_busy"
    return None


def require_idle(conn: Any, session_ids: Iterable[str], *, now: Optional[float] = None) -> None:
    """Raise ``AuthorityRefusal`` with :func:`idle_refusal`'s reason when one of ``session_ids`` is busy."""
    reason = idle_refusal(conn, session_ids, now=now)
    if reason is not None:
        raise AuthorityRefusal(reason)
