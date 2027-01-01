"""Session id resolution and the continuation lineage .

A session id resolves through ``sessions`` alone. A session's lineage is its continuation chain
(``links.kind = 'continuation'``): the ancestors it continues, itself, and the descendants that continue it (each
session's oldest continuation child), oldest first. Both walks are recursive CTEs over the ``links`` primary key and
``links_from``. Each visits a session once, so a malformed cycle ends where it closes, and follows at most
:data:`CHAIN_CAP` steps. Every repository resolves ids and lineages through these two functions only.
"""

from __future__ import annotations

from typing import Any, Optional

from . import sql_registry

__all__ = ["CHAIN_CAP", "lineage_session_ids", "resolve_session_id"]

#: Steps a chain walk follows at most, the current store's bound: far above real chains (about 180 sessions).
CHAIN_CAP = 1000

_RESOLVE = sql_registry.declare(
    "lineage.resolve", "hot read",
    "SELECT id FROM sessions WHERE id = ?1 LIMIT 1",
)

# One statement, both directions: up the chain through links' primary key (the child is the key), down through
# links_from to each session's oldest continuation child. UNION drops a session already visited, which ends a malformed
# cycle; each walk's LIMIT counts its seed and CHAIN_CAP steps. A walk's queue holds one session at a time, so its rows
# come in chain order and their numbers are their positions; the caller drops repeated ids.
_LINEAGE = sql_registry.declare(
    "lineage.chain", "hot read",
    f"""WITH RECURSIVE
        up(id) AS (
            SELECT ?1
            UNION
            SELECT l.from_session_id FROM up CROSS JOIN links l ON l.session_id = up.id
            WHERE l.kind = 'continuation' AND l.from_session_id IS NOT NULL
            LIMIT {CHAIN_CAP + 1}),
        down(id) AS (
            SELECT ?1
            UNION
            SELECT l.session_id FROM down CROSS JOIN links l
              ON l.session_id = (SELECT o.session_id FROM links o WHERE o.from_session_id = down.id
                                 AND o.kind = 'continuation' ORDER BY o.created_at, o.session_id LIMIT 1)
            LIMIT {CHAIN_CAP + 1})
    SELECT id, pos FROM (
        SELECT id, -row_number() OVER () AS pos FROM up
        UNION ALL SELECT id, row_number() OVER () AS pos FROM down)
    ORDER BY pos""",
    reason="recursive walk of one continuation chain: the up and down queues hold the chain's sessions only, each "
           "once and at most CHAIN_CAP steps, so their scans and the final sort are bounded by the chain length; each "
           "oldest-child lookup walks links_from in (created_at, session_id) order, independent of sibling count",
    expect="SEARCH l USING",
)


def resolve_session_id(conn: Any, raw_id: str) -> Optional[str]:
    """``raw_id`` when it names a session, else None."""
    if not raw_id:
        return None
    row = conn.execute(_RESOLVE, (raw_id,)).fetchone()
    return row[0] if row else None


def lineage_session_ids(conn: Any, session_id: str) -> tuple[str, ...]:
    """``session_id``'s continuation lineage, oldest first; ``(session_id,)`` for a session in no chain. The id must
    already be resolved (``resolve_session_id``); an unknown id answers itself."""
    seen: set[str] = set()
    out: list[str] = []
    for sid, _pos in conn.execute(_LINEAGE, (session_id,)).fetchall():
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return tuple(out)
