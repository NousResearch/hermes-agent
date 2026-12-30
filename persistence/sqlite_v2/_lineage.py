"""Session id resolution and the continuation lineage .

A session id resolves through ``sessions`` alone. A session's lineage is its continuation chain
(``links.kind = 'continuation'``): the ancestors it continues, itself, and the descendants that continue it (each
session's oldest continuation child), oldest first. Compression no longer starts a session, but a chat an older release
compressed is a chain of up to a few hundred; both walks are recursive CTEs over the ``links`` primary key and
``links_from``, capped at :data:`MAX_DEPTH` hops.
Every repository resolves ids and lineages through these two functions only.
"""

from __future__ import annotations

from typing import Any, Optional

from . import sql_registry

__all__ = ["MAX_DEPTH", "lineage_session_ids", "resolve_session_id"]

#: Hops any walk of a chain follows at most (the current store's bound); it ends a malformed cycle. Real chains of about
#: 180 sessions exist, and one cut short has the wrong root: its turn lease is then taken under two keys.
MAX_DEPTH = 1000

_RESOLVE = sql_registry.declare(
    "lineage.resolve", "hot read",
    "SELECT id FROM sessions WHERE id = ?1 LIMIT 1",
)

# One statement, both directions: up the chain through links' primary key (the child is the key), down through
# links_from to each session's oldest continuation child. Each arm is bounded by MAX_DEPTH, which also cuts a
# malformed cycle; the caller drops repeated ids.
_LINEAGE = sql_registry.declare(
    "lineage.chain", "hot read",
    f"""WITH RECURSIVE
        up(id, depth) AS (
            SELECT ?1, 0
            UNION
            SELECT l.from_session_id, up.depth + 1 FROM up CROSS JOIN links l ON l.session_id = up.id
            WHERE l.kind = 'continuation' AND l.from_session_id IS NOT NULL AND up.depth < {MAX_DEPTH}),
        down(id, depth) AS (
            SELECT ?1, 0
            UNION
            SELECT l.session_id, down.depth + 1 FROM down CROSS JOIN links l
              ON l.session_id = (SELECT o.session_id FROM links o WHERE o.from_session_id = down.id
                                 AND o.kind = 'continuation' ORDER BY o.created_at, o.session_id LIMIT 1)
            WHERE down.depth < {MAX_DEPTH})
    SELECT id, -depth AS pos FROM up WHERE depth > 0
    UNION ALL SELECT id, depth AS pos FROM down
    ORDER BY pos""",
    reason="recursive walk of one continuation chain: the up and down queues hold the chain's sessions only "
           "(at most MAX_DEPTH each), so their scans and the final sort are bounded by the chain length; each "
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
