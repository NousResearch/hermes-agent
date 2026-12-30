"""Spilled bodies: a part body over ``SPILL_BYTES`` goes to ``payloads.db`` (written and committed first, in one
payloads transaction per write) and its part keeps the first ``PREVIEW_CHARS`` characters inline and names the body by
sha256. Reads fetch a spilled body by primary key, joined into the statement that reads its part.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from typing import Any, Iterable, Sequence

from .. import sql_registry
from ._parts import PREVIEW_CHARS, SPILL_BYTES, Part

__all__ = ["fetch_bodies", "fill", "spill"]

#: A body spilled again refreshes its ``created_at`` only when the stored stamp is older than this. The payload GC
#: (``projections.runner.payload_gc``) deletes unnamed bodies older than ``PAYLOAD_GC_AGE_S`` (7 days); the refresh is
#: what keeps a re-spilled body alive between the payloads commit and the commit of the part naming it. Skipping the
#: refresh for a stamp younger than this margin can leave a stamp up to ``REFRESH_AFTER_S`` older than the spill, so the
#: GC ages bodies by ``PAYLOAD_GC_AGE_S + REFRESH_AFTER_S``: a re-spilled body keeps the full 7 days after its last spill.
#: In exchange a hot repeated body (a large tool output spilled every turn) is rewritten (whole record, overflow pages
#: included) at most once an hour instead of on every spill. Every payload writer uses this one statement.
REFRESH_AFTER_S = 3600.0

_PUT = sql_registry.declare(
    "messages.payloads.put", "hot write",
    "INSERT INTO payloads(sha256, size, media_type, encoding, data, created_at) "
    "VALUES (?, ?, ?, 'identity', ?, ?) ON CONFLICT(sha256) DO UPDATE SET created_at = excluded.created_at "
    f"WHERE payloads.created_at < excluded.created_at - {REFRESH_AFTER_S!r}",
)


def _media_type(part: Part) -> str:
    return "application/json" if part.format == "json" or part.kind == "tool_call" else "text/plain"


def spill(holder: Any, parts_per_row: Sequence[list[Part]], *, patience_s: float) -> list[list[Part]]:
    """``parts_per_row`` with every body over :data:`SPILL_BYTES` written to payloads.db (one transaction, committed
    before this returns) and replaced by its inline preview naming the body; ``full`` keeps the whole text. No
    transaction runs when nothing spills."""
    rows: dict[str, tuple[int, str, bytes]] = {}
    out: list[list[Part]] = []
    for parts in parts_per_row:
        kept = []
        for part in parts:
            body = part.body
            if body is not None and len(body) * 4 > SPILL_BYTES:          # cheap bound first: at most 4 bytes a char
                data = body.encode("utf-8")
                if len(data) > SPILL_BYTES:
                    sha = hashlib.sha256(data).hexdigest()
                    rows[sha] = (len(data), _media_type(part), data)
                    part = replace(part, body=body[:PREVIEW_CHARS], blob_sha256=sha, full=body)
            kept.append(part)
        out.append(kept)
    if rows:
        now = time.time()
        holder.write(lambda conn: conn.executemany(
            _PUT, [(sha, size, media, data, now) for sha, (size, media, data) in rows.items()]),
            file="payloads", patience_s=patience_s)
    return out


_BODIES = sql_registry.declare(
    "messages.payloads.bodies", "user read",
    "SELECT p.sha256, CAST(p.data AS TEXT) FROM json_each(?1) j CROSS JOIN pl.payloads p ON p.sha256 = j.value",
    reason="the named spilled bodies only (a JSON array of at most one per part read), each a payloads PK seek",
    expect="VIRTUAL TABLE INDEX",
)


def fetch_bodies(conn: Any, shas: Iterable[str]) -> dict[str, str]:
    """The whole text of each named payload, on a read connection (payloads.db attached as ``pl``)."""
    wanted = sorted(set(shas))
    if not wanted:
        return {}
    return {sha: text for sha, text in conn.execute(_BODIES, (json.dumps(wanted),))}


def fill(holder: Any, rows: Iterable[Any], *, skip_content: bool = False) -> None:
    """Give rows read inside a state.db write (no payloads.db attached) their spilled bodies whole, read on a reader:
    a body is written and committed before any row names it and never changes, so the reader sees it."""
    rows = list(rows)
    missing = set().union(*(row.missing_bodies(skip_content=skip_content) for row in rows)) if rows else set()
    if not missing:
        return
    with holder.read() as conn:
        bodies = fetch_bodies(conn, missing)
    for row in rows:
        row.refill(bodies)
