"""The owner's start-time repair of ``created_source`` on compression ancestors, shared by both variants.

``initialize_session_authority`` runs ``stamp_legacy_compression_chains`` right after the owner
backfill on every start (v0.22.3:gateway/session_authority.py:1337-1351,1385;
v1.0.2:gateway/session_authority.py:1848-1862,1886). PASS-BRIEF class (a): only under a represented
gateway start. The variants differ in the preferred-continuation step alone.

Readers of the stamped roots at the target and at 1.0.2: the session list's surface filter on a
chain root (``sessions list --source``, the Desktop list pages), which reads ``created_source`` of the
root row (v1.0.2:persistence/sqlite/conversation/_store/compression.py:123-135).
"""

import sqlite3
from collections.abc import Iterable
from contextlib import suppress

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.rowid import RowId
from hermes_upgrade.passes.owner_boot_memory import (
    CHAIN_CAP,
    State,
    chain_step_sql,
    non_continuation_child_sql,
    served,
)

ROUTINE = "sessions-compression-source"
_NEEDED = {
    "created_source", "end_reason", "parent_session_id", "model_config", "source", "session_key",
    "ended_at", "last_activity_at", "started_at",
}
_PER_REPORT = 20

# Copied from hermes-agent v0.22.3 hermes_state_compression.py:112-114; changes: none.
_UNSET_CREATED_SOURCES = frozenset({None, "", "unknown", "local"})
_UNSET_CREATED_SQL = "COALESCE({col}, '') IN ('', 'unknown', 'local')"
_CREATED_ROW_SQL = "SELECT parent_session_id, created_source FROM sessions WHERE id = ?"

# Copied from hermes-agent v0.22.3 hermes_state_compression.py:121-131; changes: none.
_UNSET_ANCESTOR_SQL = """
    WITH RECURSIVE up(pid, n) AS (
        SELECT parent_session_id, 1 FROM sessions WHERE id = ?
        UNION ALL
        SELECT s.parent_session_id, up.n + 1 FROM up JOIN sessions s ON s.id = up.pid
        WHERE s.end_reason = 'compression' AND s.created_source = ? AND up.n < ?
    )
    SELECT 1 FROM up CROSS JOIN sessions s ON s.id = up.pid
    WHERE s.end_reason = 'compression' AND """ + _UNSET_CREATED_SQL.format(col="s.created_source") + """
    LIMIT 1
"""

# Copied from hermes-agent v0.22.3 hermes_state_compression.py:172-176; changes: none.
# Identical: v1.0.2 persistence/sqlite/conversation/_store/compression.py:157-161.
_UNSTAMPED_EDGE_CHILD_SQL = f"""
    SELECT child.id FROM sessions parent JOIN sessions child ON child.parent_session_id = parent.id
    WHERE parent.end_reason = 'compression' AND {_UNSET_CREATED_SQL.format(col="parent.created_source")}
      AND NOT {_UNSET_CREATED_SQL.format(col="child.created_source")}
{non_continuation_child_sql("child.", "parent.id")}"""

# Original: whether the tagged guards read this row's lineage metadata as absent (state-backfills.md,
# Damaged input S11): reported by row id, never changed.
_UNREADABLE_SQL = """
    SELECT 1 FROM sessions WHERE id = ? AND model_config IS NOT NULL
      AND CASE WHEN json_valid(model_config) THEN json_type(model_config) != 'object' ELSE 1 END
"""


# The step SQL is the variant's; ``write=False`` answers whether the walk would stamp a row. A walk that
# stamps adds to ``crossed`` the children of the edges it admitted up to its last stamp: the step reads
# their markers. ``parents`` adds the stamped row, whose markers only the worker guard reads.
# Copied from hermes-agent v0.22.3 hermes_state_compression.py:134-162; changes: positional rows, dry run.
def stamp_compression_ancestors(
    db: sqlite3.Connection, session_id: str, step_sql: str, *, write: bool,
    crossed: set[object] | None = None, parents: bool = False,
) -> bool:
    row = db.execute(_CREATED_ROW_SQL, (session_id,)).fetchone()
    surface = row[1] if row else None
    if surface in _UNSET_CREATED_SOURCES:
        return False
    if db.execute(_UNSET_ANCESTOR_SQL, (session_id, surface, CHAIN_CAP)).fetchone() is None:
        return False
    current, parent_id = session_id, row[0]
    edges = []
    for _ in range(CHAIN_CAP):
        parent = parent_id and db.execute(_CREATED_ROW_SQL, (parent_id,)).fetchone()
        if not parent or parent[1] not in (*_UNSET_CREATED_SOURCES, surface):
            return False
        step = db.execute(step_sql, (parent_id,)).fetchone()
        if step is None or step[0] != current:
            return False
        edges.append(current)
        if parent[1] != surface:
            if not write:
                return True
            if crossed is not None:
                crossed.update(edges, (parent_id,) if parents else ())
            db.execute("UPDATE sessions SET created_source = ? WHERE id = ?", (surface, parent_id))
        current, parent_id = parent_id, parent[0]
    return False


# A candidate whose walk stamps nothing (a non-preferred sibling) is not work, nor is anything after the
# start's one scan: the release walks at most CHAIN_CAP ancestors per child and start (v0.22.3
# hermes_state_compression.py:82,225-238), and the rest is the next start's. Missing structures are inputs:
# the tagged call fails there and is logged.
# Original: read-only form of the tagged scan.
def pending(db: sqlite3.Connection, state: State, *, worker_guard: bool) -> bool:
    if not served(state) or ROUTINE in state.invocation.swept:
        return False
    if not sqlitex.columns(db, "sessions").keys() >= _NEEDED:
        return False
    step_sql = chain_step_sql(worker_guard=worker_guard)
    try:
        return any(
            stamp_compression_ancestors(db, child, step_sql, write=False)
            for (child,) in db.execute(_UNSTAMPED_EDGE_CHILD_SQL).fetchall()
        )
    except sqlite3.OperationalError:  # no messages table or idx_messages_session: the tagged step raises
        return False


# The group is the write transaction; the rows of Damaged input S11 are reported by id.
# The caller's catch is v0.22.3 gateway/session_authority.py:1343-1347 (logged, start continues).
# Copied from hermes-agent v0.22.3 hermes_state_compression.py:226-238; changes: savepoint, S11 report.
def run(db: sqlite3.Connection, state: State, *, worker_guard: bool) -> None:
    due = pending(db, state, worker_guard=worker_guard)
    if served(state):
        state.invocation.swept.add(ROUTINE)  # also an empty scan is this start's one scan
    if not due:
        return
    step_sql = chain_step_sql(worker_guard=worker_guard)
    crossed: set[object] = set()
    stamped = False
    with state.suppressed(sqlite3.Error, source="v0.22.3:gateway/session_authority.py:1343-1347"):
        with sqlitex.savepoint(db):
            for (child,) in db.execute(_UNSTAMPED_EDGE_CHILD_SQL).fetchall():
                stamp_compression_ancestors(
                    db, child, step_sql, write=True, crossed=crossed, parents=worker_guard,
                )
        stamped = True
    if stamped:
        with suppress(Exception):  # a report that cannot be made never undoes the stamps
            _report(db, state, crossed)


# Original: every affected row by id and nothing else of it, a bounded number to a line (Damaged input S11).
def _report(db: sqlite3.Connection, state: State, crossed: Iterable[object]) -> None:
    unreadable = []
    for sid in crossed:
        with suppress(sqlite3.Error):  # a row that cannot be read again is unknown: no claim about it
            if db.execute(_UNREADABLE_SQL, (sid,)).fetchone():
                unreadable.append(sid)
    try:
        ids = [str(sid) for sid in sorted(map(RowId, unreadable))]
        rows = [", ".join(ids[at:at + _PER_REPORT]) for at in range(0, len(ids), _PER_REPORT)]
    except Exception:  # the damage is still owed, without the names
        rows = [f"whose IDs could not be shown: {len(unreadable)}"]
    for shown in rows:
        state.ctx.owe(
            "damaged",
            f"S11: {state.key}: unreadable lineage metadata was read as absent on session row(s) {shown}.",
        )
