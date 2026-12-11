"""Keep the oldest manual title and number its successors; rank automatic titles."""

import re
from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import RollbackGroup
from hermes_upgrade.passes.state_open_memory import (
    State,
)

ROUTINE = "sessions-duplicate-titles"
SINCE = "0.21.6"


GROUPS = "SELECT title FROM sessions WHERE title IS NOT NULL GROUP BY title HAVING COUNT(*)>1"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return (
        not sqlitex.index_exists(db, "idx_sessions_title_unique")
        and sqlitex.has_column(db, "sessions", "title")
        and db.execute(GROUPS + " LIMIT 1").fetchone() is not None
    )


# Copied from hermes-agent v0.23.1 hermes_state_titles.py:33-48; changes: inline LIKE escaping.
def _next(db: Connection, title: str) -> str:
    pattern = re.compile(r"^(.*?) #(\d+)$")
    base = m[1] if (m := pattern.match(title)) else title
    escaped = base.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    rows = db.execute(
        "SELECT title FROM sessions WHERE title=? OR title LIKE ? ESCAPE '\\'", (base, escaped + " #%")
    ).fetchall()
    nums = [int(m[2]) for (t,) in rows if (m := pattern.match(t))]
    return f"{base} #{max([1, *nums]) + 1}" if rows else base


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1198-1234; changes: split title retry and rollback.
def run(db: Connection, state: State) -> None:
    if not state.extra.title_collision or not pending(db, state):
        return
    try:
        _repair(db)
    except Error:
        state.extra.title_collision = False
        state.hold("S11", "Duplicate title repair failed; retained the original titles.")
        raise RollbackGroup from None


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1204-1225; changes: fold ranks, no logging.
def _repair(db: Connection) -> None:
    groups: dict[str, list[tuple[int, int]]] = {}
    rows = db.execute(f"SELECT rowid,title,title_source,started_at FROM sessions WHERE title IN ({GROUPS})")
    rank = {None: 2, "user": 2, "llm": 1}
    for rowid, title, source, _ in sorted(rows, key=lambda r: (rank.get(r[2], 0), r[3], r[0]), reverse=True):
        groups.setdefault(title, []).append((rowid, rank.get(source, 0)))
    for title, group in groups.items():
        users = [i for i, r in reversed(group) if r == 2]
        for i in users[1:]:
            db.execute("UPDATE sessions SET title=? WHERE rowid=?", (_next(db, title), i))
        for i, r in group[1:]:
            if r != 2:
                db.execute("UPDATE sessions SET title=NULL WHERE rowid=?", (i,))
