"""Read target-settled session lineage; never run another pass's conversions here."""

import json
from collections.abc import Iterator
from itertools import batched
from sqlite3 import Connection, DatabaseError

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.board_open_memory import existing_boards, family_status


# Copied from hermes-agent v0.23.1 hermes_state_common.py:89-96; changes: fixed marker names only.
def marker(col: str, name: str) -> str:
    return f"json_extract((CASE WHEN json_valid({col}) THEN {col} ELSE json_object() END), '$.{name}')"


# Copied from hermes-agent v0.23.1 hermes_state_common.py:255-279 and hermes_cli/timefmt.py:18-19;
# changes: inline constant aliases.
def _last_active() -> str:
    window = "BETWEEN 0.0 AND 4200000000.0"
    message = (
        "(SELECT MAX(_act_m.timestamp) FROM messages _act_m INDEXED BY idx_messages_session"
        " WHERE _act_m.session_id = child.id"
        f" AND _act_m.timestamp {window})"
    )
    return (
        f"COALESCE((SELECT MAX(_act_v.v) FROM (SELECT child.last_activity_at AS v UNION ALL "
        f"SELECT {message}) _act_v WHERE _act_v.v {window}), "
        f"(SELECT _win.v FROM (SELECT child.started_at AS v) _win WHERE _win.v {window}))"
    )


# Copied from hermes-agent v0.23.1 hermes_state_compression.py:26-51 and
# hermes_state_common.py:184-185,219-225,241-242; changes: optional later-release clause.
def chain_sql(child_filter: str = "") -> str:
    return f"""
        SELECT child.id FROM sessions parent JOIN sessions child ON child.parent_session_id = parent.id
        WHERE parent.id = ? AND parent.end_reason = 'compression'
          AND {marker("child.model_config", "_branched_from")} IS NULL
          AND {marker("child.model_config", "_delegate_from")} IS NULL
          AND NOT ({marker("child.model_config", "_reset_from")} IS NOT NULL OR EXISTS (
              SELECT 1 FROM sessions p WHERE p.id = child.parent_session_id
              AND p.end_reason IN (
                  'session_reset', 'session_switch', 'idle', 'daily', 'suspended', 'resume_pending_expired'
              )
              AND child.session_key IS NOT NULL AND child.session_key != ''
              AND child.session_key = p.session_key
          ))
          AND COALESCE(child.source, '') != 'tool' {child_filter}
        ORDER BY CASE WHEN child.end_reason = 'compression' THEN 0
                      WHEN child.ended_at IS NULL THEN 1 ELSE 2 END,
                 {_last_active()} DESC, child.started_at DESC, child.id DESC
        LIMIT 1
    """


# Copied from hermes-agent v0.23.1 hermes_state_compression.py:82,92-108,892-900; changes: row tuples.
def chain(db: Connection, key: str, sql: str) -> list[str]:
    found = [key] if key else []
    seen = set(found)
    for _ in range(1000):
        row = db.execute(sql, (key,)).fetchone()
        if row is None or not row[0] or row[0] in seen:
            break
        key = row[0]
        seen.add(key)
        found.append(key)
    return found


# Copied from hermes-agent v0.23.1 hermes_state_sessions.py:77-84; changes: only raw persisted inputs.
def _model(raw: object) -> dict:
    try:
        value = json.loads(raw) if isinstance(raw, str) and raw.strip() else None
    except ValueError, TypeError:
        return {}
    return value if isinstance(value, dict) else {}


# Copied from hermes-agent v0.23.1 hermes_state_sessions.py:1537-1551 and
# hermes_state_delegate_children.py:20-29; changes: single forward read of each nearest-first row.
def _parents(db: Connection, key: str) -> Iterator[str]:
    seen = set()
    while key and key not in seen and len(seen) < 100:
        row = db.execute(
            "SELECT parent_session_id, model_config FROM sessions WHERE id = ?", (key,)
        ).fetchone()
        config = _model(row[1]) if row else {}
        if config.get("_delegate_from"):
            return
        yield key
        if row is None or config.get("_branched_from"):
            return
        seen.add(key)
        key = row[0]


# Copied from hermes-agent v0.23.1 hermes_state_sessions.py:38-40,195-222;
# changes: Python batched and tuple rows.
def _marked_children(db: Connection, seeds: set[str]) -> set[str]:
    df = marker("model_config", "_delegate_from")
    found = set(seeds)
    frontier = seeds
    while frontier:
        more = set()
        for chunk in batched(frontier, 450, strict=False):
            ph = ",".join("?" * len(chunk))
            rows = db.execute(
                f"SELECT id FROM sessions WHERE {df} IN ({ph}) "
                f"OR (parent_session_id IN ({ph}) AND {df} IS NOT NULL)",
                chunk + chunk,
            )
            more.update(row[0] for row in rows if row[0] not in found)
        found.update(more)
        frontier = more
    return found - seeds


# Copied from hermes-agent v0.23.1 hermes_state_delegate_children.py:20-39;
# changes: sets, with ambiguity evaluated separately by the notice.
def descendants(db: Connection, key: str, sql: str) -> set[str]:
    seeds = set(_parents(db, key))
    frontier = seeds
    found = set()
    while frontier:
        children = _marked_children(db, frontier) - found
        frontier = {seg for child in children for seg in chain(db, child, sql)} - found
        found.update(frontier)
    return found


def _unambiguous_parent_chains(db: Connection, keys: set[str]) -> bool:
    """Require each participating physical parent chain to end at a real root."""
    checked: set[str] = set()
    for key in keys:
        path: set[str] = set()
        while key is not None and key not in checked:
            if not isinstance(key, str) or not key or key in path:
                return False
            rows = db.execute("SELECT parent_session_id FROM sessions WHERE id=? LIMIT 2", (key,)).fetchall()
            if len(rows) != 1:
                return False
            path.add(key)
            key = rows[0][0]
        checked.update(path)
    return True



# v0.23.6:persistence/sqlite/conversation/_store/compression.py:28-61.
_WORKER_PARENT = (
    "((COALESCE(parent.created_source, '') = 'subagent' OR COALESCE(parent.source, '') = 'subagent'"
    f" OR COALESCE({marker('parent.model_config', '_delegate_from')}, '') <> '')"
    f" AND {marker('parent.model_config', '_chat_adopted')} IS NULL)"
)
_DELEGATE_CHILD = (
    f"((COALESCE({marker('child.model_config', '_delegate_from')}, '') <> ''"
    " OR COALESCE(child.created_source, '') = 'subagent')"
    f" AND {marker('child.model_config', '_reset_from')} IS NULL"
    f" AND {marker('child.model_config', '_chat_adopted')} IS NULL)"
)
_NARROW_CHAIN = chain_sql(f"AND NOT (NOT {_WORKER_PARENT} AND {_DELEGATE_CHILD})")


# Compare the two tagged descendant queries for the same durable seed. This
# detects lost reachability, not the identity or priority of an actual poller.
def narrowing_entries(ctx: StepContext) -> Iterator[str]:
    if not since(ctx.target, "0.23.6"):
        return
    keys_by_board: dict[str, set[str]] = {}
    for member in existing_boards(ctx):
        try:
            if not sqlitex.table_exists(db := member.home.store_reader(member.key), "kanban_notify_subs"):
                continue
            keys_by_board[member.key] = {row[0] for row in db.execute(
                "SELECT DISTINCT chat_id FROM kanban_notify_subs WHERE lower(platform)='tui'"
            )}
        except (DatabaseError, OSError):
            continue
    if not any(keys_by_board.values()):
        return
    lost = set()
    for home in ctx.homes:
        if home.id in ctx.held or family_status(ctx, home, "state.db") != "present":
            continue
        try:
            db = home.store_reader("state.db")
            if not sqlitex.has_column(db, "sessions", "created_source"):
                continue
            # A marked row links to a seed by marker value or physical parent.
            # No synthetic owner or destination is chosen.
            expr = marker("model_config", "_delegate_from")
            for (seed,) in db.execute(
                f"SELECT {expr} FROM sessions WHERE {expr} IS NOT NULL "
                f"UNION SELECT parent_session_id FROM sessions WHERE {expr} IS NOT NULL"
            ):
                if isinstance(seed, str) and db.execute(
                    "SELECT 1 FROM sessions WHERE id=?", (seed,)
                ).fetchone():
                    old = descendants(db, seed, chain_sql())
                    new = descendants(db, seed, _NARROW_CHAIN)
                    if old - new and _unambiguous_parent_chains(db, {seed} | old | new):
                        lost.update(old - new)
        except (DatabaseError, OSError):
            continue
    yield from (key for key, ids in keys_by_board.items() if ids & lost)
