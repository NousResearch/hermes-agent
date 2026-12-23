"""Release physical handoffs during a represented gateway START (PASS-BRIEF class (a)).

initialize_session_authority calls this before Bot title displacement and local restoration
(v0.22.6:gateway/session_authority.py:1520-1532; v1.0.2:gateway/session_authority.py:1885-1896).
At both ends and intervening targets release_superseded_bot_chat_at_boot sees the new title
holder and source; local recovery no longer finds the owner's policy. No live handoff is issued.

G09: without registration leave the receipt and conversation together. The same receipt shape
is scanned on each subsequent start through v1.0.2 (hermes_state_local.py:172-233, then
v0.23.3:persistence/sqlite/gateway/_local_lineage.py:14-61 and v1.0.2:14-73). Retry is conditional:
yuanbao leaves at 0.23.1, exact labels are required from 0.23.3, six more leave at 0.23.6.
"""

import json
import sqlite3
from collections.abc import Iterator

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.owner_boot_memory import (
    LEGACY_PREFIX,
    POLICY_PREFIX,
    State,
    lane_labels,
    messaging_lane,
    served,
)

ROUTINE = "gateway-release-handed-off-receipts"

# Copied from hermes-agent v0.22.6 hermes_state_local.py:211-211; changes: split literal.
_IDENTITY = (
    "session_key, source, user_id, chat_id, chat_type, thread_id, display_name, "
    "origin_json, transport_profile"
)
# Values: v0.22.6 hermes_state_common.py:22-24; same through v1.0.2 persistence/sqlite/_schema.py:254-257.
# Copied from hermes-agent v0.22.6 hermes_state.py:1615-1618; changes: inline source strings.
_RANK = {"derived": 0, "llm": 1, "user": 2}


# Original: readers cannot claim a release on a store missing the fields the handoff needs.
def _readable(db: sqlite3.Connection) -> bool:
    return set(map(str.lower, sqlitex.columns(db, "state_meta"))) >= {"key", "value"} and (
        set(map(str.lower, sqlitex.columns(db, "sessions"))) >= {
            "id", *_IDENTITY.split(", "), "title", "title_source", "hidden",
        }
    )


# Earlier scan: v0.22.6 hermes_state_local.py:172-187; no target_ids on either boot path.
# Copied from hermes-agent v1.0.0 persistence/sqlite/gateway/_local_lineage.py:14-41; changes: boot only.
def _moved(db: sqlite3.Connection, target: str) -> dict[str, tuple[str, str]]:
    expression = "CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.entry.session_id') END"
    prefix = "?"
    params: list[int | str] = [len(POLICY_PREFIX) + 1]
    if target in {"1.0.0", "1.0.1", "1.0.2"}:
        expression = f"CAST({expression} AS TEXT)"
        prefix = f"'{POLICY_PREFIX}*'"
    else:
        params.append(POLICY_PREFIX + "*")
    rows = db.execute(
        "SELECT substr(m.key, ?), s.id, s.source FROM state_meta m JOIN sessions s "
        f"ON s.id = {expression} WHERE m.key GLOB {prefix} AND s.session_key IS NOT NULL "
        "AND s.session_key IS NOT CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.route') END",
        params,
    )
    return {owner: (row_id, source) for owner, row_id, source in rows}


# Copied from hermes-agent v0.22.6 hermes_state_local.py:236-241; changes: return empty fallback directly.
def _receipt(raw: object) -> dict:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


# Lane gates: v0.22.6 gateway/session_local_recovery.py:438-442;
# v0.23.3 persistence/sqlite/authority/_local.py:109-114.
# Copied from hermes-agent v0.22.6 hermes_state_local.py:221-227; changes: shared iterator, G09 mode.
def _eligible(
    db: sqlite3.Connection, target: str, *, exact: bool, unresolved: bool = False,
) -> Iterator[tuple[str, str, list[str]]]:
    labels = lane_labels(target) if exact else None
    for owner, (tip, source) in _moved(db, target).items():
        if unresolved:
            if messaging_lane(source, target) is not None or (labels is not None and source in labels):
                continue
        elif not (source in labels if labels is not None else messaging_lane(source, target) is True):
            continue
        saved = db.execute("SELECT value FROM state_meta WHERE key=?", (POLICY_PREFIX + owner,)).fetchone()
        lineage = _receipt(saved[0]).get("lineage", [owner]) if saved else [owner]
        if isinstance(lineage, list) and all(isinstance(sid, str) for sid in lineage):
            yield owner, tip, list(dict.fromkeys([owner, *lineage]))


# Original: G09 counts owners, never keys or segment rows. A known exact label cannot be unresolved.
def unresolved_lane_receipts(db: sqlite3.Connection, target: str) -> list[str]:
    if not _readable(db) or not sqlitex.has_column(db, "sessions", "end_reason"):
        return []
    return [owner for owner, _, _ in _eligible(db, target, exact=True, unresolved=True)]


# Original: check the complete read-side predicate without staging any changes.
def pending(db: sqlite3.Connection, state: State, *, exact: bool) -> bool:
    if not served(state) or not _readable(db):
        return False
    candidates = _eligible(db, state.target, exact=exact)
    if sqlitex.has_column(db, "sessions", "end_reason"):
        return any(candidates)
    # Only a predecessor lookup touches end_reason. One failing lookup rolls back the entire batch.
    found = False
    for _, tip, segments in candidates:
        if tip in segments[1:]:
            return False
        found = True
    return found


# Copied from hermes-agent v0.22.6 hermes_state_local.py:244-252; changes: split loop condition.
def _segment_root(db: sqlite3.Connection, segments: list[str], tip: str) -> str:
    if tip not in segments:
        return tip
    index = segments.index(tip)
    while index > 0:
        row = db.execute("SELECT end_reason FROM sessions WHERE id=?", (segments[index - 1],)).fetchone()
        if not row or row[0] != "compression":
            break
        index -= 1
    return segments[index]


# Copied from hermes-agent v0.22.6 hermes_state_titles.py:42-46; changes: module constants.
def _title_rank(source: object) -> int:
    return _RANK["user"] if source is None else _RANK.get(str(source), 0)


# Copied from hermes-agent v0.23.3 persistence/sqlite/gateway/_local_lineage.py:83-94; changes: types.
def _title_follows_head(db: sqlite3.Connection, owner: str, head: str) -> None:
    row = db.execute("SELECT title, title_source, hidden FROM sessions WHERE id=?", (owner,)).fetchone()
    if head == owner or row is None or not row[0]:
        return
    kept = db.execute("SELECT title, title_source FROM sessions WHERE id=?", (head,)).fetchone()
    if kept is None or (kept[0] and _title_rank(kept[1]) >= _title_rank(row[1])):
        return
    db.execute("UPDATE sessions SET title=NULL WHERE id IN (?,?)", (owner, head))
    db.execute("UPDATE sessions SET title=?, title_source=?, hidden=? WHERE id=?", (*row, head))


# Release: v0.22.6 hermes_state_local.py:190-195. No initializer catch (gateway/session_authority.py:1523).
# Copied from hermes-agent v0.22.6 hermes_state_local.py:214-233; changes: pass owns transaction; no epoch.
def run(db: sqlite3.Connection, state: State, *, exact: bool) -> None:
    if not served(state):
        return
    handed = []
    try:
        for owner, tip, segments in _eligible(db, state.target, exact=exact):
            db.execute(
                f"UPDATE sessions SET ({_IDENTITY}) = (SELECT {_IDENTITY} FROM sessions WHERE id=?) "
                "WHERE id IN (SELECT value FROM json_each(?)) AND id != ?",
                (tip, json.dumps(segments), tip),
            )
            _title_follows_head(db, owner, _segment_root(db, segments, tip))
            handed.append((POLICY_PREFIX + owner, LEGACY_PREFIX + owner))
        if handed:
            db.executemany("DELETE FROM state_meta WHERE key IN (?,?)", handed)
    except sqlite3.Error, RecursionError, UnicodeError:
        state.stop("owner-boot", "Could not release handed-off local receipts.")
