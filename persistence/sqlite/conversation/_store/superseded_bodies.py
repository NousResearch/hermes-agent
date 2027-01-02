"""Release the bodies of superseded verbatim copies.

Compaction carries its protected tail forward as fresh rows and flags the originals
``active=0, compacted=0``. No surface shows or searches those originals, and nothing sets them
back to active, yet each generation keeps a full copy of the tail (body and FTS postings).

The row itself stays: its id, uid, timestamp and display identity still anchor cursors and hide
older copies. Only the payload goes, and only once TWO later rows of the same session and uid hold
exactly the same payload: the latest original keeps its body beside the live copy, so a message
costs at most two bodies however many times it is carried. A raw read (audit, export, a row id held
across a compaction) gets the payload back from that later row: see ``with_released_bodies``. A copy
whose text differs (a demoted tool result's original) is the last place that text lives, so it is
never touched.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional, Sequence

from persistence.sqlite._state.packed_rows import fetch_rows
from persistence.sqlite.conversation._store.uid_rows import uid_source
from session_rules.turns import STEER_DISPLAY_KIND

PAYLOAD_COLUMNS = (
    "content", "tool_calls", "reasoning", "reasoning_content", "reasoning_details",
    "codex_reasoning_items", "codex_message_items", "api_content",
)

# ``{twin}``: a ``uid_source``.
_ELIGIBLE_SQL = (
    "SELECT m.id FROM messages m WHERE m.session_id = :sid AND m.active = 0 AND m.compacted = 0 "
    "AND m.message_uid IS NOT NULL AND m.display_identity IS NOT NULL "
    f"AND m.display_kind IS NOT '{STEER_DISPLAY_KIND}' "
    "AND (:ids IS NULL OR m.message_uid IN (SELECT carried.message_uid FROM messages carried "
    "WHERE carried.id IN (SELECT value FROM json_each(:ids)))) "
    f"AND COALESCE({', '.join('m.' + c for c in PAYLOAD_COLUMNS)}) IS NOT NULL "
    "AND 2 = (SELECT COUNT(*) FROM (SELECT 1 FROM {twin} WHERE twin.session_id = m.session_id "
    "AND twin.message_uid = m.message_uid AND twin.id > m.id "
    f"AND {' AND '.join(f'twin.{c} IS m.{c}' for c in PAYLOAD_COLUMNS)} LIMIT 2))"
)

# ``messages_display_identity_update`` clears the identity and order of the edited row AND of every
# visible row that shares its identity, because an edit normally changes what is displayed. Here the
# displayed text does not change, so both are put back in the same transaction.
_ANCHORS_SQL = (
    "SELECT id, display_identity, display_order FROM messages WHERE id IN (SELECT value FROM json_each(:ids)) "
    "UNION SELECT peer.id, peer.display_identity, peer.display_order FROM messages peer "
    "WHERE peer.session_id = :sid AND (peer.active = 1 OR peer.compacted = 1) AND peer.display_identity IN "
    "(SELECT display_identity FROM messages WHERE id IN (SELECT value FROM json_each(:ids)))"
)


def release_superseded_bodies(conn, session_id: str, row_ids: Optional[Iterable[int]] = None) -> int:
    """Empty the payload of *session_id*'s superseded rows that two later rows repeat exactly, on the
    caller's write transaction. *row_ids* narrows the check to the messages those rows carry, every
    generation included. Returns the rows emptied: none while the store has no uid lookup yet (each check
    would rescan the session inside the write), the next compaction that carries the message catches up."""
    source = uid_source(conn)
    if source is None:
        return 0
    scope = None if row_ids is None else json.dumps([int(row_id) for row_id in row_ids])
    ids = [int(row[0]) for row in conn.execute(
        _ELIGIBLE_SQL.format(twin=source.format("twin")), {"sid": session_id, "ids": scope}).fetchall()]
    if not ids:
        return 0
    params = {"sid": session_id, "ids": json.dumps(ids)}
    anchors = [(row[1], row[2], row[0]) for row in conn.execute(_ANCHORS_SQL, params).fetchall()]
    conn.execute(
        f"UPDATE messages SET {', '.join(f'{c} = NULL' for c in PAYLOAD_COLUMNS)} "
        "WHERE id IN (SELECT value FROM json_each(?))", (params["ids"],))
    conn.executemany("UPDATE messages SET display_identity = ?, display_order = ? WHERE id = ?", anchors)
    return len(ids)


def has_text_sql(conn) -> str:
    """The rows (alias ``m``) with text, a released one included while its later copy has text."""
    # Same guard as ``with_released_bodies``: an unmigrated store never released anything.
    if not {"message_uid", "compacted", *PAYLOAD_COLUMNS} <= {row[1] for row in conn.execute("PRAGMA table_info(messages)")}:
        return "length(m.content) > 0"
    twin = (uid_source(conn) or "messages AS {0}").format("twin")
    return (f"(length(m.content) > 0 OR (m.active = 0 AND m.compacted = 0 "
            f"AND COALESCE({', '.join('m.' + c for c in PAYLOAD_COLUMNS)}) IS NULL "
            f"AND EXISTS (SELECT 1 FROM {twin} WHERE twin.session_id = m.session_id "
            "AND twin.message_uid = m.message_uid AND twin.id > m.id AND length(twin.content) > 0)))")


def _later_bodies(conn, session_ids: Sequence[str], uids: Sequence[str]) -> list[Any]:
    source = (uid_source(conn) or "messages AS {0}").format("body")
    payload = ", ".join("body." + c for c in PAYLOAD_COLUMNS)
    return fetch_rows(
        conn, f"SELECT body.session_id, body.message_uid, body.id, {payload} FROM {source} "
        "WHERE body.session_id IN (SELECT value FROM json_each(?)) AND body.message_uid IN (SELECT value FROM json_each(?)) "
        f"AND COALESCE({payload}) IS NOT NULL ORDER BY body.id", (json.dumps(list(session_ids)), json.dumps(uids)))


def with_released_bodies(holder: Any, rows: Sequence[Any], session_ids: Sequence[str]) -> list[Any]:
    """*rows* of *session_ids* with each released payload read back from the nearest later row of the same
    message. Needs no shared transaction: a copy is only ever released while two later ones still hold the
    same bytes."""
    # A store opened read-only is never migrated: without the uid column nothing was ever released.
    if not rows or not {"active", "message_uid", *PAYLOAD_COLUMNS} <= set(rows[0].keys()):
        return list(rows)
    released = {index: dict(row) for index, row in enumerate(rows)
                if not row["active"] and row["message_uid"] and all(row[column] is None for column in PAYLOAD_COLUMNS)}
    if not released:
        return list(rows)
    uids = sorted({row["message_uid"] for row in released.values()})
    later: dict[str, list[Any]] = {}
    for body in holder._read_retrying_ioerr(lambda conn: _later_bodies(conn, session_ids, uids)):
        later.setdefault(body["message_uid"], []).append(body)
    for row in released.values():
        body = next((body for body in later.get(row["message_uid"], ()) if body["id"] > row["id"]
                     and body["session_id"] == row.get("session_id", body["session_id"])), None)
        if body is not None:
            row.update({column: body[column] for column in PAYLOAD_COLUMNS})
    return [released.get(index, row) for index, row in enumerate(rows)]
