"""The newest page of a compression lineage, read from its newest segments only.

The lineage display read is one dedupe over every segment (``_dedupe_display_generations``), because a
message's copies cross segments: a rotation or compaction carries the protected tail into the next
generation. Run over the whole lineage, a 120-row page of a 34-segment chat reads, decodes and hashes
~75,000 rows. The newest messages, though, are the ones no earlier segment can reach, so a latest page
is read from the last *k* segments (k = 1, 2, 4, ...) and kept when an earlier segment provably
cannot change it.

What an earlier segment can change. Every dedupe key holds the row's timestamp, and a carried copy keeps
its original's timestamp (``_carry_parent_timestamps``, the compactor's carried rows; a merged summary
carrier is a carried tail row with the summary folded in; the premise
``stored_reads._transcript_durable_firsts`` reads by too). So a suffix row can merge with, hide behind or
take its first durable id from an earlier segment's row only if that segment holds a row with the same
timestamp. A re-stated in-flight request folds by ``message_uid`` instead: one whose uid no earlier suffix
row carries may fold into an earlier segment, so it counts as reached.

*Reach* is the highest row id of the earlier segments and of every message holding a reached row. A
message whose first row is past the reach has the same rows, copy, position and durable id in the suffix
dedupe and in the whole-lineage one, and so does the order of all such messages. The page is kept when it
lies entirely inside them with at least one more message before it (so ``has_more`` is true either way);
otherwise the next, larger suffix is read, and once that would be the whole lineage the caller runs the
whole-lineage read.
"""

from __future__ import annotations

from typing import Any, Optional

from persistence.conversation.messages import TranscriptCursor
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    _dedupe_display_generations,
    _restated_uids,
    _with_removed_identities,
)
from persistence.sqlite.conversation._store.messages_sql import _lineage_rows_sql
from persistence.sqlite.conversation._store.sql_common import _in_one_read, _placeholders

_SEGMENT_MAX_ID_SQL = "SELECT MAX(id) FROM messages WHERE session_id = ?"


def _shared_stamps_sql(prefix: list[str]) -> str:
    return (f"SELECT DISTINCT timestamp FROM messages INDEXED BY idx_messages_session WHERE session_id IN "
            f"({_placeholders(prefix)}) AND timestamp BETWEEN ? AND ?")


def _read_suffix(holder: StoreHolder, session_ids: list[str], start: int, *, display: bool,
                 active_clause: str) -> Optional[tuple[list[Any], int, set[Any]]]:
    """In one read: the rows of ``session_ids[start:]`` (with the removed rows' identities for a display
    read), the highest row id of the earlier segments, and which suffix timestamps an earlier segment's
    row (any state) also has. None when a suffix timestamp is not a number (a legacy row): the range
    probe cannot answer for it."""
    suffix, prefix = session_ids[start:], session_ids[:start]

    def read(conn):
        rows = conn.execute(_lineage_rows_sql("*", suffix, active_clause), tuple(suffix)).fetchall()
        if display:
            rows = _with_removed_identities(holder, rows, suffix, conn)
        stamps = [row["timestamp"] for row in rows]
        if any(type(stamp) not in (int, float) for stamp in stamps):
            return None
        prefix_max = max((conn.execute(_SEGMENT_MAX_ID_SQL, (sid,)).fetchone()[0] or 0 for sid in prefix), default=0)
        shared = {found[0] for found in conn.execute(
            _shared_stamps_sql(prefix), (*prefix, min(stamps), max(stamps)))} if stamps else set()
        return rows, prefix_max, shared

    return _in_one_read(holder, read)


def _restatements_without_anchor(rows: list[Any], *, display: bool) -> set[int]:
    """Ids of the re-stated requests whose ``message_uid`` fold may land in an earlier segment: no earlier
    shown, non-tool suffix row carries the uid (a subset of the rows the dedupe's fold can land on)."""
    anchored: set[str] = set()
    loose: set[int] = set()
    for row in rows:
        if display and not row["active"] and not row["compacted"]:
            continue
        restated = _restated_uids(row)
        if any(uid not in anchored for uid in restated):
            loose.add(row["id"])
        if row["message_uid"] and row["role"] != "tool" and not row["_compressed_summary"] and not restated:
            anchored.add(row["message_uid"])
    return loose


def _reach(rows: list[Any], prefix_max: int, shared: set[Any], members: dict, *, display: bool) -> int:
    reached = {row["id"] for row in rows if row["timestamp"] in shared}
    reached |= _restatements_without_anchor(rows, display=display)
    reach = max(reached, default=0)
    for ids in members.values():
        if reached.intersection(ids):
            reach = max(reach, *ids)
    return max(prefix_max, reach)


def slice_lineage_rows(
    rows: list[Any],
    first_ids: dict[int, int],
    sort_positions: dict[int, int],
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
) -> tuple[list[Any], bool]:
    """The page of *rows* (one per logical message, in display order) a read asks for, and whether the
    read has more rows beyond it."""
    if before_cursor is not None:
        durable_target = int(before_cursor.durable_id)
        exact = next(
            (idx for idx, row in enumerate(rows) if first_ids.get(row["id"], row["id"]) == durable_target),
            None,
        )
        if exact is not None:
            end = exact
        else:
            end = next(
                (idx for idx, row in enumerate(rows) if sort_positions.get(row["id"], row["id"]) >= before_cursor.position),
                len(rows),
            )
        start = 0 if limit is None else max(0, end - limit)
        return rows[start:end], start > 0
    if (limit is not None and limit < 0) or offset < 0:
        return (rows[::-1][offset:][:limit][::-1] if latest else rows[offset:][:limit]), False
    if latest:
        end = max(0, len(rows) - offset)
        start = 0 if limit is None else max(0, end - limit)
        return rows[start:end], start > 0
    selected = rows[offset:] if limit is None else rows[offset:offset + limit]
    has_more = limit is not None and (offset + limit) < len(rows)
    return selected, has_more


def read_lineage_tail_page(
    holder: StoreHolder,
    session_ids: list[str],
    *,
    display: bool,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
) -> Optional[tuple[list[Any], dict[int, int], dict[int, int]]]:
    """``(selected, first_ids, sort_positions)`` of a latest page that has more rows before it, read from
    the newest segments (module docstring); None when only the whole-lineage read can answer it (an
    oldest-first or unbounded read, a page reaching the root). It is cut by the slicer the whole-lineage read
    uses."""
    if not latest or limit is None or limit < 0 or offset < 0:
        return None
    take = 1
    while take < len(session_ids):
        snapshot = _read_suffix(holder, session_ids, len(session_ids) - take, display=display,
                                active_clause=active_clause)
        if snapshot is None:
            return None
        rows, prefix_max, shared = snapshot
        first_ids: dict[int, int] = {}
        sort_positions: dict[int, int] = {}
        members: dict = {}
        deduped = _dedupe_display_generations(holder, rows, drop_removed=display, first_ids=first_ids,
                                              sort_positions=sort_positions, members=members)
        reach = _reach(rows, prefix_max, shared, members, display=display)
        tail = [row for row in deduped if sort_positions[row["id"]] > reach]
        selected, has_more = slice_lineage_rows(tail, first_ids, sort_positions, limit=limit, offset=offset,
                                        latest=True, before_cursor=before_cursor)
        if has_more:
            return selected, first_ids, sort_positions
        take *= 2
    return None
