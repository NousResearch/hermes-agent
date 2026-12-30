"""The newest page of a compression lineage, read from its newest segments only.

The lineage display read is one dedupe over every segment (``_dedupe_display_generations``), because a
message's copies cross segments: a rotation or compaction carries the protected tail into the next
generation. Run over the whole lineage, a 120-row page of a 34-segment chat reads, decodes and hashes
~75,000 rows. The newest messages, though, are the ones no earlier segment can reach, so a latest page
is read from the newest rows of the tip (four pages, then x4), then from the last *k* segments (k = 1, 2,
4, ...), and kept when the rows left out provably cannot change it. The tip is cut too because one segment can
hold the chat: in-place compaction archives into it, and a 24k-row tip cost ~1 s per page, ~12 s off disk.

What an earlier segment can change. The dedupe links two rows only through a shared timestamp or a shared
``message_uid``: every display key holds the row's timestamp (a removed row's stored identity hashes the
key of a row in its own segment); a summary carrier and a re-stated in-flight request fold onto the first
row with their uid; a removed row hides, or gives its first durable id to, the copies sharing its uid
(``message_uid`` or an ``absorbed_message_uids`` entry). The model-only and later-tool-copy skips are per
segment. So a suffix row is *reached* when an earlier segment's row (any state) has its timestamp or one of
its uids.

*Reach* is the highest row id of the earlier segments and of every message holding a reached row. A
message whose first row is past the reach has the same rows, copy, position and durable id in the suffix
dedupe and in the whole-lineage one, and so does the order of all such messages. The page is kept when it
lies entirely inside them with at least one more message before it (so ``has_more`` is true either way)
and, for a cursor read, the cursor's durable id is past the reach (a copy's durable id can be an earlier
removed row's, and the slicer stops at the first message holding it); otherwise the next, larger suffix is
read, and once that would be the whole lineage the caller runs the whole-lineage read.

A cut tip (*since* = its first row id read) leaves rows of the same segment out, so its per-segment links count
too: an archived row's forward ``display_order`` names the row it stands for, and a row whose ``display_order`` is
before the cut is a copy of one left out. Both are reached, and nothing before the cut is past the reach.

The exception is a copy whose place is known (*settled*): the whole-lineage dedupe skips it for an earlier original, or
its uid has at most one live row in the tip and an occurrence before the cut that is not skipped, so ``uid_projection``
shows it once, in that earlier slot. Its message is on no page past
the cut, whatever its row id, so it is left off the tail instead of raising the reach. Each compaction re-inserts the
messages it carries from the chat's start after everything it archived: reached, they sent every page read in the
next ~120 messages to the whole-lineage read.

Cost: every check is an index seek once ``uid_rows`` and ``rare_rows`` cover the history. Before that the uid
check reads the left-out rows' ``message_uid`` / ``absorbed_message_uids`` columns in SQL (no decode, no hash).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Optional

from persistence.conversation.messages import TranscriptCursor
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.packed_rows import fetch_rows
from persistence.sqlite.conversation._store.compaction_display import later_copy_ids
from persistence.sqlite.conversation._store.identity import _uid_list
from persistence.sqlite.conversation._store.messages import _dedupe_display_generations, _with_removed_identities
from persistence.sqlite.conversation._store.messages_sql import _lineage_rows_sql
from persistence.sqlite.conversation._store.timeline import _DEDUPE_COLUMNS
from persistence.sqlite.conversation._store.tool_preview import is_plain_tool_output
from persistence.sqlite.conversation._store.rare_rows import ABSORBED, covered_from, rare_ids_sql
from persistence.sqlite.conversation._store.sql_common import _in_one_read, _placeholders
from persistence.sqlite.conversation._store.uid_projection import UidGroups, is_occurrence
from persistence.sqlite.conversation._store.uid_rows import uid_source

_SEGMENT_MAX_ID_SQL = "SELECT MAX(id) FROM messages WHERE session_id = ?"
_WINDOW_START_SQL = ("SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? AND id <= ? "
                     "ORDER BY id DESC LIMIT 1 OFFSET ?")
_FORWARD_LINKS_SQL = ("SELECT DISTINCT display_order FROM messages INDEXED BY idx_messages_display_page "
                      "WHERE session_id = ? AND display_order >= ? AND id < ? AND (active = 1 OR compacted = 1)")
# The rows left out: every row of the earlier segments, and the tip's (last two parameters) before the cut.
_LEFT_OUT = " AND NOT (session_id = ? AND id >= ?)"


def _shared_stamps_sql(prefix: list[str]) -> str:
    return (f"SELECT DISTINCT timestamp FROM messages INDEXED BY idx_messages_session WHERE session_id IN "
            f"({_placeholders(prefix)}) AND timestamp BETWEEN ? AND ?{_LEFT_OUT}")


def _seek_source(conn) -> Optional[str]:
    return None if covered_from(conn) else uid_source(conn)


def _uid_holders(conn, prefix: list[str], uids: set[str], cut: tuple[str, int]):
    """Left-out rows (any state) that may hold one of *uids*: their ``message_uid``, or any absorbed list (parsed
    in Python, as the dedupe parses it)."""
    named = "message_uid IN (SELECT value FROM json_each(?))"
    wanted = json.dumps(sorted(uids))
    by_uid = _seek_source(conn)
    if by_uid is None:
        yield from conn.execute(f"SELECT message_uid, absorbed_message_uids FROM messages WHERE session_id IN "
                                f"({_placeholders(prefix)}) AND ({named} OR absorbed_message_uids IS NOT NULL){_LEFT_OUT}",
                                (*prefix, wanted, *cut))
        return
    yield from conn.execute(f"SELECT message_uid, absorbed_message_uids FROM messages WHERE rowid IN (SELECT f.rowid FROM "
                            f"{by_uid.format('f')} WHERE f.session_id IN ({_placeholders(prefix)}) "
                            f"AND f.message_uid IS NOT NULL AND f.{named}){_LEFT_OUT}",
                            (*prefix, wanted, *cut))
    rare_ids, ids_params = rare_ids_sql(conn, prefix, ABSORBED)
    yield from conn.execute(f"SELECT message_uid, absorbed_message_uids FROM messages WHERE id IN ({rare_ids}) "
                            f"AND +session_id IN ({_placeholders(prefix)}) AND absorbed_message_uids IS NOT NULL{_LEFT_OUT}",
                            (*ids_params, *prefix, *cut))


def _row_uids(row) -> set[str]:
    return {uid for uid in (row["message_uid"], *_uid_list(row["absorbed_message_uids"])) if uid}


@dataclass(frozen=True)
class _Suffix:
    """The newest rows of a lineage and what the rows left out share with them."""

    rows: list[Any]  # with the removed rows' identities for a display read
    left_out_max: int  # the highest id a left-out row has
    stamps: set[Any]
    uids: set[str]
    linked: set[int]  # ids a left-out row of a cut tip links to
    settled: set[int]  # ids of copies shown in a slot before the cut


def _window_start(holder: StoreHolder, tip: str, size: int, newest: int) -> Optional[int]:
    """The id of the tip's *size*-th row counted back from id *newest*; None when it has no more rows than that."""
    row = holder._read_one(_WINDOW_START_SQL, (tip, newest, size))
    return None if row is None else int(row[0])


def _read_suffix(holder: StoreHolder, session_ids: list[str], start: int, *, display: bool, active_clause: str,
                 since: int = 0) -> Optional[_Suffix]:
    """In one read: the rows of ``session_ids[start:]`` from id *since* on, and what the rows left out share with
    them. *since* cuts the tip, so it is set only when the tip is the whole suffix. None when a suffix timestamp
    is not a number (a legacy row): the range probe cannot answer for it."""
    suffix, tip = session_ids[start:], session_ids[-1]
    prefix = session_ids[:start] + ([tip] if since else [])
    cut = (tip, since)

    def read(conn):
        rows = fetch_rows(
            conn, _lineage_rows_sql(_DEDUPE_COLUMNS, suffix, f"{active_clause} AND id >= {int(since)}"), tuple(suffix))
        if display:
            rows = _with_removed_identities(holder, rows, suffix, conn, since=since)
        uids = set().union(*map(_row_uids, rows))
        shared_uids: set[str] = set()
        for held in _uid_holders(conn, prefix, uids, cut) if uids else ():
            shared_uids |= _row_uids(held) & uids
        settled = _settled_ids(holder, conn, session_ids, rows, shared_uids, since) if shared_uids and display and since else set()
        # A settled copy keeps its first timestamp: probed too, it would stretch the range over the whole tip.
        stamps = [row["timestamp"] for row in rows if row["id"] not in settled]
        if any(type(stamp) not in (int, float) for stamp in stamps):
            return None
        left_out_max = max((conn.execute(_SEGMENT_MAX_ID_SQL, (sid,)).fetchone()[0] or 0
                            for sid in session_ids[:start]), default=0)
        shared = {found[0] for found in conn.execute(
            _shared_stamps_sql(prefix), (*prefix, min(stamps), max(stamps), *cut))} if stamps else set()
        linked = {found[0] for found in conn.execute(_FORWARD_LINKS_SQL, (tip, since, since))} if since else set()
        return _Suffix(rows, max(left_out_max, since - 1), shared, shared_uids, linked, settled)

    return _in_one_read(holder, read)


def _settled_ids(holder: StoreHolder, conn, session_ids: list[str], rows: list[Any], shared_uids: set[str],
                 since: int) -> set[int]:
    """The *rows* of a tip cut at *since* that are copies of a message shown before the cut (module docstring), by the
    whole-lineage dedupe's own rules over every row of their uids: an earlier segment's original can hide a tip copy."""
    source = (uid_source(conn) or "messages AS {0}").format("f")
    copies = fetch_rows(conn, f"SELECT f.* FROM {source} WHERE f.session_id IN ({_placeholders(session_ids)}) "
                        "AND f.message_uid IS NOT NULL AND f.message_uid IN (SELECT value FROM json_each(?)) "
                        "AND (f.active = 1 OR f.compacted = 1) ORDER BY f.id", (*session_ids, json.dumps(sorted(shared_uids))))
    hidden = later_copy_ids(holder, copies, display=True)
    groups = UidGroups(copies, hidden).groups

    def settled(row) -> bool:
        if not is_occurrence(row) or _uid_list(row["absorbed_message_uids"]):
            return False
        group = groups.get(UidGroups.key(row))
        return row["id"] in hidden or (group is not None and group.first_id < since and len(group.live_ids) <= 1)

    return {row["id"] for row in rows if row["message_uid"] in shared_uids and settled(row)}


def _reach(suffix: _Suffix, since: int, members: dict) -> int:
    reached = {row["id"] for row in suffix.rows if row["id"] not in suffix.settled and (
        row["timestamp"] in suffix.stamps or not _row_uids(row).isdisjoint(suffix.uids)
        or row["id"] in suffix.linked or (since and (row["display_order"] or since) < since))}
    reach = max(reached, default=0)
    for ids in members.values():
        if reached.intersection(ids):
            reach = max(reach, *ids)
    return max(suffix.left_out_max, reach)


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
    omit_tool_outputs: bool = False,
) -> Optional[tuple[list[Any], dict[int, int], dict[int, int]]]:
    """``(selected, first_ids, sort_positions)`` of a latest page that has more rows before it, read from
    the newest segments (module docstring); None when only the whole-lineage read can answer it (an
    oldest-first or unbounded read, a page reaching the root). It is cut by the slicer the whole-lineage read
    uses."""
    if not latest or limit is None or limit < 0 or offset < 0:
        return None
    for start, since in _suffix_starts(holder, session_ids, 4 * (limit + offset), before_cursor):
        suffix = _read_suffix(holder, session_ids, start, display=display, active_clause=active_clause, since=since)
        if suffix is None:
            return None
        first_ids: dict[int, int] = {}
        sort_positions: dict[int, int] = {}
        members: dict = {}
        deduped = _dedupe_display_generations(holder, suffix.rows, drop_removed=display, drop_model_only=display,
                                              first_ids=first_ids, sort_positions=sort_positions, members=members)
        reach = _reach(suffix, since, members)
        elsewhere = {i for ids in members.values() if not suffix.settled.isdisjoint(ids) for i in ids}
        tail = [row for row in deduped if sort_positions[row["id"]] > reach and row["id"] not in elsewhere
                and not (omit_tool_outputs and is_plain_tool_output(row))]
        # Only a message before the reach can hold a durable id at or below it, and the slicer stops at the
        # first message holding the cursor's: such a cursor may stop on a message the tail does not hold.
        if before_cursor is None or int(before_cursor.durable_id) > reach:
            selected, has_more = slice_lineage_rows(tail, first_ids, sort_positions, limit=limit, offset=offset,
                                                    latest=True, before_cursor=before_cursor)
            if has_more:
                return selected, first_ids, sort_positions
    return None


def _suffix_starts(holder: StoreHolder, session_ids: list[str], window: int,
                   before_cursor: Optional[TranscriptCursor]) -> Iterator[tuple[int, int]]:
    """The suffixes to try, smallest first, as ``(first segment, first tip row id)``: the tip's newest rows
    (counted back from the cursor, whose page lies before it), then whole segments."""
    newest = 2**63 - 1 if before_cursor is None else int(before_cursor.durable_id)
    if holder._read_retrying_ioerr(_seek_source):  # else each cut's uid check would read the whole tip
        while (since := _window_start(holder, session_ids[-1], window, newest)) is not None:
            yield len(session_ids) - 1, since
            window *= 4
    take = 1
    while take < len(session_ids):
        yield len(session_ids) - take, 0
        take *= 2
