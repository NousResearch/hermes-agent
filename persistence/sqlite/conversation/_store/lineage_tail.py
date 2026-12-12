"""The newest page of a compression lineage, read from its newest segments only.

The lineage display read is one dedupe over every segment (``_dedupe_display_generations``), because a
message's copies cross segments: a rotation or compaction carries the protected tail into the next
generation. Run over the whole lineage, a 120-row page of a 34-segment chat reads, decodes and hashes
~75,000 rows. The newest messages, though, are the ones no earlier segment can reach, so a latest page
is read from the last *k* segments (k = 1, 2, 4, ...) and kept when an earlier segment provably cannot
change it.

What an earlier segment can change. The dedupe links two rows only through a shared timestamp or a shared
``message_uid``: every display key holds the row's timestamp (a removed row's stored identity hashes the
key of a row in its own segment); a summary carrier and a re-stated in-flight request fold onto the first
row with their uid; a removed row hides, or gives its first durable id to, the copies sharing its uid
(``message_uid`` or an ``absorbed_message_uids`` entry). The model-only and later-tool-copy skips are per
segment. So a suffix row is *reached* when an earlier segment's row (any state) has its timestamp or one
of its uids.

*Reach* is the highest row id of the earlier segments and of every message holding a reached row. A
message whose first row is past the reach has the same rows, copy, position and durable id in the suffix
dedupe and in the whole-lineage one, and so does the order of all such messages. The page is kept when it
lies entirely inside them with at least one more message before it (so the whole-lineage read would report
more rows before it too); otherwise the next, larger suffix is read, and once that would be the whole
lineage the caller runs the whole-lineage read.

Cost: the timestamp check and ``MAX(id)`` are index seeks; no index holds an inactive row's uid, so the
uid check reads the earlier segments' ``message_uid`` / ``absorbed_message_uids`` columns in SQL (no
decode, no hash), a cost that grows with the earlier segments.

Port of upstream NousResearch/hermes-agent 32ca0c45 + 5e0384bc (#164919, card 8916), adapted to this
fork's ``get_messages`` display read (upstream's cursor-paging arms live in a ``transcript_paging``
generation this tree does not have): ``read_merged_display_page`` owns the tail arm and the verbatim
whole-lineage fallback so ``get_messages`` keeps one seam, and the page is cut by the same slice the
whole-lineage read uses."""

from __future__ import annotations

import json
from typing import Any, Optional

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.identity import _uid_list
from persistence.sqlite.conversation._store.sql_common import _in_one_read, _placeholders

_SEGMENT_MAX_ID_SQL = "SELECT MAX(id) FROM messages WHERE session_id = ?"


def _lineage_rows_sql(columns: str, session_ids: list[str], row_filter: str = "") -> str:
    """``SELECT <columns>`` of the rows of *session_ids* (one ``?`` each) that match *row_filter* (``""``
    or ``" AND ..."``), in id order, without sorting the rows.

    ``session_id IN (a, b) ORDER BY id`` has no index in that order, so SQLite copies every selected
    column of every segment into a temp b-tree, which spills to TMPDIR once it outgrows the page cache
    (~170 MB written for each 120-row transcript page of a 15-segment lineage, upstream #164919).
    Selecting the ids first (an index read) and fetching the rows by rowid returns the same rows in the
    same order: the id list is itself a b-tree that hands the rowids back in ascending order."""
    return (f"SELECT {columns} FROM messages WHERE id IN (SELECT id FROM messages "
            f"WHERE session_id IN ({_placeholders(session_ids)}){row_filter}) ORDER BY id")


def _shared_stamps_sql(prefix: list[str]) -> str:
    return (f"SELECT DISTINCT timestamp FROM messages INDEXED BY idx_messages_session WHERE session_id IN "
            f"({_placeholders(prefix)}) AND timestamp BETWEEN ? AND ?")


def _uid_holders_sql(prefix: list[str]) -> str:
    """Earlier-segment rows (any state) that may hold a suffix uid: its ``message_uid``, or any absorbed
    list (parsed in Python, as the dedupe parses it)."""
    return (f"SELECT message_uid, absorbed_message_uids FROM messages WHERE session_id IN ({_placeholders(prefix)}) "
            "AND (message_uid IN (SELECT value FROM json_each(?)) OR absorbed_message_uids IS NOT NULL)")


def _row_uids(row) -> set[str]:
    return {uid for uid in (row["message_uid"], *_uid_list(row["absorbed_message_uids"])) if uid}


def _read_suffix(holder: StoreHolder, session_ids: list[str], start: int, *, display: bool,
                 active_clause: str) -> Optional[tuple[list[Any], int, set[Any], set[str]]]:
    """In one read: the rows of ``session_ids[start:]`` (with the removed rows' identities for a display
    read), the highest row id of the earlier segments, and which suffix timestamps and uids an earlier
    segment's row (any state) also has. None when a suffix timestamp is not a number (a legacy row): the
    range probe cannot answer for it."""
    suffix, prefix = session_ids[start:], session_ids[:start]

    def read(conn):
        rows = conn.execute(_lineage_rows_sql("*", suffix, active_clause), tuple(suffix)).fetchall()
        if display:
            from persistence.sqlite.conversation._store import messages as _messages  # late: no import cycle
            rows = _messages._with_removed_identities(holder, rows, suffix, conn)
        stamps = [row["timestamp"] for row in rows]
        if any(type(stamp) not in (int, float) for stamp in stamps):
            return None
        prefix_max = max((conn.execute(_SEGMENT_MAX_ID_SQL, (sid,)).fetchone()[0] or 0 for sid in prefix), default=0)
        shared = {found[0] for found in conn.execute(
            _shared_stamps_sql(prefix), (*prefix, min(stamps), max(stamps)))} if stamps else set()
        uids = set().union(*map(_row_uids, rows))
        shared_uids: set[str] = set()
        if uids:
            for held in conn.execute(_uid_holders_sql(prefix), (*prefix, json.dumps(sorted(uids)))):
                shared_uids |= _row_uids(held) & uids
        return rows, prefix_max, shared, shared_uids

    return _in_one_read(holder, read)


def _reach(rows: list[Any], prefix_max: int, shared: set[Any], shared_uids: set[str], members: dict) -> int:
    reached = {row["id"] for row in rows if row["timestamp"] in shared or not _row_uids(row).isdisjoint(shared_uids)}
    reach = max(reached, default=0)
    for ids in members.values():
        if reached.intersection(ids):
            reach = max(reach, *ids)
    return max(prefix_max, reach)


def _latest_page_slice(rows: list[Any], *, limit: int, offset: int) -> tuple[list[Any], bool]:
    """The newest ``limit`` of *rows* minus the newest *offset*, chronological, and whether rows precede
    it — the same cut the whole-lineage read's ``rows[::-1][offset:][:limit][::-1]`` makes."""
    end = max(0, len(rows) - offset)
    start = max(0, end - limit)
    return rows[start:end], start > 0


def read_lineage_tail_page(
    holder: StoreHolder,
    session_ids: list[str],
    *,
    display: bool,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
) -> Optional[list[Any]]:
    """The newest page (``limit`` rows, skipping the newest ``offset``) read from the newest segments
    (module docstring), or None when only the whole-lineage read can answer it (an oldest-first or
    unbounded read, a page reaching the root, a legacy timestamp)."""
    if not latest or limit is None or limit < 0 or offset < 0:
        return None
    from persistence.sqlite.conversation._store import messages as _messages  # late: get_messages calls here
    take = 1
    while take < len(session_ids):
        snapshot = _read_suffix(holder, session_ids, len(session_ids) - take, display=display,
                                active_clause=active_clause)
        if snapshot is None:
            return None
        rows, prefix_max, shared, shared_uids = snapshot
        sort_positions: dict[int, int] = {}
        members: dict = {}
        deduped = _messages._dedupe_display_generations(holder, rows, drop_removed=display,
                                                        sort_positions=sort_positions, members=members)
        reach = _reach(rows, prefix_max, shared, shared_uids, members)
        tail = [row for row in deduped if sort_positions[row["id"]] > reach]
        selected, has_more = _latest_page_slice(tail, limit=limit, offset=offset)
        if has_more:
            return selected
        take *= 2
    return None


def read_merged_display_page(holder: StoreHolder, session_ids: list[str], *, display: bool,
                             active_clause: str, limit: Optional[int], offset: int,
                             latest: bool) -> list[Any]:
    """The merged-lineage page ``get_messages`` pages: the newest segments' tail when it is provably
    whole, else the whole-lineage read — every segment fetched, one dedupe, then sliced — exactly as
    this read always ran."""
    page = read_lineage_tail_page(holder, session_ids, display=display, active_clause=active_clause,
                                  limit=limit, offset=offset, latest=latest)
    if page is not None:
        return page
    from persistence.sqlite.conversation._store import messages as _messages  # late: get_messages calls here
    sql = _lineage_rows_sql("*", session_ids, active_clause)
    fetched = _messages._display_set(holder, sql, session_ids) if display \
        else holder._read_all(sql, tuple(session_ids))
    deduped = _messages._dedupe_display_generations(holder, fetched, drop_removed=display)
    return deduped[::-1][offset:][:limit][::-1] if latest else deduped[offset:][:limit]
