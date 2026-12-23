"""One display page of a compression lineage, read from the rows around the page.

The lineage display read is one dedupe over every row of every segment (``_dedupe_display_generations``).
Reading less than a whole segment used to be impossible, so a chat whose newest segment holds 29,000 rows
(in-place compaction keeps one segment growing) read 520 MB for a 120-row page. The dedupe is still the one
definition here; only its input is smaller: the rows of an id range, plus every row linked to one of them.

Why the answer is the whole read's. The dedupe relates two rows only when they share

- a ``message_uid`` (own or in ``absorbed_message_uids``): uid groups, carriers, re-stated requests, removed copies;
- a timestamp: every display key and stored display identity holds it (rotation handoffs, removed copies);
- a forward ``display_order`` link of a verified legacy copy.

:meth:`_Window.close` follows those links from the loaded rows, in any segment and any state, until nothing new is
found, so every message with a row in the range is folded, hidden, placed and given its durable id as in the whole
read. A message's position is the id of one of its rows (or of a linked row) and never higher than any of its shown
rows, so the messages positioned inside the range are exactly the ones the whole read places there, in the same
order. The page is cut from those, and the range grows until it holds the page and one more message, or reaches the
end of the lineage. The one lineage-wide fact the dedupe uses, whether several segments hold uid occurrences, is
proved with one bounded probe per segment.

``absorbed_message_uids`` has no index, so a row that absorbed a message is found from the message only through the
fold's own uid or timestamp. A fold keeps those of the message next to the absorbed one
(``record_absorbed_message``), which is why ``_MARGIN`` rows on both sides of the range are loaded as well. Not
covered: a summary with its own uid and timestamp that absorbed a request further away than that.

Cost: rows around the page and their copies, and index probes per segment; never the size of a segment. The callers
fall back to the wider reads when this returns None: no uid index yet, a legacy timestamp, or no proof. An offset page
has to count the messages it skips, so it costs offset + limit.
"""

from __future__ import annotations

from typing import Any, Iterable, NamedTuple, Optional

from persistence.conversation.messages import TranscriptCursor
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.lineage_tail import _row_uids, slice_lineage_rows
from persistence.sqlite.conversation._store.messages import _REMOVED_IDENTITY_COLUMNS, _dedupe_display_generations
from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _in_one_read, _placeholders
from persistence.sqlite.conversation._store.uid_projection import UID_INDEX, _occurrence_sql, has_uid_index

_MARGIN = 16  # rows loaded past each end of the range (module docstring)
_PROOF_ROWS = 512  # rows of one segment the lineage proof inspects (the latest hit on real chats was row 181)
_MAX_ID = 2**63 - 1


class LineagePage(NamedTuple):
    rows: list[Any]
    has_more: bool
    first_ids: dict[int, int]
    sort_positions: dict[int, int]


class _Window:
    """The loaded rows of one lineage read, closed over the links the display dedupe follows."""

    def __init__(self, holder: StoreHolder, conn, session_ids: list[str]) -> None:
        self.holder, self.conn, self.session_ids = holder, conn, session_ids
        self.scope = f"session_id IN ({_placeholders(session_ids)})"
        self.rows: dict[int, Any] = {}
        self.asked: set[int] = set()
        self.uids: set[str] = set()
        self.stamps: set[float] = set()

    def _load(self, ids: Iterable[int]) -> list[Any]:
        """The not yet loaded rows among *ids*, in the column shapes the whole-lineage read uses."""
        fresh = sorted(set(ids) - self.asked)
        self.asked.update(fresh)
        loaded = []
        for chunk in _id_chunks(fresh):
            marks = _placeholders(chunk)
            loaded += self.conn.execute(
                f"SELECT * FROM messages WHERE id IN ({marks}){_DISPLAY_ACTIVE_CLAUSE}", chunk).fetchall()
            loaded += self.conn.execute(
                f"SELECT {_REMOVED_IDENTITY_COLUMNS} FROM messages WHERE id IN ({marks}) "
                "AND active = 0 AND compacted = 0", chunk).fetchall()
        self.rows.update((row["id"], row) for row in loaded)
        return loaded

    def _matching(self, index: str, column: str, values: Iterable[Any], extra: str = "") -> set[int]:
        found: set[int] = set()
        for chunk in _id_chunks(values):
            found.update(row[0] for row in self.conn.execute(
                f"SELECT id FROM messages INDEXED BY {index} WHERE {self.scope} "
                f"AND {column} IN ({_placeholders(chunk)}){extra}", (*self.session_ids, *chunk)))
        return found

    def close(self, ids: Iterable[int]) -> bool:
        """Load *ids* (a run of the lineage), every row linked to a loaded one, and what the rows beside the linked
        ones link to (module docstring). False when a link cannot be followed."""
        ids = set(ids)
        if not self._follow(ids):
            return False
        beside: set[int] = set()
        for row_id in self.rows.keys() - ids:  # in its own segment's order: other chats write ids in between
            segment = [self.rows[row_id]["session_id"]]
            beside.update(self.edge_ids(2, newest=True, bound=row_id - 1, segments=segment))
            beside.update(self.edge_ids(2, newest=False, bound=row_id, segments=segment))
        return self._follow(beside)

    def _follow(self, ids: Iterable[int]) -> bool:
        """Load *ids* and every row linked to a loaded one. False: a timestamp is not a number (a legacy row),
        which the timestamp probe cannot answer for."""
        fresh = self._load(ids)
        while fresh:
            if any(type(row["timestamp"]) not in (int, float) for row in fresh):
                return False
            uids = set().union(*map(_row_uids, fresh)) - self.uids
            stamps = {row["timestamp"] for row in fresh} - self.stamps
            self.uids |= uids
            self.stamps |= stamps
            linked = self._matching(UID_INDEX, "message_uid", uids, " AND message_uid IS NOT NULL")
            linked |= self._matching("idx_messages_session", "timestamp", stamps)
            linked |= self._matching("idx_messages_display_page", "display_order", [row["id"] for row in fresh],
                                     f"{_DISPLAY_ACTIVE_CLAUSE} AND active = 0 AND id < display_order")
            linked |= {row["display_order"] for row in fresh if not row["active"] and row["compacted"]
                       and (row["display_order"] or 0) > row["id"]}
            fresh = self._load(linked)
        return True

    def edge_ids(self, count: int, *, newest: bool, bound: int, segments: Optional[list[str]] = None) -> list[int]:
        """The *count* newest row ids of the lineage (or of *segments*) at or below *bound*, or the oldest above it,
        nearest first."""
        test, order = ("<=", "DESC") if newest else (">", "ASC")
        found: list[int] = []
        for sid in segments or self.session_ids:
            found += (row[0] for row in self.conn.execute(
                f"SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? AND id {test} ? "
                f"ORDER BY id {order} LIMIT ?", (sid, bound, count)))
        return sorted(found, reverse=newest)[:count]

    def display(self) -> tuple[list[Any], dict[int, int], dict[int, int]]:
        first_ids: dict[int, int] = {}
        positions: dict[int, int] = {}
        rows = _dedupe_display_generations(
            self.holder, [self.rows[row_id] for row_id in sorted(self.rows)], drop_removed=True, lineage=True,
            first_ids=first_ids, sort_positions=positions)
        return rows, first_ids, positions


def _several_segments_hold_occurrences(conn, session_ids: list[str]) -> bool:
    """Proof of ``UidGroups.lineage`` for the whole lineage: two segments with an occurrence whose uid no other row
    has (so no later-copy rule can skip it). Bounded per segment: one without uids costs one lookup, and only its
    oldest ``_PROOF_ROWS`` rows are inspected. False is "not proved", and the caller reads wider."""
    marks = _placeholders(session_ids)
    has_uids = f"SELECT 1 FROM messages INDEXED BY {UID_INDEX} WHERE session_id = ? AND message_uid IS NOT NULL LIMIT 1"
    sql = ("SELECT 1 FROM (SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? "
           f"ORDER BY id LIMIT {_PROOF_ROWS}) AS k CROSS JOIN messages AS f ON f.id = k.id WHERE {_occurrence_sql('f')} "
           f"AND NOT EXISTS (SELECT 1 FROM messages AS o INDEXED BY {UID_INDEX} WHERE o.session_id IN ({marks}) "
           "AND o.message_uid IS NOT NULL AND o.message_uid = f.message_uid AND o.id != f.id) LIMIT 1")
    held = 0
    for sid in reversed(session_ids):
        if conn.execute(has_uids, (sid,)).fetchone() is None:
            continue
        held += conn.execute(sql, (sid, *session_ids)).fetchone() is not None
        if held > 1:
            return True
    return False


def _cursor_bound(window: _Window, cursor: TranscriptCursor) -> Optional[int]:
    """The position the page before *cursor* ends at: that of the first message with its durable id, else its own."""
    durable = int(cursor.durable_id)
    # The row itself comes with the ones around it, unless it is no longer in the lineage.
    if not window.close([row_id for newest in (True, False)
                         for row_id in window.edge_ids(_MARGIN + 1, newest=newest, bound=durable)]):
        return None
    rows, first_ids, positions = window.display()
    return min((positions[row["id"]] for row in rows if first_ids[row["id"]] == durable), default=cursor.position)


def read_lineage_window_page(
    holder: StoreHolder,
    session_ids: list[str],
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
) -> Optional[LineagePage]:
    """The display page the whole-lineage read would cut, or None when only a wider read can answer (module
    docstring)."""
    if limit is None or limit < 0 or offset < 0:
        return None
    newest = latest or before_cursor is not None
    need = limit + 1 + (0 if before_cursor is not None else offset)

    def read(conn) -> Optional[LineagePage]:
        if not has_uid_index(conn) or not _several_segments_hold_occurrences(conn, session_ids):
            return None
        window = _Window(holder, conn, session_ids)
        bound: Optional[int] = _MAX_ID if newest else 0
        if before_cursor is not None:
            bound = _cursor_bound(window, before_cursor)
        if bound is None:
            return None
        beyond = window.edge_ids(_MARGIN, newest=not newest, bound=bound)
        count = need + need // 4 + 2 * _MARGIN
        while True:
            ids = window.edge_ids(min(count + _MARGIN, _MAX_ID), newest=newest, bound=bound)
            whole = len(ids) < count
            edge = (0 if newest else _MAX_ID) if whole else ids[count - 1]
            if not window.close([*ids, *beyond]):
                return None
            rows, first_ids, positions = window.display()
            low, high = sorted((bound, edge))
            page_rows = [row for row in rows if low <= positions[row["id"]] <= high]
            selected, has_more = slice_lineage_rows(page_rows, first_ids, positions, limit=limit, offset=offset,
                                                    latest=latest, before_cursor=before_cursor)
            if has_more or whole:
                return LineagePage(selected, has_more, first_ids, positions)
            # Hidden rows and older copies take no slot: ask for what this range's density says, and an eighth more.
            # At most double: a rewound tail shows nothing, which says nothing about the rows before it.
            estimate = count * max(need, len(page_rows)) // max(1, len(page_rows)) + count // 8 + _MARGIN
            count = min(2 * count, estimate)

    return _in_one_read(holder, read)
