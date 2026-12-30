"""The whole-transcript verbs of the messages repository: replace, compact, prune rewrites, user-turn rewinds, the
marker purge, and the display-index reads (display generations, segment pages, handoff and tool-call lookups, cursor
state). A mixin of ``SQLiteV2MessageRepository``.

On the log a display slot is an entry's seq and a message's durable id is the id of its first stored row (the oldest
row carrying its ``message_uid``), which no compaction or rewind moves.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional, Sequence

from persistence import MessageId, RewindRefused, SessionId
from persistence.conversation.messages import (
    CompactionResult, ConversationRequest, HeldCoverage, HeldMessage, MarkerPurgeReport, NewMessage, PagedMessage, PrunedRowChange,
    PruneRewriteResult, ReplaceMode, ReplaceResult, RewindPlan, RowStamp, RewindTargetUnavailable, SegmentPage, TranscriptRow,
    UserTurnRewind, Watermark,
)
from persistence.core.errors import RewindRefusalReason
from persistence.core.identity import JsonValue
from session_rules.turns import classify_summary_content

from .. import sql_registry
from .._backend import translated
from . import _messages_rewrites as rewrites
from . import _messages_reads as reads
from ._messages_compact import compact
from ._messages_display import DisplayIndex, display_set, has_copies, replay_filters
from ._messages_rows import (
    _HEAD, LATER_TEXT_COPY, LIVE_CARRY_SLOT, SEQ_MAX, Row, carried_to, display_index, load_ids, load_page, on_display,
)
from ._parts import SUMMARY_SLOT
from ._messages_wire import conversation, openai_messages, transcript_row

__all__ = ["TranscriptVerbs", "durable_ids"]


def durable_ids(rows: Sequence[Row]) -> dict[int, int]:
    """Each row's durable id: the id of the oldest row carrying its uid (its own id when it carries none)."""
    first: dict[str, int] = {}
    for row in sorted(rows, key=lambda r: r.id):
        uid = row.cells.get("message_uid")
        if uid and uid not in first:
            first[uid] = row.id
    return {row.id: first.get(row.cells.get("message_uid") or "", row.id) for row in rows}


def _holds_handoff(row: Row) -> bool:
    if row.role not in ("user", "assistant"):
        return False
    return bool(row.cells.get("_compressed_summary")) or classify_summary_content(row.cells.get("content")) is not None


# A copy a display read shows: its content part is not for the model only (a compaction's carried copy of a row that
# stays shown is, and its original holds the slot: legacy shows the message there, main c428737fbc8, 98451e19046).
_SHOWN = "NOT EXISTS (SELECT 1 FROM parts h WHERE h.message_id = {}.id AND h.ordinal = 4 AND h.audience = 'model')"
# A copy that is an earlier row's text stripped by a build before durable carries (``LATER_TEXT_COPY``, main
# c187e96d5ca, c7af1b21152): the display page hides it and its original holds the slot, showing its text (legacy reads
# the message's newest copy into its first row's slot).
_TEXT_COPY = "EXISTS (SELECT 1 FROM messages m WHERE m.id = {}.id AND " + LATER_TEXT_COPY + ")"
# A replay a live-carry marker names that a later compaction carried again (its own marker names a newer replay):
# legacy links a replay to the row it replays only, so the older link no longer reaches it (main c643c534b46).
_CARRIED_ON = ("EXISTS (SELECT 1 FROM messages e2 INDEXED BY messages_edit_target CROSS JOIN parts p2 "
               "ON p2.message_id = e2.id AND p2.ordinal = " + str(LIVE_CARRY_SLOT) + " "
               "WHERE e2.session_id = {0}.session_id AND e2.kind = 'edit' AND e2.to_seq = {0}.seq "
               "AND e2.edit_op = 'display' AND p2.audience = 'display')")

# The seq of the newest shown copy of a durable row: a row with its uid, or the replay its live-carry marker names (a
# uid-less exact replay keeps its own minted uid since main c643c534b46, 4ff2f59bca6, linked by the marker only, as
# legacy links it by ``display_order``; a summary the marker names restates the row and is no copy; a replay carried
# on by a later compaction is no longer linked). The row's own seq when it has neither; None when the row is not the
# session's. ``_HEAD`` (the session's hidden ranges) serves the stripped-copy test only.
_SHOWN_COPY = sql_registry.declare(
    "messages.segment.shown_copy", "user read",
    f"""WITH {_HEAD}
SELECT MAX(s) FROM (
    SELECT c.seq AS s FROM messages o CROSS JOIN messages c INDEXED BY messages_legacy_uid
        ON c.session_id = o.session_id AND c.legacy_uid = o.legacy_uid
    WHERE o.id = :id AND o.session_id = (SELECT v FROM r) AND {_SHOWN.format("c")} AND NOT {_TEXT_COPY.format("c")}
    UNION ALL
    SELECT o.seq FROM messages o WHERE o.id = :id AND o.session_id = (SELECT v FROM r)
    UNION ALL
    SELECT c.seq FROM messages o CROSS JOIN messages e INDEXED BY messages_edit_target
        ON e.session_id = o.session_id AND e.kind = 'edit' AND e.to_seq = o.seq
    CROSS JOIN parts p ON p.message_id = e.id AND p.ordinal = {LIVE_CARRY_SLOT}
    CROSS JOIN messages c ON c.id = CAST(p.body AS INTEGER)
    WHERE o.id = :id AND o.session_id = (SELECT v FROM r) AND e.edit_op = 'display' AND p.audience = 'display'
      AND c.session_id = o.session_id AND {_SHOWN.format("c")} AND NOT {_CARRIED_ON.format("c")}
      AND NOT EXISTS (SELECT 1 FROM parts s WHERE s.message_id = c.id AND s.ordinal = {SUMMARY_SLOT}))""",
    reason="one durable row (a rowid seek), its copies (a messages_legacy_uid range) and its display edits' markers "
           "(a messages_edit_target range, each part and copy a primary-key seek); r is the one-row resolved session; "
           "the session's cover list is read only for a copy whose uid was written twice",
    expect="SEARCH c USING INDEX messages_legacy_uid (session_id=? AND legacy_uid=?)",
)
# Per uid of a page: its message's durable id (its first row), the seq of its newest shown copy and the id of its
# newest stripped copy (tag 0); per carried original of the page (a JSON array of [id, marked copy id]): the seq of
# the shown replay its marker names (tag 1), as ``_SHOWN_COPY`` reads it; per row of the page a live-carry marker
# names (the replay of a carried tail row, shown in its own place: main c643c534b46, 4ff2f59bca6): its original's
# durable id (tag 2), found among the session's display edits written after the page's first row.
_COPIES = sql_registry.declare(
    "messages.segment.copies", "user read",
    f"""WITH {_HEAD}
SELECT 0, o.legacy_uid, MIN(o.id), MAX(CASE WHEN {_SHOWN.format("o")} AND NOT {_TEXT_COPY.format("o")} THEN o.seq END),
       MAX(CASE WHEN {_SHOWN.format("o")} AND {_TEXT_COPY.format("o")} THEN o.id END)
FROM json_each(:uids) j
CROSS JOIN messages o INDEXED BY messages_legacy_uid
    ON o.session_id = :sid AND o.legacy_uid = j.value
GROUP BY o.legacy_uid
UNION ALL
SELECT 1, j.value ->> 0, j.value ->> 0, c.seq, NULL FROM json_each(:marked) j
CROSS JOIN messages c ON c.id = j.value ->> 1
WHERE c.session_id = :sid AND {_SHOWN.format("c")}
  AND NOT EXISTS (SELECT 1 FROM parts s WHERE s.message_id = c.id AND s.ordinal = {SUMMARY_SLOT})
UNION ALL
SELECT 2, CAST(p.body AS INTEGER),
       COALESCE((SELECT MIN(f.id) FROM messages f INDEXED BY messages_legacy_uid
                 WHERE f.session_id = :sid AND f.legacy_uid = o.legacy_uid), o.id), 0, NULL
FROM messages e INDEXED BY messages_edits
CROSS JOIN parts p ON p.message_id = e.id AND p.ordinal = {LIVE_CARRY_SLOT}
CROSS JOIN messages o ON o.session_id = :sid AND o.seq = e.to_seq
WHERE e.session_id = :sid AND e.kind != 'message' AND e.kind = 'edit' AND e.seq > :first
  AND e.edit_op = 'display' AND p.audience = 'display'
  AND p.body IN (SELECT CAST(value AS TEXT) FROM json_each(:ids))""",
    reason="the page's uids only (a JSON array bounded by the page), each a messages_legacy_uid range of its copies; "
           "the grouping sorts those copies; then the page's carried originals (a JSON array bounded by the page), "
           "each copy a rowid seek; then the session's edit entries past the page's first row (a messages_edits "
           "range of one session), each marker part a primary-key seek; the session's cover list is read only for a "
           "copy whose uid was written twice",
    expect="VIRTUAL TABLE INDEX",
)


def _copies(conn: Any, session_id: str, rows: Sequence[Row]) -> dict[Any, tuple[int, int, Optional[int]]]:
    """By uid: the message's first row id, newest shown copy's seq and newest stripped copy's id; by row id: the seq
    of the shown replay a carried original's marker names; by ``("copy", row id)``: the durable id of the original
    whose marker names it."""
    if not rows:
        return {}
    uids = sorted({row.cells["message_uid"] for row in rows if row.cells.get("message_uid")})
    marked = [[row.id, copy] for row in rows if (copy := carried_to(row.parts)) is not None]
    keys = {0: lambda k: k, 1: int, 2: lambda k: ("copy", int(k))}
    params = {"sid": session_id, "view": "display", "uids": json.dumps(uids), "marked": json.dumps(marked),
              "first": min(row.seq for row in rows), "ids": json.dumps([str(row.id) for row in rows])}
    return {keys[tag](key): (int(first), int(newest or 0), text)
            for tag, key, first, newest, text in conn.execute(_COPIES, params)}


def _indexed_segment_page(index: DisplayIndex, sid: str, *, latest: bool, after: Optional[tuple[int, int]], count: int,
                          inclusive: bool) -> SegmentPage:
    """A segment page off the session's display index (a session whose compactions left copies): the slots past the
    cursor's current slot (the message's best shown copy; the cursor's position when it is gone), in slot order."""
    position = None
    if after is not None:
        found = index.cursor_slot(int(after[1]))
        position = int(after[0]) if found is None else found
        if inclusive:
            position += 1 if latest else -1
    past = [s for s in index.slots if position is None or (s[0] < position if latest else s[0] > position)]
    raw = past[::-1][:count][::-1] if latest else past[:count]
    messages = conversation(openai_messages([r for _s, _d, r in raw], session_id=sid, include_row_ids=True))
    paged = tuple(PagedMessage(message=m, position=s, durable_id=MessageId(d)) for (s, d, _r), m in zip(raw, messages))
    edge = None if not raw else (raw[0][0], raw[0][1]) if latest else (raw[-1][0], raw[-1][1])
    return SegmentPage(messages=paged, full=len(raw) == count, edge=edge, start=raw[0][0] if raw else None)


class TranscriptVerbs:
    """Whole-transcript verbs; the host class provides ``_holder()``, ``_read()``, ``_rows()``,
    ``active_message_ids()`` and ``read_conversation()``."""

    _holder: Any
    _read: Any
    _rows: Any
    active_message_ids: Any
    read_conversation: Any

    # ---------------------------------------------------------------- display-index reads

    def _segment_rows(self, conn: Any, segment_ids: Sequence[SessionId]) -> list[Row]:
        rows: list[Row] = []
        for sid in dict.fromkeys(str(s) for s in segment_ids):
            rows += load_page(conn, sid, view="all")[0]
        rows.sort(key=lambda row: row.id)
        return rows

    def display_generations(self, session_id: SessionId, lineage_ids: Sequence[SessionId]) -> tuple[PagedMessage, ...]:
        with self._read() as conn:
            rows = self._segment_rows(conn, lineage_ids or [session_id])
        durable: dict[int, int] = {}
        shown = display_set(rows, first_ids=durable)
        dicts = replay_filters(openai_messages(shown, session_id=str(session_id), include_row_ids=True), ancestors=True)
        firsts = [durable.get(d["_row_id"], d["_row_id"]) for d in dicts]
        return tuple(PagedMessage(message=m, position=first, durable_id=MessageId(first))
                     for m, first in zip(conversation(dicts), firsts))

    def transcript_segment_page(self, session_id: SessionId, *, latest: bool, after: Optional[tuple[int, int]],
                                count: int, inclusive: bool = False) -> SegmentPage:
        sid, count = str(session_id), max(0, int(count))
        window: list[tuple[int, int, Row]] = []
        with self._read() as conn:
            lo, hi = 0, SEQ_MAX
            if after is not None:
                position, durable_id = after
                shown = conn.execute(_SHOWN_COPY, {"sid": sid, "view": "display",
                                                   "id": int(durable_id)}).fetchone()[0]
                edge = int(shown) if shown is not None else int(position)
                keep_edge = inclusive or shown is None
                if latest:
                    hi = edge + 1 if keep_edge else edge
                else:
                    lo = edge - 1 if keep_edge else edge
            while len(window) < count:
                need = count - len(window)
                rows, _covers = load_page(conn, sid, view="display", latest=latest, after=lo, before=hi, limit=need)
                if not rows:
                    break
                copies = _copies(conn, sid, rows)
                texts: dict[int, Row] = {}
                stripped = sorted({c[2] for c in copies.values() if c[2] is not None})
                if stripped:                                 # a pre-fix split on the page: its copy's text
                    texts = {r.id: r for r in load_ids(conn, sid, stripped)[0]}
                for row in (reversed(rows) if latest else rows):
                    uid = row.cells.get("message_uid")
                    first, newest, text = copies.get(uid, (row.id, row.seq, None)) if uid else (row.id, row.seq, None)
                    newest = max(newest, copies.get(row.id, (0, 0, None))[1])
                    if carried_to(row.parts) is None:        # a replay carried on keeps its own durable id
                        first = min(first, copies.get(("copy", row.id), (first, 0, None))[0])
                    if text in texts and texts[text].seq > row.seq:
                        row.cells["content"] = texts[text].cells["content"]
                    if newest == row.seq and len(window) < count:
                        window.append((row.seq, first, row))
                if len(rows) < need:
                    break
                if latest:
                    hi = rows[0].seq
                else:
                    lo = rows[-1].seq
        ordered = sorted(window, key=lambda slot: slot[0])
        messages = conversation(openai_messages([r for _s, _d, r in ordered], session_id=sid, include_row_ids=True))
        paged = tuple(PagedMessage(message=m, position=s, durable_id=MessageId(d))
                      for (s, d, _r), m in zip(ordered, messages))
        edge_slot = (window[-1][0], window[-1][1]) if window else None
        return SegmentPage(messages=paged, full=len(window) >= count, edge=edge_slot,
                           start=min(s for s, _d, _r in window) if window else None)

    def transcript_handoff_rows(self, shown_ids: Sequence[MessageId],
                                segment_ids: Sequence[SessionId]) -> Mapping[MessageId, tuple[TranscriptRow, ...]]:
        with self._read() as conn:
            rows = [on_display(row) for row in self._segment_rows(conn, segment_ids)]
        by_id = {row.id: row for row in rows}
        out: dict[MessageId, tuple[TranscriptRow, ...]] = {}
        for shown_id in sorted(int(i) for i in shown_ids):
            row = by_id.get(shown_id)
            if row is None:
                continue
            uid = row.cells.get("message_uid")
            candidates = [r for r in rows if r.id <= row.id and (r is row or (uid and r.cells.get("message_uid") == uid))
                          and _holds_handoff(r)]
            if candidates:
                out[MessageId(shown_id)] = tuple(transcript_row(r) for r in candidates)
        return out

    def transcript_handoffs_shown_before(self, session_id: SessionId, before: int,
                                         handoffs: Sequence[tuple[Optional[str], JsonValue]]) -> tuple[TranscriptRow, ...]:
        with self._read(snapshot=False) as conn:                     # one page statement
            index = display_index(conn, str(session_id))
        rows = sorted(index.rows.values(), key=lambda r: r.id)
        chosen = {row.id: slot for slot, _durable, row in index.slots}
        uids = {uid for uid, _content in handoffs if uid}
        contents = [content for uid, content in handoffs if not uid]
        found: list[Row] = []
        for copy in rows:
            uid = copy.cells.get("message_uid")
            # A uid-less handoff matches only uid-less stored copies, by content.
            if not _holds_handoff(copy) or not (uid in uids or (not uid and copy.cells.get("content") in contents)):
                continue
            if any(chosen[w.id] < before for w in rows if w.id in chosen
                   and (w.id == copy.id or (uid and w.cells.get("message_uid") == uid and w.id > copy.id))):
                found.append(copy)
        return tuple(transcript_row(r) for r in found)

    def transcript_tool_calls_before(self, segment_ids: Sequence[SessionId], before_id: MessageId, *,
                                     limit: int = 16) -> tuple[tuple[Optional[str], Optional[str]], ...]:
        with self._read(snapshot=False) as conn:                     # one statement
            return tuple(reads.tool_calls_before(conn, [str(s) for s in dict.fromkeys(segment_ids)], int(before_id),
                                                 max(0, limit)))

    def transcript_cursor_state(self, session_id: SessionId, through_id: MessageId,
                                lineage_ids: Sequence[SessionId]) -> tuple[int, int, int]:
        live = inactive = revision = 0
        with self._read() as conn:
            for sid in dict.fromkeys(str(s) for s in (lineage_ids or [session_id])):
                through = int(through_id) if sid == str(session_id) else reads.SEQ_MAX
                own_live, own_inactive = reads.cursor_counts(conn, sid, through)
                live, inactive = live + own_live, inactive + own_inactive
                revision += reads.conversation_revision(conn, sid, include_lineage=False).transcript_revision
        return live, inactive, revision

    # ---------------------------------------------------------------- whole-transcript rewrites

    def replace_transcript(self, session_id: SessionId, messages: Sequence[NewMessage], mode: ReplaceMode, *,
                           reject_active_turn_lease: bool = False) -> ReplaceResult:
        with translated():
            return rewrites.replace(self._holder(), str(session_id), messages, mode,
                                    reject_active_turn_lease=reject_active_turn_lease)

    def compact(self, session_id: SessionId, replacement: Sequence[NewMessage], *, watermark: Optional[Watermark] = None,
                carried_tail_count: int = 0, lock_holder: Optional[str] = None,
                model_config_patch: Optional[Mapping[str, JsonValue]] = None, carried: Sequence[HeldMessage] = (),
                coverage: Optional[HeldCoverage] = None,
                held_for_cas: Optional[Sequence[HeldMessage]] = None,
                system_prompt: Optional[str] = None) -> CompactionResult:
        with translated():
            return compact(self._holder(), str(session_id), replacement, watermark=watermark,
                           carried_tail_count=carried_tail_count, lock_holder=lock_holder,
                           model_config_patch=model_config_patch, carried=carried, coverage=coverage,
                           held_for_cas=held_for_cas, system_prompt=system_prompt)

    def rewrite_pruned_rows(self, session_id: SessionId, changes: Sequence[PrunedRowChange], *,
                            model_config_patch: Optional[Mapping[str, JsonValue]] = None,
                            turn_lease_holder: Optional[str] = None,
                            turn_lease_ttl_seconds: float = 300.0) -> PruneRewriteResult:
        with translated():
            return rewrites.rewrite_pruned(self._holder(), str(session_id), changes,
                                           model_config_patch=model_config_patch,
                                           lease_holder=turn_lease_holder or None, ttl_s=turn_lease_ttl_seconds)

    def purge_stale_tool_call_markers(self, *, dry_run: bool = False, backup: bool = True) -> MarkerPurgeReport:
        with translated():
            return rewrites.purge_markers(self._holder(), dry_run=dry_run, backup=backup)

    def rewritten_held_row_ids(self, session_id: SessionId, held: Sequence[HeldMessage]) -> tuple[MessageId, ...]:
        with translated(), self._read(snapshot=False) as conn:       # one page statement
            return rewrites.rewritten_held(conn, str(session_id), held)

    def plan_user_turn_rewind(self, session_id: SessionId, user_ordinal: int, *,
                              warm_history: Optional[Sequence[Mapping[str, Any]]] = None,
                              require_retryable: bool = False, require_composite: bool = False) -> RewindPlan:
        with _rewind_refusals(session_id), translated():
            plan = self._plan_rewind(session_id, user_ordinal, warm_history=warm_history,
                                     require_retryable=require_retryable, require_composite=require_composite)
        return RewindPlan(
            target_row_id=MessageId(plan["target_row_id"]),
            expected_active_ids=tuple(MessageId(i) for i in plan["expected_active_ids"]),
            expected_target_content=plan["expected_target_content"], scaffold=plan["scaffold"],
            prefix=tuple(plan["prefix"]), durable_prefix=tuple(plan["durable_prefix"]), live_view=plan["live_view"],
            live_text=plan["live_text"], durable_user=tuple(plan["durable_user"]), user_ordinal=plan["user_ordinal"])

    def _plan_rewind(self, session_id: SessionId, user_ordinal: int, **kwargs: Any) -> dict[str, Any]:
        """The rewind plan on its three durable reads (the active ids, then the stored and the repaired projection
        through ``read_conversation``); the write pins what they read."""
        expected = self.active_message_ids(session_id)
        stored, durable = ([m.as_openai_message() for m in self.read_conversation(
            session_id, ConversationRequest(include_row_ids=True, repair_alternation=repair))]
            for repair in (False, True))
        return rewrites.plan_from(expected, stored, durable, user_ordinal, **kwargs)

    def _rewind_to(self, session_id: SessionId, plan: Mapping[str, Any]) -> tuple[int, Optional[RowStamp]]:
        """The pinned rewind write: the rows rewound and the scaffold's stamp (None without a scaffold)."""
        return rewrites.rewind_write(self._holder(), str(session_id), plan)

    def rewind_user_turn(self, session_id: SessionId, user_ordinal: int, *,
                         warm_history: Optional[Sequence[Mapping[str, Any]]] = None, require_retryable: bool = False,
                         require_composite: bool = False, adopt_row_ids: bool = False) -> UserTurnRewind:
        with _rewind_refusals(session_id), translated():
            plan = self._plan_rewind(session_id, user_ordinal, warm_history=warm_history,
                                     require_retryable=require_retryable, require_composite=require_composite)
            rewound, stamp = self._rewind_to(session_id, plan)
            out = rewrites.rewind_result(plan, rewound, stamp, warm=warm_history is not None,
                                         adopt_row_ids=adopt_row_ids)
        return UserTurnRewind(prefix=out["prefix"], live_view=out["live_view"], live_text=out["live_text"],
                              rewound_count=out["rewound_count"], turns_undone=out["turns_undone"])

    def retain_refused_turn_for_display(self, session_id: SessionId, *, notice: str,
                                        boundary_row_id: Optional[MessageId] = None) -> bool:
        with _rewind_refusals(session_id), translated():
            return rewrites.retain_refused(self._holder(), str(session_id), notice=notice,
                                           boundary_row_id=None if boundary_row_id is None else int(boundary_row_id))


_REWIND_REASONS: dict[str, RewindRefusalReason] = {
    rewrites.HISTORY_CHANGED: "history_changed",
    "active transcript changed before the rewind could be persisted": "history_changed",
    "rewind target has no durable row identity": "target_unidentified",
    "rewind target changed before it could be persisted": "target_changed",
    "rewind did not retain its compaction handoff": "handoff_lost",
}


@contextmanager
def _rewind_refusals(session_id: SessionId) -> Iterator[None]:
    """A rewind's precondition failures as the contract's refusals."""
    try:
        yield
    except rewrites.RewindTargetUnavailableError as exc:
        raise RewindTargetUnavailable(str(exc)) from exc
    except RuntimeError as exc:
        reason = _REWIND_REASONS.get(str(exc))
        if reason is None:
            raise
        raise RewindRefused(SessionId(session_id), reason, str(exc)) from exc
