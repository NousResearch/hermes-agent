"""``compact``: replace the live transcript with a compactor's replacement, proving which rows it covered.

The rules are the legacy store's, read off the log. Rows the replacement summarized are archived (one cover entry over
the live range: the ``compaction`` entry that is the summary row, or a ``prune`` cover when the replacement is empty);
the originals of rows it carries verbatim are rewound (``rewind`` covers, which win over the archive), so search and
display see each message once. Which rows are covered:

- With a ``coverage`` proof, the named ids plus the rows its unresolved held messages resolve to (a retired record,
  a merged user run, or a persisted message's one content match); a proof that cannot be named falls back to the
  watermark. Every other live row is unseen.
- Without one, the live rows up to ``watermark`` (all of them without a watermark); the rest are unseen.

An unseen row a replacement message already carries is claimed instead of cloned: strongly when the message names it
(``repair_target``, else its uid) with its identity and replays its sidecars (the original is rewound), weakly when
the compressor's rewrite explains the difference (archived as history). The carried tail's originals are rewound: the
``carried`` held messages resolved to live rows, then the newest covered rows for each tail slot no claim filled.
Every other unseen row is cloned after the replacement, keeping its uid. A carried message that joins several replies
for the model is written for the model only, archived copies of the replies before it (``_messages_joins``).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import replace as dc_replace
from typing import Any, Mapping, Optional, Sequence, cast

from persistence import CompressionInProgress, HeldRowRewritten, MessageId, RowVisibility, SessionId, SessionRowMissing
from persistence.conversation.messages import (
    CompactionResult, HeldCoverage, HeldMessage, NewMessage, RowStamp, Watermark,
)
from session_rules.timestamps import strip_leading_timestamp_prefixes
from session_rules.turns import STEER_DISPLAY_KIND, _loaded_view_content

from ..housekeeping.projections_maint import bump_session_projection_revision
from ._messages_append import _CLONE_SLOTS, _slots, drop_shadowed_checkpoints, encode
from ._messages_display import _restated_uids, display_key, handoff_key, model_only
from ._messages_joins import as_joined, marked, repaired_replies
from ._messages_log import append_edit, fence, insert_parts, transcript_write
from ._messages_rows import LIVE_CARRY_SLOT, Row, carried_to, on_display
from ._messages_rewrites import (
    _COMPACTION, _LEASES, _clone, _cover, _insert, _patch_config, _retire, _rows, carry_reactions, held_mismatches,
    held_reactions,
)
from ._parts import (
    CONTENT_SLOT, DISPLAY_METADATA_SLOT, RAW_TOOL_CALLS_SLOT, TEXT_SLOT_ORDINALS, TOOL_FIELDS_SLOT, Part,
    _epoch as _epoch_of, cells_from_parts, entry_role, epochs, row_snapshot, summary_stamps, unset_part_at,
)
from ._payloads import fill, spill

__all__ = ["compact"]

_SIDECARS = ("reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items", "codex_message_items")
_TEXT_PARTS = {"text", "input_text", "output_text"}
_IMAGE_PARTS = {"image_url", "input_image", "image"}


# ------------------------------------------------------------------ identities

def _calls(calls: Any) -> Optional[str]:
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except ValueError:
            return calls or None
    return json.dumps(list(calls), sort_keys=True) if calls else None


def _row_key(row: Row) -> tuple:
    """A stored row's identity: role, content through the load lens, call id and calls."""
    return (row.role, _hashable(_loaded_view_content(row.role, row.cells.get("content"))),
            row.cells.get("tool_call_id") or None, _calls(row.cells.get("tool_calls")))


def _key(message: Any) -> tuple:
    """A held or replacement message's identity, as ``_row_key`` reads a row."""
    return (message.role, _hashable(_loaded_view_content(message.role, message.content)), message.tool_call_id or None,
            _calls(message.tool_calls))


def _hashable(content: Any) -> Any:
    """Structured content as its stored bytes (key order kept: reordered keys are another message), so keys hash."""
    return content if content is None or isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") in _TEXT_PARTS)
    return ""


def _holds_as_block(inner: str, outer: str) -> bool:
    """Whether ``inner`` sits in ``outer`` as whole lines (blank edges count as line edges)."""
    start = outer.find(inner)
    while start != -1:
        end = start + len(inner)
        if not outer[:start].rpartition("\n")[2].strip() and not outer[end:].partition("\n")[0].strip():
            return True
        start = outer.find(inner, start + 1)
    return False


def _images_replaced(stored: Any, held: Any) -> bool:
    """Whether ``held`` is ``stored`` with at least one image part swapped for a text part, all else equal."""
    if not (isinstance(stored, list) and isinstance(held, list)) or len(stored) != len(held):
        return False
    swapped = False
    for was, now in zip(stored, held):
        if was == now:
            continue
        if not (isinstance(was, dict) and was.get("type") in _IMAGE_PARTS and isinstance(now, dict)
                and now.get("type") == "text"):
            return False
        swapped = True
    return swapped


# ------------------------------------------------------------------ claims on unseen rows

class _Replacement:
    """The replacement as the claims read it: each message, its parts and the cells they would store."""

    def __init__(self, messages: Sequence[NewMessage], parts: Sequence[Sequence[Any]], uids: Sequence[Any]) -> None:
        self.messages = list(messages)
        self.cells = [cells_from_parts({"role": entry_role(m.role), "created_at": 0.0, "token_count": None,
                                        "finish_reason": None, "legacy_uid": u.message_uid, "kind": "message"}, p)
                      for m, p, u in zip(messages, parts, uids)]
        self.by_row: dict[int, int] = {}
        self.by_uid: dict[str, list[int]] = {}
        for i, m in enumerate(self.messages):
            target = m.repair_target
            if type(target) is int and target > 0:
                self.by_row.setdefault(int(target), i)
            elif m.message_uid:
                self.by_uid.setdefault(m.message_uid, []).append(i)

    def replays_as(self, row: Row, index: int, same_content: bool) -> bool:
        """Whether message ``index`` replays the sidecars the next request would read from ``row``."""
        cells, message = self.cells[index], self.messages[index]
        if any(cells.get(c) is not None and cells.get(c) != row.cells.get(c) for c in _SIDECARS):
            return False
        row_api = row.cells.get("api_content")
        row_api = None if row_api == row.cells.get("content") else row_api
        held_api = cells.get("api_content")
        held_api = None if held_api == message.content else held_api
        if held_api is not None or row_api is None:
            return held_api == row_api
        return not same_content or message.content == row_api

    def strong(self, row: Row, claimed: set[int]) -> Optional[int]:
        """The unclaimed message naming ``row`` (by ``repair_target``, else its uid) that replays exactly as it."""
        key = _row_key(row)
        named = self.by_row.get(row.id)
        candidates = [named] if named is not None and _key(self.messages[named]) == key else []
        uid = row.cells.get("message_uid")
        if uid:
            candidates += [i for i in self.by_uid.get(uid, ()) if _key(self.messages[i]) == key]
        return next((i for i in candidates if i not in claimed and self.replays_as(row, i, True)), None)

    def weak(self, row: Row, uid: str, claimed: set[int]) -> Optional[int]:
        """The one unclaimed message naming ``row`` whose difference the compressor's rewrite explains."""
        named = self.by_row.get(row.id)
        if named is not None and self.messages[named].message_uid == uid:
            candidates = [named]
        else:
            candidates = list(self.by_uid.get(uid, ()))
        candidates = [i for i in candidates if i not in claimed]
        if len(candidates) != 1 or not self._rewrite_explains(row, candidates[0]):
            return None
        return candidates[0]

    def _rewrite_explains(self, row: Row, index: int) -> bool:
        message = self.messages[index]
        if (message.role, message.tool_call_id or None) != (row.role, row.cells.get("tool_call_id") or None):
            return False
        if _calls(message.tool_calls) != _calls(row.cells.get("tool_calls")):
            return False
        stored = _loaded_view_content(row.role, row.cells.get("content"))
        content = _loaded_view_content(row.role, message.content)
        if not self.replays_as(row, index, stored == content):
            return False
        if _images_replaced(stored, content):
            return True
        if message.db_row_snapshot != row.snapshot:        # only a copy of the row's current version
            return False
        stored_text = _text(stored)
        return bool(stored_text.strip()) and _holds_as_block(stored_text, _text(content))


def _claims(replacement: _Replacement, unseen: Sequence[Row], active: Sequence[Row]) -> tuple[dict[int, int], set[int]]:
    """Unseen rows the replacement carries -> ``({row id: message index}, weakly claimed ids)``."""
    if not unseen or not replacement.messages:
        return {}, set()
    carried: dict[int, int] = {}
    for row in unseen:
        index = replacement.strong(row, set(carried.values()))
        if index is not None:
            carried[row.id] = index
    unseen_ids = {r.id for r in unseen}
    named = set(replacement.by_uid) | {replacement.messages[i].message_uid for i in replacement.by_row.values()}
    elsewhere = {r.cells.get("message_uid") for r in active if r.id not in unseen_ids and r.cells.get("message_uid")}
    counts = Counter(r.cells.get("message_uid") for r in unseen if r.cells.get("message_uid"))
    weak: set[int] = set()
    for row in unseen:
        uid = row.cells.get("message_uid")
        if row.id in carried or not uid or counts[uid] != 1 or (uid in named and uid in elsewhere):
            continue
        index = replacement.weak(row, uid, set(carried.values()))
        if index is not None:
            carried[row.id] = index
            weak.add(row.id)
    return carried, weak


# ------------------------------------------------------------------ coverage proofs

def _resolve_carried(active: Sequence[Row], carried: Sequence[HeldMessage], plan: _Replacement) -> list[int]:
    """Live originals of the carried held messages, rewound as carried unchanged. A held message with a uid names the
    live row with that uid (the one it names by row id when the uid has several) whose payload it carries and whose
    sidecars its replacement message replays; one without a uid (written before uids) names its row id, else the one
    live row at its timestamp, when the payload matches. Never a row found by its text."""
    by_id = {r.id: r for r in active}
    by_uid: dict[str, list[Row]] = {}
    by_stamp: dict[float, list[Row]] = {}
    for r in active:
        if r.cells.get("message_uid"):
            by_uid.setdefault(r.cells["message_uid"], []).append(r)
        by_stamp.setdefault(float(r.cells["timestamp"]), []).append(r)
    out: list[int] = []
    for held in carried:
        key, rid = _key(held), None if held.row_id is None else int(held.row_id)
        if held.message_uid:
            rows = by_uid.get(held.message_uid, [])
            named = [i for i, m in enumerate(plan.messages) if m.message_uid == held.message_uid]
            full = next((i for i in named if plan.messages[i].repair_target == rid and rid is not None), None)
            if full is None and len(named) == 1:
                full = named[0]
            out += [r.id for r in rows if (len(rows) == 1 or r.id == rid) and _row_key(r) == key
                    and (full is None or plan.replays_as(r, full, True))]
            continue
        for found in ([by_id[rid]] if rid in by_id else [],
                      by_stamp.get(float(held.timestamp), []) if held.timestamp is not None else []):
            if len(found) == 1 and _row_key(found[0]) == key:
                out.append(found[0].id)
                break
    return list(dict.fromkeys(out))


def _retired_matches(active: Sequence[Row], retired: HeldMessage, mark: Optional[int]) -> list[int]:
    """Live rows (up to ``mark``) equal to a row the alternation repair retired without an id."""
    want_calls = list(retired.tool_call_ids)
    out = []
    for row in active:
        if row.role != retired.role or (mark is not None and row.id > mark):
            continue
        if (_loaded_view_content(row.role, row.cells.get("content")) or None) != (retired.content or None):
            continue
        if (row.cells.get("tool_call_id") or None) != (retired.tool_call_id or None):
            continue
        calls = json.loads(row.cells["tool_calls"]) if row.cells.get("tool_calls") else []
        if [c.get("id") for c in calls if isinstance(c, dict)] != want_calls:
            continue
        out.append(row.id)
    return out


def _merged_run(active: Sequence[Row], held: HeldMessage, mark: Optional[int]) -> Optional[list[int]]:
    """Live rows the alternation repair merged into ``held``: ``[]`` for none, None when ambiguous."""
    width, content = held.merged_durable_rows, held.content
    if held.role != "user" or not isinstance(content, str) or width < 2:
        return []
    content = strip_leading_timestamp_prefixes(content)        # the gateway renders a clock the stored rows lack
    retired: set[int] = set()
    for record in held.retired_durable_rows:
        if record.own_row:
            continue
        matches = _retired_matches(active, record, mark)
        if len(matches) != 1:
            return None
        retired.update(matches)
    rows = [(r.id, r.role, _loaded_view_content(r.role, r.cells.get("content"))) for r in active
            if (mark is None or r.id <= mark) and r.id not in retired]
    runs: list[list[int]] = []
    for start in range(len(rows)):
        merged = ""
        for end in range(start, len(rows)):
            _rid, role, part = rows[end]
            if role != "user" or not isinstance(part, str):
                break
            merged = f"{merged}\n\n{part}" if merged and part else (merged or part)
            if not content.startswith(merged):
                break
            if end - start + 1 == width:
                if merged == content:
                    runs.append([rows[i][0] for i in range(start, end + 1)])
                break
    if len(runs) > 1:
        return None
    return runs[0] if runs else []


def _proved(active: Sequence[Row], coverage: Optional[HeldCoverage],
            mark: Optional[int]) -> Optional[tuple[list[int], set[int]]]:
    """``(ids proved summarized, ids merged into another held message)``, or None when a durable held row cannot be
    named (the watermark path then archives what the compressor saw)."""
    if coverage is None:
        return None
    proved = [int(i) for i in coverage.covered_ids]
    merged_away: set[int] = set()
    for held in coverage.unresolved:
        if held.retired_row:
            matches = _retired_matches(active, held, mark)
            if len(matches) != 1:
                return None
            proved += matches
            if not held.own_row:
                merged_away.update(matches)
            continue
        if any(record.own_row for record in held.retired_durable_rows):
            continue
        run = _merged_run(active, held, mark)
        if run is None or (held.merged_durable_rows and not run):
            return None
        # The uid names the message first (main b913049e2f3): a row edited after the load (its version is not the
        # held snapshot and its payload differs) stays live. Text decides only when no live row carries the uid.
        named = [] if run or not held.message_uid else [
            r for r in active if r.cells.get("message_uid") == held.message_uid and (mark is None or r.id <= mark)]
        if named:
            proved += [r.id for r in named
                       if held.db_row_snapshot in (None, r.snapshot) or _row_key(r) == _key(held)]
            continue
        matches: list[int] = []
        if not run and isinstance(held.content, str):
            text = _loaded_view_content(held.role, held.content)
            # An unpersisted message never names a row with another uid, whatever its text.
            matches = [r.id for r in active if r.role == held.role and (mark is None or r.id <= mark)
                       and _loaded_view_content(r.role, r.cells.get("content")) == text
                       and (held.persisted or not held.message_uid
                            or r.cells.get("message_uid") in (None, "", held.message_uid))]
        if len(matches) > 1 or (held.persisted and len(matches) != 1 and not run):
            return None
        proved += matches or run
        merged_away.update(set(run[1:]) - {int(i) for i in held.absorbed_row_ids})
    return list(dict.fromkeys(proved)), merged_away


def _tail_originals(covered: list[int], tail: int, merged_away: set[int]) -> list[int]:
    """Newest covered rows behind ``tail`` carried messages; a message that merged rows stands for each of them."""
    width = tail
    while True:
        window = covered[-width:]
        need = tail + sum(1 for i in window if i in merged_away)
        if need <= width or width >= len(covered):
            return window
        width = need


def _uncounted(tail: Sequence[NewMessage]) -> int:
    """Durable rows behind the carried tail beyond one per message, which the watermark path's tail rewind widens
    by: a merged run's rows less the first and the ids it lists, plus the rows it stands for unnamed (a message with
    a ``repair_target`` is one row)."""
    return sum(max(0, m.merged_durable_rows - 1 - len(m.absorbed_row_ids)) + m.unnamed_durable_rows
               for m in tail if m.repair_target is None)


def _tail_slots(carried: Mapping[int, int], count: int, tail: int) -> int:
    """How many of the last ``tail`` replacement messages claim an unseen row."""
    return 0 if tail <= 0 else sum(1 for index in carried.values() if index >= count - tail)


def _edited_tail_slots(replacement: Sequence[NewMessage], tail: int, carried: Mapping[int, int],
                       unseen: Sequence[Row]) -> int:
    """How many of the last ``tail`` replacement messages no claim filled name a cloned unseen row by uid: that row
    was edited after the load, so the edit is cloned and the message has no summarized original for the positional
    tail rewind to take (legacy ``coverage._edited_tail_slots``, main b913049e2f3)."""
    uids = {r.cells.get("message_uid") for r in unseen if r.id not in carried} - {None, ""}
    claimed = set(carried.values())
    return sum(1 for i in range(max(0, len(replacement) - tail), len(replacement))
               if i not in claimed and replacement[i].message_uid in uids)


# ------------------------------------------------------------------ the write

def _replayed_rows(active: Sequence[Row], replacement: Sequence[NewMessage], parts: Sequence[Sequence[Any]],
                   uids: Sequence[Any], covered: Optional[set[int]], mark: Optional[int]) -> list[Optional[Row]]:
    """The one live row a replacement message from a client without uids replays verbatim (legacy
    ``legacy_display_copies``, main c643c534b46, 4ff2f59bca6: the same role, content, display kind, sidecars (display
    metadata included) and exact clock, at
    or below the watermark and among the covered rows when a proof names them). The message keeps that row's display
    slot and cursor, never its clock, and its uid only where the compaction retires the row (``compact``). Never a row
    matched by content alone: without an exact clock, or with two candidates, the message is new."""
    out: list[Optional[Row]] = [None] * len(replacement)
    candidates: dict[tuple, list[Row]] = {}
    for row in active:
        if (row.role in ("user", "assistant") and not row.cells.get("_compressed_summary")
                and row.cells.get("message_uid") and (mark is None or row.id <= mark)
                and (covered is None or row.id in covered)):
            candidates.setdefault(handoff_key(row), []).append(row)
    taken: set[int] = set()
    for i, (message, row_parts, uid) in enumerate(zip(replacement, parts, uids)):
        if (message.message_uid or message.repair_target is not None or message.compressed_summary
                or message.role not in ("user", "assistant") or _epoch_of(message.timestamp) is None):
            continue
        cells = cells_from_parts({"role": entry_role(message.role), "created_at": _epoch_of(message.timestamp),
                                  "token_count": None, "finish_reason": None, "legacy_uid": uid.message_uid,
                                  "kind": "message"}, row_parts)
        probe = Row(id=0, session_id="", seq=0, kind="message", cells=cells, visibility=RowVisibility.ACTIVE,
                    revision=0, parts=list(row_parts))
        found = candidates.get(handoff_key(probe), [])
        if (len(found) == 1 and found[0].id not in taken
                and found[0].cells.get("display_kind") == cells.get("display_kind")
                and _slots(found[0].parts, _CLONE_SLOTS) == _slots(row_parts, _CLONE_SLOTS)):
            taken.add(found[0].id)
            out[i] = found[0]
    return out


def _standing_for(row: Row, shown_by_key: Mapping[Optional[tuple], Sequence[Row]],
                  shown: Sequence[Row]) -> list[Row]:
    """The shown rows that stand for ``row`` on display: those of its own display identity, and a carried original
    whose live-carry marker names it (the copy itself is hidden), so a replay follows the whole display chain."""
    named = str(row.id)
    return [*shown_by_key.get(display_key(row), ()),
            *(r for r in shown if any(p.ordinal == LIVE_CARRY_SLOT and p.audience == "display" and p.body == named
                                      for p in r.parts))]


def _donor_meta(active: Sequence[Row], replacement: Sequence[NewMessage], message_uids: Sequence[Optional[str]],
                excluded: set[int]) -> list[Optional[float]]:
    """The timestamp a carried message takes from its message's live row, by its uid only (never a row matched by
    content: equal replies are separate messages): the row it names by ``repair_target`` first, else the earliest of
    its uid not yet taken. Rows in ``excluded`` (unseen appends, cloned instead) never donate; a message without a uid,
    or whose uid has no live row, keeps its own timestamp."""
    donors: dict[str, dict[int, float]] = {}
    for row in active:
        if row.cells.get("message_uid") and row.id not in excluded:
            donors.setdefault(row.cells["message_uid"], {})[row.id] = float(row.cells["timestamp"])
    out: list[Optional[float]] = [None] * len(replacement)
    order = sorted(range(len(replacement)), key=lambda i: type(replacement[i].repair_target) is not int)
    for i in order:
        message = replacement[i]
        available = donors.get(message_uids[i] or "")
        if not available:
            continue
        named = message.repair_target if type(message.repair_target) is int else None
        if named is not None:
            if named in available:
                out[i] = available.pop(named)
            continue
        out[i] = available.pop(min(available))
    return out


#: The slots a carried copy's cells take on its original's display (``_carried_cells``), in slot order.
_CARRIED_SLOTS = tuple(sorted({CONTENT_SLOT, TOOL_FIELDS_SLOT, *TEXT_SLOT_ORDINALS} - {LIVE_CARRY_SLOT}))


def _carried_cells(original: Row, stored: Sequence[Part], given: Sequence[Part]) -> list[Part]:
    """The cells a copy of ``original``'s message (its uid) shows in the original's slot where they differ from the
    original's as displays show it: its content (as stored, with the audience it was given before the copy was
    hidden), every text cell but the absorbed uids (the live-carry marker's slot), its tool calls and its tool fields,
    an unset part where the copy lacks one the original holds. Legacy shows the live copy there, its own identity and
    cells (main c428737fbc8, 98451e19046: a message is its uid, so an edit carried by compaction is the message's
    actionable version, #155151); the migration's carried pairs hold the same edit (``_fwd_entries._carry_parts``,
    036 N2)."""
    shown = {p.ordinal: p for p in original.parts}
    mine = {p.ordinal: p for p in stored}
    audience = next((p.audience for p in given if p.ordinal == CONTENT_SLOT), None)
    out = []
    for ordinal in _CARRIED_SLOTS:
        was, now = shown.get(ordinal), mine.get(ordinal)
        if now is None:
            if was is not None and ordinal != CONTENT_SLOT:
                out.append(unset_part_at(ordinal))
        elif was is None or (was.format, was.body, was.blob_sha256) != (now.format, now.body, now.blob_sha256):
            out.append(dc_replace(now, audience=audience) if ordinal == CONTENT_SLOT and audience else now)
    calls_were = [(p.ordinal, p.body, p.blob_sha256) for p in original.parts if p.ordinal >= RAW_TOOL_CALLS_SLOT]
    calls = [p for p in stored if p.ordinal >= RAW_TOOL_CALLS_SLOT]
    if [(p.ordinal, p.body, p.blob_sha256) for p in calls] != calls_were:    # an edit replaces every tool call
        out += calls or [unset_part_at(RAW_TOOL_CALLS_SLOT)]
    return out


def _durable_copies(active: Sequence[Row], replacement: Sequence[NewMessage], uids: Sequence[Any],
                    parts: Sequence[Sequence[Part]], times: Sequence[float]) -> list[list[Part]]:
    """Each replacement row's parts, a carried message's content stored as its live original's bytes when the message
    is that row restored for the model (legacy ``durable_copy``, main c187e96d5ca): the same uid, role, clock and
    display kind, neither a steer nor a summary, no tool calls, and the original's text stripped is the message's.
    Only the stored row changes; the model reads the message as given."""
    originals = {r.cells["message_uid"]: r for r in active
                 if r.role in ("user", "assistant") and r.cells.get("message_uid")}
    out = []
    for message, uid, row_parts, at in zip(replacement, uids, parts, times):
        original = originals.get(uid.message_uid or "")
        text = None if original is None else original.cells.get("content")
        if (original is not None and isinstance(text, str) and isinstance(message.content, str)
                and text != message.content
                and text.strip() == message.content and original.role == message.role
                and float(original.cells["timestamp"]) == at
                and original.cells.get("display_kind") == message.display_kind != STEER_DISPLAY_KIND
                and not message.compressed_summary and not message.tool_calls
                and not original.cells.get("_compressed_summary") and not original.cells.get("tool_calls")):
            stored = next(p for p in original.parts if p.ordinal == CONTENT_SLOT)
            row_parts = [dc_replace(p, format=stored.format, body=stored.body, blob_sha256=stored.blob_sha256,
                                    full=stored.full) if p.ordinal == CONTENT_SLOT else p for p in row_parts]
        out.append(list(row_parts))
    return out


def _insert_rows(conn: Any, session_id: str, messages: Sequence[NewMessage], uids: Sequence[Any],
                 parts: Sequence[Sequence[Part]], now: float, replies: Mapping[int, Sequence[Row]]) -> list[RowStamp]:
    """Append ``messages``, and archived copies of ``replies`` (by index) right before the join each stands for."""
    stamps: list[RowStamp] = []
    start = 0
    for index in [*sorted(replies), len(messages)]:
        stamps += _insert(conn, session_id, messages[start:index], uids[start:index], parts[start:index], now)
        if index in replies:
            _archive_copies(conn, session_id, replies[index], uids[index].message_uid, now)
        start = index
    return stamps


def _archive_copies(conn: Any, session_id: str, replies: Sequence[Row], join_uid: Optional[str], now: float) -> None:
    placed = _clone(conn, session_id, [as_joined(row, join_uid) for row in replies])
    _cover(conn, session_id, "prune", placed[0][1], placed[-1][1], now)


def _display_parts(session_id: str, rows: Sequence[Row], retired: set[int], replacement: Sequence[NewMessage],
                   plan: _Replacement, uids: Sequence[Any], parts: Sequence[Sequence[Part]], times: Sequence[float],
                   replayed: Sequence[Optional[Row]], model_marks: Mapping[int, bool],
                   ) -> tuple[list[list[Part]], list[tuple[int, int]], dict[tuple[int, int], Row]]:
    """Each replacement row's parts, the content of a copy of an already-shown row marked for the model only; the
    originals carried live as ``(seq, message index)``; and, by that pair, an original of the message as shown."""
    # Write-time DISPLAY dedupe so DISPLAY pages stay one bounded SQL query without whole-session hydration:
    # every carried-forward duplicate (tool stub or verbatim copy of an already-shown archived row) marks its
    # content part audience='model' so the original keeps its chronological first-row slot in DISPLAY; for a
    # verbatim non-tool carry, record a live-carry marker on the original after _insert (preserving row IDs) so
    # DISPLAY reports RowVisibility.ACTIVE while the carried copy stays live.
    shown_prior = [r for r in map(on_display, rows) if r.id not in retired
                   and r.visibility is not RowVisibility.REWOUND and not model_only(r)]
    shown_tools = {(r.cells.get("message_uid"), float(r.cells["timestamp"]))
                   for r in shown_prior if r.role == "tool" and r.cells.get("message_uid")
                   and r.cells.get("timestamp") is not None}
    shown_by_key: dict[Optional[tuple], list[Row]] = {}
    shown_by_uid: dict[str, list[Row]] = {}
    # A shown original whose live-carry marker names a live copy stands for that copy's uid too: a replay keeps
    # its own uid (main c643c534b46), and a later compaction naming it reaches the original's slot through it.
    uid_of = {r.id: r.cells.get("message_uid") for r in rows}
    marked_by_uid: dict[str, list[Row]] = {}
    for r in shown_prior:
        shown_by_key.setdefault(display_key(r), []).append(r)
        if (copy := carried_to(r.parts)) is not None and (copy_uid := uid_of.get(copy)):
            marked_by_uid.setdefault(copy_uid, []).append(r)
        if r.cells.get("message_uid"):
            shown_by_uid.setdefault(r.cells["message_uid"], []).append(r)
    live_carried_originals: list[tuple[int, int]] = []  # (orig_seq, replacement_index)
    shown_cells: dict[tuple[int, int], Row] = {}       # an original of the copy's message as displays show it
    write_parts: list[list[Part]] = []
    for idx, (msg, uid, row_parts, ts) in enumerate(zip(replacement, uids, parts, times)):
        probe_cells = dict(plan.cells[idx], timestamp=ts, message_uid=uid.message_uid)
        if idx in model_marks:
            probe_cells["display_metadata"] = next(
                (p.text for p in row_parts if p.ordinal == DISPLAY_METADATA_SLOT), None)
        probe_row = Row(id=0, session_id=session_id, seq=0, kind="message", cells=probe_cells,
                        visibility=RowVisibility.ACTIVE, revision=0, parts=list(row_parts))
        is_tool_stub = (msg.role == "tool" and bool(uid.message_uid)
                        and (uid.message_uid, float(ts)) in shown_tools)
        folded_uid_originals: list[Row] = []
        if not is_tool_stub and not model_only(probe_row):
            for r_uid in _restated_uids(probe_row):
                if r_uid in shown_by_uid:
                    folded_uid_originals.extend(shown_by_uid[r_uid])
            if not folded_uid_originals and probe_row.cells.get("_compressed_summary") and uid.message_uid in shown_by_uid:
                folded_uid_originals.extend(shown_by_uid[uid.message_uid])
            if (original := replayed[idx]) is not None:
                folded_uid_originals.extend(_standing_for(original, shown_by_key, shown_prior))
        same = () if (is_tool_stub or model_only(probe_row)) else list({r.id: r for r in (
            *shown_by_key.get(display_key(probe_row), ()), *marked_by_uid.get(uid.message_uid or "", ()))}.values())
        matched_seqs = () if (is_tool_stub or model_only(probe_row)) else tuple(
            dict.fromkeys(r.seq for r in (*same, *folded_uid_originals))
        )
        if is_tool_stub or matched_seqs:
            updated = [dc_replace(p, audience="model") if p.ordinal == CONTENT_SLOT else p for p in row_parts]
            if not any(p.ordinal == CONTENT_SLOT for p in updated):
                updated.append(Part(CONTENT_SLOT, "text", "plain", audience="model", body=""))
            write_parts.append(updated)
            for prev_seq in matched_seqs:
                live_carried_originals.append((prev_seq, idx))
            if not probe_row.cells.get("_compressed_summary") and not _restated_uids(probe_row):
                shown_cells.update(((r.seq, idx), r) for r in same if r.seq not in
                                   {f.seq for f in folded_uid_originals})
        else:
            write_parts.append(list(row_parts))
    return write_parts, live_carried_originals, shown_cells


def compact(holder: Any, raw_id: str, replacement: Sequence[NewMessage], *, watermark: Optional[Watermark],
            carried_tail_count: int, lock_holder: Optional[str], model_config_patch: Optional[Mapping[str, Any]],
            carried: Sequence[HeldMessage], coverage: Optional[HeldCoverage],
            held_for_cas: Optional[Sequence[HeldMessage]], system_prompt: Optional[str] = None) -> CompactionResult:
    """See ``MessageRepository.compact``. A given ``system_prompt`` lands in the compaction's own prefix entry, in its
    transaction (main a28d62ab85e)."""
    replacement = list(replacement)
    uids, encoded = encode(replacement)
    encoded = spill(holder, encoded, patience_s=60.0)
    now = time.time()
    tail = max(0, int(carried_tail_count))

    def write(conn: Any) -> CompactionResult:
        try:
            session_id = fence(conn, raw_id, holder=None, ttl_s=0.0, now=now, check_closed=False)
        except SessionRowMissing:
            if model_config_patch is not None:                      # the patch refuses before anything lands
                raise ValueError(f"Session not found: {raw_id}") from None
            if replacement:
                raise
            return CompactionResult(active_count=0, rows=())       # nothing to write: the id stays absent
        if lock_holder is not None:
            live = [(h, e) for res, h, e in conn.execute(_LEASES, (session_id,)) if res == "compaction"]
            if not live or live[0][0] != lock_holder or live[0][1] is None or live[0][1] <= now:
                raise CompressionInProgress(SessionId(raw_id))
        rows = _rows(conn, session_id)
        active = [r for r in rows if r.visibility is RowVisibility.ACTIVE]
        fill(holder, active)
        if held_for_cas and held_mismatches(rows, held_for_cas):
            raise HeldRowRewritten(SessionId(raw_id))
        mark = None if watermark is None else int(watermark.last_active or 0)
        parts = list(encoded)
        plan = _Replacement(replacement, parts, uids)
        proof = _proved(active, coverage, mark)
        rewind: list[int] = _resolve_carried(active, carried, plan)
        if proof is not None:
            covered = set(proof[0]) | set(rewind)
            unseen = [r for r in active if r.id not in covered]
            claims, weak = _claims(plan, unseen, active)
            below = tail - _tail_slots(claims, len(replacement), tail)
            below -= _edited_tail_slots(replacement, tail, claims, unseen)
            if below > 0:
                rewind += _tail_originals([r.id for r in active if r.id in covered], below, proof[1])
        else:
            unseen = [r for r in active if mark is not None and r.id > mark]
            claims, weak = _claims(plan, unseen, active)
            below = tail - _tail_slots(claims, len(replacement), tail)
            if below > 0:
                seen = [r.id for r in active if mark is None or r.id <= mark]
                rewind += seen[-(below + _uncounted(replacement[-tail:])):]
        # Without a coverage proof only the rows already rewound can supply a joined reply.
        replies, model_marks = repaired_replies(holder, rows, replacement, tail,
                                                set(rewind) if proof is None else covered, rewind)
        for i, on in model_marks.items():
            parts[i] = marked(parts[i], on)
        rewind += [r.id for r in unseen if r.id not in weak]
        retired = set(rewind)
        _retire(conn, session_id, rows, retired, now, cover=False)
        clones = [r for r in unseen if r.id not in claims]
        replayed = _replayed_rows(active, replacement, parts, uids, None if proof is None else covered, mark)
        donated = _donor_meta(active, replacement, [m.message_uid for m in replacement], {r.id for r in clones})
        given = [m.timestamp if m.timestamp is not None else d for m, d in zip(replacement, donated)]
        summarized = [float(r.cells["timestamp"]) for r in active if r.id not in retired]
        given = summary_stamps(replacement, given, last_summarised=max(summarized, default=None),
                               cloned_after=min((float(r.cells["timestamp"]) for r in clones), default=None))
        times = epochs(given, now)
        # Every replay keeps its own minted uid (main c643c534b46, 4ff2f59bca6). A replay of a row this compaction
        # retires (the carried tail) shows in its own place, as legacy's ``link_legacy_display_copies`` gives it the
        # retired row's display slot; the live-carry marker written on the retired original (below) links the two,
        # so a segment page reads the copy under its original's durable id and a cursor on the original reaches it.
        write_uids = list(uids)
        retired_replays = [(r.seq, i) for i, r in enumerate(replayed) if r is not None and r.id in retired]
        write_parts, live_carried_originals, shown_cells = _display_parts(
            session_id, rows, retired, replacement, plan, write_uids, parts, times, replayed, model_marks)
        write_parts = _durable_copies(active, replacement, write_uids, write_parts, times)
        stamps: list[RowStamp] = []
        first = 0
        if active and replacement:
            summary, uid = replacement[0], write_uids[0]
            if 0 in replies:
                _archive_copies(conn, session_id, replies[0], uid.message_uid, now)
            mid, seq = conn.execute(_COMPACTION, (
                session_id, entry_role(summary.role), times[0], summary.finish_reason,
                summary.token_count if type(summary.token_count) is int else None, active[0].seq, active[-1].seq,
                uid.message_uid)).fetchone()
            bump_session_projection_revision(conn)
            insert_parts(conn, session_id, [(mid, seq, write_parts[0], {})])
            stamps.append(RowStamp(id=MessageId(mid), timestamp=times[0], db_row_snapshot=row_snapshot(mid, seq),
                                   message_uid=cast(str, uid.message_uid), tool_call_uids=uid.tool_call_uids,
                                   tool_call_uid=uid.tool_call_uid))
            first = 1
        elif active:
            _cover(conn, session_id, "prune", active[0].seq, active[-1].seq, now)
        stamped = [dc_replace(m, timestamp=t) for m, t in zip(replacement[first:], times[first:])]
        stamps += _insert_rows(conn, session_id, stamped, write_uids[first:], write_parts[first:], now,
                               {i - first: found for i, found in replies.items() if i >= first})
        # The carried copy of a retired row is the message from here on: it takes the row's reactions. A row that stays
        # shown (its copy is the model's only) keeps its own.
        reactions = held_reactions(conn, [r for r in active if r.id in retired])
        for i, original in enumerate(replayed):                     # a replay keeps its own minted uid
            if original is not None and original.cells["message_uid"] in reactions:
                reactions[cast(str, write_uids[i].message_uid)] = reactions.pop(original.cells["message_uid"])
        carry_reactions(conn, session_id, reactions, stamps)
        _clone(conn, session_id, clones)
        drop_shadowed_checkpoints(conn, holder, session_id, [(s.id, m) for s, m in zip(stamps, replacement)], now)
        live_carried_originals += retired_replays           # a retired original's marker carries no display cells
        if live_carried_originals:
            by_idx_seq = {i: int(s.id) for i, s in enumerate(stamps)}
            for orig_seq, idx in dict.fromkeys(live_carried_originals):
                if idx in by_idx_seq:
                    original = shown_cells.get((orig_seq, idx))
                    cells = [] if original is None else _carried_cells(original, write_parts[idx], parts[idx])
                    append_edit(conn, session_id, orig_seq, "display",
                                [Part(14, "annotation", "plain", audience="display", body=str(by_idx_seq[idx])),
                                 *cells], now=now)
        if model_config_patch or system_prompt is not None:
            _patch_config(conn, session_id, model_config_patch or {}, "compaction", now, system_prompt=system_prompt)
        return CompactionResult(active_count=len(replacement) + len(clones), rows=tuple(stamps))

    return transcript_write(holder, write)
