"""The display identity of a transcript row and the deduped display set every display read shares.

A compaction or a compression continuation copies rows forward (same uid); a display read shows each logical message
once, as its live copy (else its newest), in the order of the message's first row. A message is its ``message_uid``
within its session, never its content: equal replies are separate messages, a row without a uid is its own message,
and a uid with several live rows shows each of them (a writer bug stays visible). A summary carrier keeps its message's uid, not its content, so it folds
into the first row with that uid. A message whose newest copy was removed (rewound) shows not at all. A carried tool
result whose archived original is shown is hidden: the result paints once, as the original.

The replay filters are the conversation read's: a rotation-cloned user ask across the lineage is kept once (the
child's copy wins), a persisted background-review harness turn and its reply drop, and a bare ``[marker]`` assistant
content is blanked.
"""

from __future__ import annotations

from dataclasses import replace
import json
import logging
import re
from typing import Any, Optional, Sequence

from persistence import RowVisibility
from session_rules.turns import (
    _INFLIGHT_TASK_REPLAY_HEADER, INFLIGHT_TASK_RESTATEMENT, MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND,
    coalesce_tool_call_id, restates_inflight_request, sidecar_steer_text, split_user_originated_turn,
)

from ._messages_rows import LIVE_CARRY_SLOT, Row, on_display
from ._parts import CONTENT_SLOT

__all__ = ["display_key", "display_set", "model_only", "multi_live", "replay_filters"]

logger = logging.getLogger("hermes_state")


def _bytes(content: Any) -> Any:
    """Content as stored: text itself, structured content as its JSON (key and list order kept)."""
    if content is None or isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(content)


def _uids(text: Any) -> list[str]:
    if not text:
        return []
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except ValueError:
        return []
    return [u for u in value if isinstance(u, str) and u] if isinstance(value, list) else []


def model_only(row: Row) -> bool:
    """A row only the model reads (never displayed)."""
    content = next((p for p in row.parts if p.ordinal == CONTENT_SLOT), None)
    if content is not None and content.audience == "model":
        return True
    return _marked_model_only(row)


def _marked_model_only(row: Row) -> bool:
    return bool((row.display_metadata() or {}).get(MODEL_ONLY_DISPLAY_METADATA_KEY))


def handoff_key(row: Row) -> tuple:
    """A row's content identity (legacy ``_display_dedupe_key``): role, stored content, timestamp and tool columns, a
    tool-calling assistant row keyed by its call ids instead (a prune rewrites the arguments). It pairs a rotation's
    carried copies with the earlier segment's rows, and lets a removed row hide its copies across a lineage."""
    cells = row.cells
    role, content = row.role, cells.get("content")
    if role == "assistant":
        calls = row.tool_call_list() or ()
        ids = tuple(coalesce_tool_call_id(c) for c in calls)
        if ids and all(ids):
            return ("assistant", None, cells.get("timestamp"), cells.get("tool_call_id"), ids, cells.get("tool_name"))
    if role == "user":
        msg = {"role": "user", "content": content, "display_kind": cells.get("display_kind"),
               "api_content": cells.get("api_content"), "display_metadata": row.display_metadata()}
        steer = sidecar_steer_text(msg) if cells.get("display_kind") == STEER_DISPLAY_KIND else None
        if steer:
            content = steer
        else:
            handoff, live = split_user_originated_turn(msg)
            if handoff is not None and live is not None:
                content = live.get("content")
    return (role, _bytes(content), cells.get("timestamp"), cells.get("tool_call_id"), cells.get("tool_calls"),
            cells.get("tool_name"))


def display_key(row: Row, multi: frozenset = frozenset()) -> Optional[tuple]:
    """The row's display identity (legacy ``uid_projection``): its message, the ``message_uid`` within its session;
    content never matches copies. A row without a uid is a message of its own. A uid in ``multi`` (more than one live
    row: a writer bug, kept visible) shows each live row on its own and none of its archived ones (None)."""
    uid = row.cells.get("message_uid")
    if not uid:
        return ("row", row.session_id, row.id)
    if (row.session_id, uid) in multi:
        return ("row", row.session_id, row.id) if row.visibility is RowVisibility.ACTIVE else None
    return ("uid", row.session_id, uid)


def multi_live(rows: Sequence[Row]) -> frozenset:
    """The ``(session, uid)`` pairs more than one live displayable row of ``rows`` carries."""
    counts: dict[tuple, int] = {}
    for row in rows:
        uid = row.cells.get("message_uid")
        if uid and row.visibility is RowVisibility.ACTIVE and not model_only(row) and not row.cells.get(
                "_compressed_summary") and not _restated_uids(row):
            counts[(row.session_id, uid)] = counts.get((row.session_id, uid), 0) + 1
    return frozenset(k for k, n in counts.items() if n > 1)


_REPLAY_GATE = _INFLIGHT_TASK_REPLAY_HEADER.split(" \u2014", 1)[0]
_REPLAY_SCAN = len(_INFLIGHT_TASK_REPLAY_HEADER) + 200


def _restated_uids(row: Row) -> tuple[str, ...]:
    """The uids of the request ``row`` re-states after a compaction cut it mid-turn, else ``()``."""
    cells = row.cells
    if cells.get("_compressed_summary"):
        carrier = {"role": row.role, "content": cells.get("content"), "_compressed_summary": True}
        return tuple(_uids(cells.get("absorbed_message_uids"))) if restates_inflight_request(carrier) else ()
    raw, meta = cells.get("content"), cells.get("display_metadata")
    lead = raw if isinstance(raw, str) else _bytes(raw)
    if row.role != "user" or not ((isinstance(lead, str) and _REPLAY_GATE in lead[:_REPLAY_SCAN])
                                   or (meta and INFLIGHT_TASK_RESTATEMENT in meta)):
        return ()
    restated = restates_inflight_request({"role": "user", "content": raw, "display_metadata": row.display_metadata()})
    return (cells["message_uid"],) if restated and cells.get("message_uid") else ()


def _fold_carrier(row: Row, key: Any, first_by_uid: dict) -> Any:
    uid = row.cells.get("message_uid")
    if not uid:
        return key
    folded = next((first_by_uid[u] for u in _restated_uids(row) if u in first_by_uid), None)
    if folded is not None:
        return folded
    if row.cells.get("_compressed_summary"):
        return first_by_uid.get(uid, key)
    first_by_uid.setdefault(uid, key)
    return key


def _later_tool_copies(rows: Sequence[Row], *, slots: Optional[dict[int, int]] = None) -> set[int]:
    """The shown tool rows in a later slot (by default their seq) than the first copy of their uid and timestamp
    across the whole lineage, when that copy is archived or holds other content: a tool result paints once, as its
    first copy (a rotation carries a kept result into the child, its lean tail rewritten to a stub, while the parent
    keeps the original live). Identical live copies need no rule: they share a message."""
    def slot(row: Row) -> int:                          # log ids order rows across a lineage; seqs only within one
        return slots.get(row.id, row.seq) if slots is not None else row.id

    def owner(row: Row) -> tuple:
        return row.cells["message_uid"], row.cells.get("timestamp")

    first: dict[tuple, Row] = {}
    tools = [r for r in rows if r.role == "tool" and r.cells.get("message_uid")
             and r.visibility is not RowVisibility.REWOUND]
    for row in tools:
        if not model_only(row) and (owner(row) not in first or slot(row) < slot(first[owner(row)])):
            first[owner(row)] = row

    def later_copy(row: Row) -> bool:
        original = first.get(owner(row))
        if original is None or slot(original) >= slot(row):
            return False
        return original.visibility is not RowVisibility.ACTIVE or original.cells.get("content") != row.cells.get("content")

    return {row.id for row in tools if later_copy(row)}


def _text_copies(rows: Sequence[Row]) -> set[int]:
    """The rows (id order in) that are an earlier row's text stripped and written back under its uid, role, clock and
    display kind by a build before durable carries (legacy ``_text_copy_ids``, main c7af1b21152), when that earlier row
    is archived or in another segment of the lineage: a display read paints the message once, as its original."""
    originals: dict[tuple, Row] = {}
    later: set[int] = set()
    for row in rows:
        cells = row.cells
        text = cells.get("content")
        if (row.role not in ("user", "assistant") or not cells.get("message_uid") or not isinstance(text, str)
                or row.visibility is RowVisibility.REWOUND or cells.get("display_kind") == STEER_DISPLAY_KIND
                or cells.get("_compressed_summary") or cells.get("tool_calls") is not None):
            continue
        key = (cells["message_uid"], row.role, cells.get("timestamp"), cells.get("display_kind"))
        original = originals.get((*key, text))
        if original is not None:
            if original.visibility is not RowVisibility.ACTIVE or original.session_id != row.session_id:
                later.add(row.id)
        elif (stripped := text.strip()) != text and not model_only(row):
            originals.setdefault((*key, stripped), row)
    return later


class DigestCopies:
    """Which rows a removed row stands for by content (``handoff_key``) where no ``message_uid`` links the copies
    (legacy ``removed_copies.DigestCopies``, main de11e0cfe66, a68e6584ef2, d7b26cd3e20). A rotation written before the
    uid was carried stored the parent's tail in the child under new uids, and only the content links the two. Equal
    rows with different uids inside ONE segment are different messages, so the n-th equal message of one segment pairs
    with the n-th of another, never with another of its own segment; a uid carried across segments takes its number in
    each of them first."""

    def __init__(self) -> None:
        self.segments: dict[str, set[str]] = {}
        self.numbers: dict[tuple, dict[str, int]] = {}      # content -> uid -> which equal message it is
        self.taken: dict[tuple[str, tuple], set[int]] = {}
        # (content, segments) -> no number below this is free in all of them; numbers are never released, so the
        # search resumes here (restarting at zero made N equal messages cost N squared).
        self.next_free: dict[tuple[tuple, frozenset], int] = {}

    def reserve_carried(self, rows: Sequence[Row], timestamps: set) -> None:
        """A carried uid has priority over a same-second lookalike appearing earlier in the child."""
        for row in rows:
            uid = row.cells.get("message_uid")
            if uid and row.cells.get("timestamp") in timestamps:
                self.segments.setdefault(uid, set()).add(row.session_id)

    def __call__(self, content: tuple, segment: str, uid: Optional[str], gone: bool) -> list:
        """The identities the row is matched by. A row without a uid cannot be told from any equal row, so it matches
        by the bare content, and its removal hides equal rows until a newer visible one."""
        unidentified = ("no-uid", content)
        if not uid:
            return [("content", content), unidentified]
        numbers = self.numbers.setdefault(content, {})
        if uid not in numbers:
            destinations = frozenset(self.segments.get(uid, (segment,)))
            reserved = [self.taken.setdefault((s, content), set()) for s in destinations]
            number = self.next_free.get((content, destinations), 0)
            while any(number in taken for taken in reserved):
                number += 1
            for taken in reserved:
                taken.add(number)
            numbers[uid], self.next_free[content, destinations] = number, number + 1
        self.taken.setdefault((segment, content), set()).add(numbers[uid])
        nth = ("nth", content, numbers[uid])
        return [nth] if gone else [nth, unidentified]


def display_set(rows: Sequence[Row], *, first_ids: Optional[dict[int, int]] = None,
                sort_positions: Optional[dict[int, int]] = None, active_only: bool = False) -> list[Row]:
    """The deduped display set of ``rows`` (every visibility, id order): each logical message once, as its live copy
    (else its newest), ordered by its first row; a message whose newest copy was removed shows not at all.
    ``first_ids`` gets each shown row's id -> its message's first durable row id (a removed copy's included).
    A carried original is taken as displays show it (``on_display``). ``active_only``: ``rows`` are an ACTIVE read's,
    where a compaction's carried copy (marked for the model) stands for its message and no text copy is folded."""
    rows = sorted((on_display(r) for r in rows), key=lambda r: r.id)
    seen: dict[Any, Row] = {}
    first_id: dict[Any, int] = {}
    identities: dict[Any, list] = {}
    removed: dict[Any, bool] = {}
    removed_first: dict[Any, int] = {}
    by_uid: dict[str, Any] = {}
    lineage = len({row.session_id for row in rows}) > 1
    hidden = _marked_model_only if active_only else model_only
    later = _later_tool_copies(rows) | (_text_copies(rows) if lineage and not active_only else set())
    multi = multi_live(rows)
    occurrences: dict[tuple, int] = {}
    for row in rows:
        uid = row.cells.get("message_uid")
        if uid and row.visibility is not RowVisibility.REWOUND and not model_only(row) and row.id not in later:
            occurrences[(row.session_id, uid)] = occurrences.get((row.session_id, uid), 0) + 1
    handoffs: dict[tuple, list] = {}
    consumed: dict[tuple, int] = {}
    # Content carries the row's timestamp, so a row can share a removed row's content only at a removed row's
    # timestamp: only those are matched by content (legacy ``_dedupe_display_generations``), none without a removal.
    removed_ts = {row.cells.get("timestamp") for row in rows if row.visibility is RowVisibility.REWOUND}
    digests = DigestCopies()
    if removed_ts and lineage:
        digests.reserve_carried(rows, removed_ts)
    for row in rows:
        gone = row.visibility is RowVisibility.REWOUND
        uid = row.cells.get("message_uid")
        content = handoff_key(row) if lineage or not uid else None
        key = display_key(row, frozenset() if gone else multi)
        matched = content is not None and (gone or row.cells.get("timestamp") in removed_ts)
        copies = [*((("key", key),) if key is not None else ()),
                  *(digests(content, row.session_id, uid, gone) if matched else ()),
                  *(("uid", u) for u in (uid, *_uids(row.cells.get("absorbed_message_uids"))) if u)]
        removed.update(dict.fromkeys(copies, gone))
        if gone:
            for copy in copies:
                removed_first.setdefault(copy, row.id)
            continue
        if key is None or hidden(row) or row.id in later:
            continue
        if lineage and key[0] == "uid" and occurrences.get((row.session_id, uid)) == 1:
            # A rotation carries a segment's tail into the next under the same content: the n-th such row of a
            # segment pairs with the n-th slot of that content, once per segment (legacy ``UidGroups.handoff``).
            slots = handoffs.setdefault(content, [])
            index = consumed.get((row.session_id, content), 0)
            consumed[(row.session_id, content)] = index + 1
            if index == len(slots):
                slots.append(key)
            key = slots[index]
        key = _fold_carrier(row, key, by_uid)
        current = seen.get(key)
        live = row.visibility is RowVisibility.ACTIVE
        if current is None or (live, row.id) > (current.visibility is RowVisibility.ACTIVE, current.id):
            seen[key] = row
            identities[key] = copies
        first_id[key] = min(first_id.get(key, row.id), row.id)
    keys = sorted(seen, key=first_id.__getitem__)
    keys = [key for key in keys if not any(removed.get(copy) for copy in identities[key])]
    if first_ids is not None:
        first_ids.update((seen[key].id, min([first_id[key], *(
            removed_first[copy] for copy in identities[key] if copy in removed_first)])) for key in keys)
    if sort_positions is not None:
        sort_positions.update((seen[key].id, first_id[key]) for key in keys)
    out = []
    for key in keys:
        row = seen[key]
        carry = next((p for p in row.parts if p.ordinal == LIVE_CARRY_SLOT and p.audience == "display" and p.body
                      and p.body.isdigit()), None)
        if carry is not None:
            live_id = int(carry.body)
            row = replace(row, id=live_id, visibility=RowVisibility.ACTIVE)
            if first_ids is not None:
                first_ids[live_id] = first_ids.get(seen[key].id, first_id[key])
            if sort_positions is not None:
                sort_positions[live_id] = first_id[key]
        out.append(row)
    return out


class DisplayIndex:
    """One session's display index (rows of every visibility, seq order in): each logical message once in its slot
    (the seq of its identity's first shown row), the live copy preferred, then the newest; a later copy of a
    compacted tool result is not shown. ``slots`` holds ``(slot, durable id, row)`` in slot order; a row's durable id
    is its message's first row id (a removed original with the same identity, a summary carrier's first removed row
    with its uid, included). A carried original is taken as displays show it (``on_display``)."""

    def __init__(self, rows: Sequence[Row]) -> None:
        rows = [on_display(row) for row in rows]
        self.rows = {row.id: row for row in rows}
        first_by_uid: dict[str, Any] = {}
        slot_of_key: dict[Any, int] = {}
        first_id: dict[Any, int] = {}
        placed: list[tuple[int, Any, Row]] = []
        removed: dict[Any, int] = {}
        self.multi = multi = multi_live(rows)
        text_copies = _text_copies(sorted(rows, key=lambda r: r.id))      # main c187e96d5ca, c7af1b21152
        for row in rows:
            if row.visibility is RowVisibility.REWOUND:
                removed.setdefault(("key", display_key(row)), row.id)
                if row.cells.get("message_uid"):
                    removed.setdefault(("uid", row.cells["message_uid"]), row.id)
                continue
            key = display_key(row, multi)
            if model_only(row) or key is None or row.id in text_copies:
                continue
            key = _fold_carrier(row, key, first_by_uid)
            slot_of_key.setdefault(key, row.seq)
            first_id.setdefault(key, row.id)
            placed.append((slot_of_key[key], key, row))
        self.shown = {row.id: slot for slot, _key, row in placed}
        later = _later_tool_copies([row for _s, _k, row in placed], slots=self.shown)
        chosen: dict[int, tuple[Any, Row]] = {}
        for slot, key, row in placed:
            if row.id in later:
                continue
            current = chosen.get(slot)
            if current is None or _rank(row) > _rank(current[1]):
                chosen[slot] = (key, row)
        self.slots: list[tuple[int, int, Row]] = []
        for slot in sorted(chosen):
            key, row = chosen[slot]
            uid = row.cells.get("message_uid")
            carrier = removed.get(("uid", uid), row.id) if row.cells.get("_compressed_summary") and uid else row.id
            self.slots.append((slot, min(first_id[key], removed.get(("key", display_key(row)), row.id), carrier), row))

    def cursor_slot(self, durable: int) -> Optional[int]:
        """The current slot of the message whose first durable row is ``durable``: its identity's best shown copy,
        else the live summary carrier with its uid, else the row itself while shown; None when gone or hidden."""
        row = self.rows.get(int(durable))
        if row is None:
            return None
        key = display_key(row, self.multi)
        copies = [r for r in self.rows.values() if key is not None and r.id in self.shown
                  and display_key(r, self.multi) == key]
        if copies:
            return self.shown[max(copies, key=_rank).id]
        uid = row.cells.get("message_uid")
        carriers = [r.id for r in self.rows.values() if uid and r.id in self.shown
                    and r.visibility is RowVisibility.ACTIVE and r.cells.get("_compressed_summary")
                    and r.cells.get("message_uid") == uid]
        if carriers:
            return self.shown[max(carriers)]
        return self.shown.get(row.id)


def _rank(row: Row) -> tuple[bool, int]:
    return (row.visibility is RowVisibility.ACTIVE, row.id)


def has_copies(covers: Sequence[tuple]) -> bool:
    """Whether a session's covers (``(seq, kind, edit_op, from, to)``) can leave two rows of one message shown: a
    compaction or a prune archives rows a later copy carries forward."""
    return any(kind in ("compaction", "prune") for _seq, kind, *_rest in covers)


# ------------------------------------------------------------------ replay filters

_HARNESS = ("Review the conversation above and update the skill library",
            "Review the conversation above and consider saving to memory")
_MARKER = re.compile(r"^\[[A-Za-z_][A-Za-z0-9_.-]*\]$")


def _canonical_user(msg: dict[str, Any]) -> tuple[Any, bool]:
    if msg.get("role") != "user":
        return None, False
    if (steer := sidecar_steer_text(msg)) is not None:
        return steer, False
    handoff, live = split_user_originated_turn(msg)
    composite = handoff is not None and live is not None
    return (live.get("content") if composite else msg.get("content")), composite


def _clone_key(timestamp: Any, content: Any) -> Optional[tuple[Any, str]]:
    if timestamp is None or content in (None, "", []):
        return None
    try:
        return timestamp, json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _adjacent_duplicate(messages: list[dict[str, Any]], msg: dict[str, Any]) -> Optional[tuple[int, bool]]:
    if msg.get("role") != "user":
        return None
    content, prefer_current = _canonical_user(msg)
    if content in (None, "", []):
        return None
    for index in range(len(messages) - 1, -1, -1):
        prev = messages[index]
        if prev.get("role") == "user":
            prev_content, prev_composite = _canonical_user(prev)
            if prev_content == content and (prefer_current or prev_composite or isinstance(content, str)):
                return index, prefer_current
        elif prev.get("role") == "assistant" and (prev.get("content") or prev.get("tool_calls")):
            return None
    return None


def _strip_harness(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    skip_reply = previous_harness = False
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") in ("user", "system") and isinstance(content, str) and content.lstrip().startswith(_HARNESS):
            skip_reply = not previous_harness
            previous_harness = True
            continue
        if skip_reply:
            skip_reply = False
            if msg.get("role") == "assistant":
                previous_harness = False
                continue
        previous_harness = False
        out.append(msg)
    return out


def replay_filters(messages: list[dict[str, Any]], *, ancestors: bool) -> list[dict[str, Any]]:
    """The conversation read's filters over the replay dicts (in order): with ``ancestors`` a user ask cloned across
    the lineage is kept once (the later copy wins); harness turns drop; a bare ``[marker]`` tool-call content blanks."""
    out: list[dict[str, Any]] = []
    clones: dict[tuple[Any, str], dict[str, Any]] = {}
    for msg in messages:
        if ancestors and msg.get("role") == "user":
            key = _clone_key(msg.get("timestamp"), _canonical_user(msg)[0])
            previous = clones.get(key) if key is not None else None
            duplicate = None
            if previous is not None:
                index = next((i for i, m in enumerate(out) if m is previous), None)
                if index is not None:
                    duplicate = (index, True)
            if duplicate is None:
                duplicate = _adjacent_duplicate(out, msg)
            if duplicate is not None:
                index, prefer_current = duplicate
                if not prefer_current:
                    continue
                out.pop(index)
            if key is not None:
                clones[key] = msg
        out.append(msg)
    out = _strip_harness(out)
    for msg in out:
        content = msg.get("content")
        if (msg.get("role") == "assistant" and msg.get("tool_calls") and isinstance(content, str)
                and _MARKER.fullmatch(content.strip())):
            msg["content"] = ""
    return out
