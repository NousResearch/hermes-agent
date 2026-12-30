"""``append`` and ``append_batch``: the turn path's transcript write.

Before the transaction, uids are minted over the whole batch (a row's ``message_uid``; an assistant row's tool-call
uid map; a tool result's uid from its call earlier in the batch), timestamps are settled (an unset or invalid epoch
takes the insertion clock) and bodies over the spill threshold go to payloads.db. Then one state.db transaction per
chunk: the fence, one INSERT of the chunk's entries, one ``executemany`` of their parts, and the queued usage rows
riding along. A batch result whose call is in an earlier write reads that call's uid map (one ``parts_call_id`` seek);
a lone ``append`` stores no result uid (readers resolve it) and drops ``data_use``.

A row naming a stored row (``repair_target``, or an ownership version with its uid) is resolved instead of inserted,
by the legacy repair rules: an archived target is redirected to its one exact active clone; a matching version
rewrites the owned payload with an ``edit`` entry and lends back the display metadata the caller lacks; a stale one
adopts the stored row (nothing written); without a version, a blank assistant row is filled and a filled one lends its
content only. A ``restored_from_store`` row whose uid names an active row replaying the same is REPAIRED onto it.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Any, Mapping, Optional, Sequence

from persistence import MessageId, RowVisibility
from persistence.conversation.messages import (
    BatchAppendProgress, BatchAppendResult, NewMessage, RowDisposition, RowOutcome, RowUids,
)
from session_rules.checkpoints import has_compaction_checkpoint, without_checkpoints
from session_rules.tool_call_uids import tool_call_uid_map
from session_rules.turns import (
    _loaded_view_content, index_tool_call_uids, is_content_blank, mint_uid,
    resolve_tool_call_uid,
)

from .. import sql_registry
from .._backend import translated
from ._messages_log import CALL_UIDS, append_edit, fence, insert_entries, insert_parts, transcript_write
from ._messages_reads import uid_rows
from ._messages_rows import Row, carried_to, load_ids, on_display, reaction_epoch
from ._session_handoff import part_cell
from ._messages_wire import transcript_row
from ._parts import (
    CONTENT_SLOT, RAW_TOOL_CALLS_SLOT, Part, entry_kind, entry_role, epochs, parts_from_cells, row_snapshot,
    slot_part, unset_part_at,
)
from ._payloads import fill, spill

__all__ = ["append_batch", "drop_shadowed_checkpoints", "encode", "prepare"]

TYPED_ASK = "typed_ask"

# Slots a replay reads (what a restored copy must equal) and the owned subset a matched rewrite writes; the sidecars
# a restored dict may omit read as the stored ones.
_REPLAY = frozenset({0, 1, 2, 3, CONTENT_SLOT, 5, 6, 12, 14, 15, 16})
_OWNED = _REPLAY - {3, 5}
_MAY_OMIT = frozenset({12, 14, 16})
_REASONING_ITEMS_SLOT = 3                          # codex_reasoning_items, where compaction checkpoints ride
_CHECKPOINT_KEEP = frozenset({_REASONING_ITEMS_SLOT})
_CLONE_SLOTS = _REPLAY | {7, 8, 10}


# Reactions an appended row's display metadata carries, mirrored into the reactions table (one row per author, the
# metadata keeps the dict whole) so set_reaction and take_unseen see them; a reaction already marked seen is taken.
_MIRROR = sql_registry.declare(
    "messages.append.reaction_mirrors", "hot write",
    """INSERT INTO reactions(message_id, session_id, author, emoji, at)
SELECT j.value ->> 0, ?1, j.value ->> 1, j.value ->> 2, j.value ->> 3 FROM json_each(?2) j ORDER BY j.key
RETURNING id""",
    reason="the batch's own metadata reactions (a JSON array the caller sized), inserted in one pass",
    expect="VIRTUAL TABLE INDEX",
)
_MIRROR_TAKEN = sql_registry.declare(
    "messages.append.reaction_mirrors_taken", "hot write",
    "INSERT OR IGNORE INTO reaction_takes(reaction_id, taken_at) SELECT j.value, ?2 FROM json_each(?1) j",
    reason="the mirrored reactions already seen (a JSON array the caller sized)",
    expect="VIRTUAL TABLE INDEX",
)


def _mirror_reactions(conn: Any, session_id: str, rows: Sequence[tuple[int, NewMessage]], now: float) -> None:
    """Mirror the well-formed reactions in each fresh row's display metadata into the reactions table (the first per
    author, as a set_reaction would keep it)."""
    mirrors: list[list] = []
    seen: list[bool] = []
    for message_id, message in rows:
        meta = message.display_metadata if isinstance(message.display_metadata, dict) else None
        listed = (meta or {}).get("reactions")
        if not isinstance(listed, list):
            continue
        authors: set[str] = set()
        for item in listed:
            if (not isinstance(item, dict) or not isinstance(author := item.get("author"), str)
                    or author in authors):
                continue
            authors.add(author)
            emoji = item.get("emoji")
            mirrors.append([int(message_id), author, str(emoji) if emoji else None,
                            reaction_epoch(item.get("at"))])
            seen.append(bool(item.get("seen")))
    if not mirrors:
        return
    ids = sorted(int(r[0]) for r in conn.execute(_MIRROR, (session_id, json.dumps(mirrors))).fetchall())
    taken = [rid for rid, was_seen in zip(ids, seen) if was_seen]
    if taken:
        conn.execute(_MIRROR_TAKEN, (json.dumps(taken), now))


# The active assistant rows before ?2 whose reasoning items hold a compaction checkpoint, or may (a spilled body's inline
# preview can end before it).
_CHECKPOINT_ROWS = sql_registry.declare(
    "messages.append.checkpoint_rows", "hot write",
    f"""SELECT m.id FROM messages m WHERE m.session_id = ?1 AND +m.id < ?2
  AND m.kind IN ('message', 'observation', 'compaction') AND m.role = 'assistant'
  AND {part_cell(_REASONING_ITEMS_SLOT, "p.blob_sha256 IS NOT NULL OR instr(p.body, '" + '"compaction"' + "') > 0")}
  AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                  WHERE c.session_id = ?1 AND c.kind != 'message' AND c.kind IN ('compaction', 'prune', 'rewind')
                    AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
  AND NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                  WHERE e.session_id = ?1 AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op = 'deactivate')
ORDER BY m.seq""",
    reason="one session's entries by its (session_id, seq) range, each assistant row's reasoning part by primary key: read "
           "only when a written reply carries a native compaction checkpoint",
    expect="sqlite_autoindex_messages_1 (session_id=?",
)


def drop_shadowed_checkpoints(conn: Any, holder: Any, session_id: str,
                              written: Sequence[tuple[int, NewMessage]], now: float) -> None:
    """Keep only the newest native compaction checkpoint among the active rows: when a row just ``written`` carries a
    usable one, every earlier active row drops its own and keeps its other reasoning items (as the current store's
    insert does; ``agent.session_persistence`` mirrors it on the live transcript). A ``display`` edit: the row's
    ownership version stands, since the caller still holds the row as written."""
    carrier = max((mid for mid, message in written if message.role == "assistant"
                   and has_compaction_checkpoint(message.codex_reasoning_items)), default=None)
    if carrier is None:
        return
    rows = load_ids(conn, session_id, [r[0] for r in conn.execute(_CHECKPOINT_ROWS, (session_id, carrier))],
                    in_write=True)[0]
    fill(holder, rows, skip_content=True)
    for row in rows:
        try:
            kept = without_checkpoints(json.loads(row.cells["codex_reasoning_items"]))
        except ValueError:
            continue
        if kept is not None:
            (parts,) = spill(holder, [[slot_part("codex_reasoning_items", kept or None)]], patience_s=60.0)
            append_edit(conn, session_id, row.seq, "display", parts, now=now)


def _uids_text(value: Any) -> Optional[dict]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return dict(value) if isinstance(value, dict) else None


def _display_metadata(message: NewMessage) -> Optional[dict]:
    """The row's display metadata with ``data_use`` folded in, as the store keeps it."""
    meta = dict(message.display_metadata) if isinstance(message.display_metadata, dict) else None
    if message.data_use:
        meta = {**(meta or {}), "data_use": list(message.data_use)}
    return meta


def encode(messages: Sequence[NewMessage]) -> tuple[list[RowUids], list[list[Part]]]:
    """Each row's uids (``prepare``) and its parts."""
    uids = prepare(messages)
    return uids, [parts_from_cells(m, display_metadata=_display_metadata(m), tool_call_uids=u.tool_call_uids,
                                   tool_call_uid=u.tool_call_uid) for m, u in zip(messages, uids)]


def prepare(messages: Sequence[NewMessage]) -> list[RowUids]:
    """The uids every batch row carries once written: its own, else minted; an assistant row's tool-call map with a
    uid minted for each call it does not name yet; a tool result's uid from its call earlier in the batch."""
    index: dict[str, Any] = {}
    out = []
    for message in messages:
        uid = message.message_uid or mint_uid()
        call_uids = message.tool_call_uids
        call_uid = message.tool_call_uid
        if message.role == "assistant":
            if message.tool_calls:
                call_uids = tool_call_uid_map(call_uids, list(message.tool_calls)) or None
                index_tool_call_uids(index, {"tool_calls": list(message.tool_calls), "_tool_call_uids": call_uids},
                                     extend="" in index)
        elif message.role == "user":
            index.clear()
        else:
            index.pop("", None)                            # a tool-calling run ends at any other row
            if message.role == "tool" and call_uid is None and message.tool_call_id:
                call_uid = resolve_tool_call_uid(index, message.tool_call_id, tool_name=message.tool_name)
        out.append(RowUids(message_uid=uid, tool_call_uids=call_uids, tool_call_uid=call_uid))
    return out


def _identity(part: Part) -> tuple:
    """What a part holds, as compared across a write: a spilled body by its hash, an inline one by its text."""
    return (part.format, part.blob_sha256) if part.blob_sha256 else (part.format, part.body)


def _slots(parts: Sequence[Part], keep: frozenset[int]) -> dict[int, tuple]:
    return {p.ordinal: _identity(p) for p in parts if p.ordinal in keep or p.ordinal >= RAW_TOOL_CALLS_SLOT}


def _same(row: Row, message: NewMessage, parts: Sequence[Part], *, keep: frozenset[int] = _REPLAY,
          checkpoint_below: int = 0) -> bool:
    """Whether the stored row already holds what ``message`` would write in the ``keep`` slots (role and token count
    included); a slot the message omits reads as the stored one, and stored text is compared as a load returns it.
    A row older than ``checkpoint_below`` (a tool-write retry's limit, :func:`_retry_limits`) whose reasoning items
    differ is compared with the message's checkpoint items left out (legacy ``_same_as_stored``, main 655c7c2e680)."""
    fresh: dict[int, Any] = _slots(parts, keep)
    stored = _slots(row.parts, keep)
    if not message.tool_call_uids:
        fresh.pop(12, None)                                    # minted for this write: the caller named none
    for ordinal in _MAY_OMIT:
        if ordinal not in fresh and ordinal in stored:
            fresh[ordinal] = stored[ordinal]
    items = message.codex_reasoning_items
    if (row.id < checkpoint_below and row.role == "assistant" and isinstance(items, list)
            and fresh.get(_REASONING_ITEMS_SLOT) != stored.get(_REASONING_ITEMS_SLOT)
            and (kept := without_checkpoints(items)) is not None):
        _uids, (stripped,) = encode([replace(message, codex_reasoning_items=kept or None)])
        fresh.pop(_REASONING_ITEMS_SLOT, None)
        fresh.update(_slots([p for p in stripped if p.ordinal == _REASONING_ITEMS_SLOT], keep))
    content = next((p for p in parts if p.ordinal == CONTENT_SLOT), None)
    if (fresh.get(CONTENT_SLOT) != stored.get(CONTENT_SLOT) and content is not None and content.format == "plain"
            and not content.blob_sha256
            and _loaded_view_content(row.role, row.cells.get("content")) == content.body):
        fresh[CONTENT_SLOT] = stored.get(CONTENT_SLOT)
    token = message.token_count if type(message.token_count) is int else row.cells.get("token_count")
    return row.role == message.role and fresh == stored and token == row.cells.get("token_count")


def _outcome(row: Row, disposition: RowDisposition, uids: RowUids, canonical: Optional[dict] = None) -> RowOutcome:
    stored_call_uids = _uids_text(row.cells.get("tool_call_uids"))
    return RowOutcome(id=MessageId(row.id), disposition=disposition, timestamp=float(row.cells["timestamp"]),
                      db_row_snapshot=row.snapshot, canonical_row=canonical,
                      message_uid=row.cells.get("message_uid") or uids.message_uid,
                      tool_call_uids=stored_call_uids if stored_call_uids is not None else uids.tool_call_uids,
                      tool_call_uid=row.cells.get("tool_call_uid") or uids.tool_call_uid)


def _decode_reasoning(cells: Mapping[str, Any], msg: dict[str, Any]) -> None:
    """An assistant row's reasoning and provider items onto ``msg`` (set columns only)."""
    for column in ("reasoning", "reasoning_content"):
        if cells.get(column) is not None:
            msg[column] = cells[column]
    for column in ("reasoning_details", "codex_reasoning_items", "codex_message_items"):
        if cells.get(column):
            try:
                msg[column] = json.loads(cells[column])
            except ValueError:
                msg[column] = None


def _decoded(row: Row) -> dict[str, Any]:
    """The stored row as the caller adopts it: the legacy decoded repair row (no stripping, set columns only)."""
    cells = row.cells
    msg: dict[str, Any] = {"role": row.role, "content": cells.get("content")}
    for column in ("tool_call_id", "tool_name", "effect_disposition", "token_count", "finish_reason"):
        if cells.get(column) is not None:
            msg[column] = cells[column]
    if cells.get("tool_calls"):
        try:
            msg["tool_calls"] = json.loads(cells["tool_calls"])
        except ValueError:
            msg["tool_calls"] = []
    if cells.get("platform_message_id") is not None:
        msg["message_id"] = msg["platform_message_id"] = cells["platform_message_id"]
    if cells.get("observed"):
        msg["observed"] = True
    if cells.get("_compressed_summary"):
        msg["_compressed_summary"] = True
    if cells.get("message_uid"):
        msg["message_uid"] = cells["message_uid"]
    call_uids = _uids_text(cells.get("tool_call_uids"))
    if call_uids:
        msg["_tool_call_uids"] = call_uids
    if cells.get("tool_call_uid"):
        msg["_tool_call_uid"] = cells["tool_call_uid"]
    absorbed = cells.get("absorbed_message_uids")
    if absorbed:
        try:
            listed = json.loads(absorbed) if isinstance(absorbed, str) else absorbed
        except ValueError:
            listed = None
        if isinstance(listed, list) and (kept := [u for u in listed if isinstance(u, str) and u]):
            msg["_absorbed_message_uids"] = kept
    for column in ("api_content", "display_kind"):
        if cells.get(column) is not None:
            msg[column] = cells[column]
    meta = row.display_metadata()
    if meta is not None:
        msg["display_metadata"] = meta
    if row.role == "assistant":
        _decode_reasoning(cells, msg)
    return msg


def _earlier_call_uid(conn: Any, session_id: str, tool_call_id: str) -> Optional[str]:
    """The uid the newest earlier call with ``tool_call_id`` in the session minted for it, else None."""
    found = conn.execute(CALL_UIDS, (session_id, tool_call_id.split("|", 1)[0].strip())).fetchone()
    mapping = _uids_text(found[0]) if found and found[0] else None
    if not mapping:
        return None
    return resolve_tool_call_uid({k: v for k, v in mapping.items() if isinstance(v, str)}, tool_call_id)


def _exact_clone(conn: Any, session_id: str, row: Row) -> Row:
    """An inactive row's one active exact clone (same time, payload and display metadata, reactions included), else
    the row itself. A clone is a row with its uid or the replay its live-carry marker names: a uid-less exact replay
    keeps its own minted uid since main c643c534b46, 4ff2f59bca6, and legacy's ``_active_message_row`` finds it by
    display identity, not uid."""
    uid = row.cells.get("message_uid")
    copy = carried_to(on_display(row).parts)
    candidates = uid_rows(conn, session_id, uid, in_write=True) if uid else []
    if copy is not None and all(r.id != copy for r in candidates):
        candidates += load_ids(conn, session_id, [copy], in_write=True)[0]
    peers = [r for r in candidates
             if r.id != row.id and r.visibility is RowVisibility.ACTIVE and r.role == row.role
             and r.cells["timestamp"] == row.cells["timestamp"]
             and _slots(r.parts, _CLONE_SLOTS) == _slots(row.parts, _CLONE_SLOTS)
             and r.display_metadata() == row.display_metadata()]
    return peers[0] if len(peers) == 1 else row


def _target(conn: Any, session_id: str, message: NewMessage) -> Optional[Row]:
    """The stored row a batch row names: its ``repair_target`` (an archived one redirected to its exact active
    clone), else, for a row carrying an ownership version, the newest active row of its role with its uid."""
    if message.repair_target is not None:
        rows = load_ids(conn, session_id, [int(message.repair_target)], in_write=True)[0]
        if not rows or rows[0].role != message.role:
            return None
        row = rows[0]
        if row.visibility is RowVisibility.ACTIVE:
            return row
        clone = _exact_clone(conn, session_id, row)
        if clone is not row:
            clone.named_snapshot = row.snapshot          # the version the caller holds is the archived original's
        return clone
    if message.db_row_snapshot is not None and message.message_uid:
        active = [r for r in uid_rows(conn, session_id, message.message_uid, in_write=True)
                  if r.visibility is RowVisibility.ACTIVE and r.role == message.role]
        return active[-1] if active else None
    return None


def _reply_hold(row: Row, message: NewMessage) -> Optional[list[Part]]:
    """The display edit a rewrite owes a silence hold, else None: the live row's hold moves onto a shown stored row
    (hidden), or a stored hold the live row, hidden, no longer carries is dropped (still hidden). Only the hold's
    keys move; the row's other metadata (reactions, backfills) stays as stored."""
    given = message.display_metadata if isinstance(message.display_metadata, dict) else {}
    meta = {k: v for k, v in (row.display_metadata() or {}).items() if k != "reactions"}
    if given.get("pending_silence_turn") and row.cells.get("display_kind") is None:
        meta.update({k: given[k] for k in ("pending_silence_turn", "silence_admission_id") if k in given})
    elif meta.get("pending_silence_turn") and message.display_kind == "hidden" and not given.get("pending_silence_turn"):
        meta.pop("pending_silence_turn", None)
        meta.pop("silence_admission_id", None)
    else:
        return None
    return [slot_part("display_metadata", meta or None), slot_part("display_kind", "hidden")]


def _repair(conn: Any, holder: Any, session_id: str, row: Row, message: NewMessage, uids: RowUids,
            parts: Sequence[Part], now: float) -> RowOutcome:
    """Resolve one batch row onto the stored row it names."""
    fill(holder, [row])
    if message.db_row_snapshot is not None:
        if message.db_row_snapshot not in (row.snapshot, row.named_snapshot):
            return _outcome(row, RowDisposition.ADOPTED, uids, _decoded(row))
        if not _same(row, message, parts, keep=_OWNED):
            edit = [p for p in parts if p.ordinal in _OWNED or p.ordinal >= RAW_TOOL_CALLS_SLOT]
            given_slots = {p.ordinal for p in parts}
            uid_map = {12} if message.role == "assistant" and not message.tool_calls else set()   # goes with its calls
            edit += [unset_part_at(q.ordinal) for q in row.parts if q.ordinal not in given_slots
                     and (q.ordinal in (_OWNED - _MAY_OMIT) | uid_map or q.ordinal >= RAW_TOOL_CALLS_SLOT)]
            meta = row.display_metadata() or {}
            given = message.display_metadata if isinstance(message.display_metadata, dict) else {}
            moved = _slots(parts, frozenset({CONTENT_SLOT})) != _slots(row.parts, frozenset({CONTENT_SLOT}))
            if TYPED_ASK in meta and moved and TYPED_ASK not in given:
                kept = {k: v for k, v in meta.items() if k not in (TYPED_ASK, "reactions")}
                edit.append(slot_part("display_metadata", kept or None))
            append_edit(conn, session_id, row.seq, "content", sorted(edit, key=lambda p: p.ordinal), now=now)
            row = load_ids(conn, session_id, [row.id], in_write=True)[0][0]
            hold = _reply_hold(row, message)
            if hold:
                append_edit(conn, session_id, row.seq, "display", hold, now=now)
                row = load_ids(conn, session_id, [row.id], in_write=True)[0][0]
            fill(holder, [row])
        wire = transcript_row(row).as_wire_row()
        lent: dict[str, Any] = {cell: wire[cell] for cell in ("display_kind", "display_metadata")
                                if wire[cell] is not None and getattr(message, cell) is None}
        if lent:
            lent["_metadata_only"] = True
        return _outcome(row, RowDisposition.REPAIRED, uids, lent or None)
    if message.role == "assistant" and is_content_blank(row.cells.get("content")):
        _eid, row.revision = append_edit(conn, session_id, row.seq, "content",
                                         [p for p in parts if p.ordinal == CONTENT_SLOT], now=now)
        return _outcome(row, RowDisposition.REPAIRED, uids)
    if message.role == "assistant":
        return _outcome(row, RowDisposition.ADOPTED, uids, {"content": row.cells.get("content"), "_content_only": True})
    return _outcome(row, RowDisposition.REPAIRED, uids)


def _retry_limits(chunk: Sequence[tuple[NewMessage, RowUids, list[Part]]],
                  matches: dict[int, list[Row]]) -> dict[int, int]:
    """Per tool-write retry (by its index in ``chunk``), the newest stored row id whose checkpoint a LATER retry of
    the chunk still carries unchanged: proof that the lost commit superseded older checkpoints (legacy
    ``_retry_checkpoint_limits``, main 655c7c2e680). Other rows get no entry and are compared exactly."""
    limits: dict[int, int] = {}
    newest = 0
    for i in range(len(chunk) - 1, -1, -1):
        message, _uids, parts = chunk[i]
        if not (message.tool_write_retry and message.role == "assistant"):
            continue
        if newest:
            limits[i] = newest
        if not has_compaction_checkpoint(message.codex_reasoning_items):
            continue
        mine = _slots(parts, _CHECKPOINT_KEEP).get(_REASONING_ITEMS_SLOT)
        for row in matches.get(i, ()):
            if row.role == "assistant" and _slots(row.parts, _CHECKPOINT_KEEP).get(_REASONING_ITEMS_SLOT) == mine:
                newest = max(newest, row.id)
    return limits


def _write_chunk(holder: Any, raw_id: str, chunk: list[tuple[NewMessage, RowUids, list[Part]]], times: list[float],
                 *, lease_holder: Optional[str], ttl_s: float, single: bool) -> list[RowOutcome]:
    now = time.time()

    def write(conn: Any) -> list[RowOutcome]:
        session_id = fence(conn, raw_id, holder=lease_holder, ttl_s=ttl_s, now=now)
        resolved: dict[int, RowOutcome] = {}
        matches: dict[int, list[Row]] = {}
        for i, (message, uids, parts) in enumerate(chunk):
            if message.repair_target is not None or message.db_row_snapshot is not None:
                row = _target(conn, session_id, message)
                if row is not None:
                    resolved[i] = _repair(conn, holder, session_id, row, message, uids, parts, now)
            elif message.restored_from_store and uids.message_uid:
                matches[i] = [r for r in uid_rows(conn, session_id, uids.message_uid, in_write=True)
                              if r.role == message.role and r.visibility is RowVisibility.ACTIVE]
        limits = _retry_limits(chunk, matches)
        for i, match in matches.items():
            message, uids, parts = chunk[i]
            if match:
                fill(holder, match[-1:])
                if (_same(match[-1], message, parts)
                        or (i in limits and _same(match[-1], message, parts, checkpoint_below=limits[i]))):
                    resolved[i] = _outcome(match[-1], RowDisposition.REPAIRED, uids)
        fresh = [i for i in range(len(chunk)) if i not in resolved]
        entries = []
        for i in fresh:
            message, uids, _parts = chunk[i]
            token = message.token_count if type(message.token_count) is int else None
            entries.append((entry_kind(message), entry_role(message.role), times[i], message.finish_reason, token,
                            uids.message_uid))
        placed = insert_entries(conn, session_id, entries)
        call_seqs: dict[str, int] = {}
        rows = []
        for i, (message_id, seq) in zip(fresh, placed):
            message, uids, parts = chunk[i]
            if not single and uids.tool_call_uid is None and message.role == "tool" and message.tool_call_id:
                uid = _earlier_call_uid(conn, session_id, message.tool_call_id)
                if uid is not None:
                    uids = RowUids(uids.message_uid, uids.tool_call_uids, uid)
                    parts = sorted([*parts, Part(13, "annotation", "hermes.tool_call_uid", body=uid)],
                                   key=lambda part: part.ordinal)
                    chunk[i] = (message, uids, parts)
            rows.append((message_id, seq, parts, dict(call_seqs)))
            for part in parts:
                if part.kind == "tool_call" and part.call_id:
                    call_seqs[part.call_id] = seq
        insert_parts(conn, session_id, rows)
        _mirror_reactions(conn, session_id, [(message_id, chunk[i][0]) for i, (message_id, _seq) in zip(fresh, placed)],
                          now)
        drop_shadowed_checkpoints(conn, holder, session_id,
                                  [(message_id, chunk[i][0]) for i, (message_id, _seq) in zip(fresh, placed)], now)
        for i, (message_id, seq) in zip(fresh, placed):
            _message, uids, _parts = chunk[i]
            resolved[i] = RowOutcome(id=MessageId(message_id), disposition=RowDisposition.APPENDED, timestamp=times[i],
                                     db_row_snapshot=row_snapshot(message_id, seq), message_uid=uids.message_uid,
                                     tool_call_uids=uids.tool_call_uids, tool_call_uid=uids.tool_call_uid)
        return [resolved[i] for i in range(len(chunk))]

    return transcript_write(holder, write)


def append_batch(holder: Any, raw_id: str, messages: Sequence[NewMessage], *, lease_holder: Optional[str],
                 chunk_rows: Optional[int], ttl_s: float, single: bool = False) -> BatchAppendResult:
    """See ``MessageRepository.append_batch`` (``single``: ``MessageRepository.append``, one row). A failure raises
    the contract's error carrying a :class:`BatchAppendProgress`."""
    messages = list(messages)
    if not messages:
        return BatchAppendResult(outcomes=())
    if single:
        messages = [replace(m, data_use=(), tool_call_uid=None if m.role == "tool" else m.tool_call_uid)
                    for m in messages]
    uids: list[RowUids] = []
    outcomes: list[RowOutcome] = []
    try:
        with translated():
            uids = prepare(messages)
            if single:
                uids = [replace(u, tool_call_uid=None) if m.role == "tool" else u for m, u in zip(messages, uids)]
            encoded = [parts_from_cells(m, display_metadata=_display_metadata(m), tool_call_uids=u.tool_call_uids,
                                        tool_call_uid=u.tool_call_uid) for m, u in zip(messages, uids)]
            times = epochs([m.timestamp for m in messages], time.time())
            size = len(messages) if not chunk_rows or chunk_rows <= 0 else int(chunk_rows)
            for start in range(0, len(messages), size):
                stop = start + size
                spilled = spill(holder, encoded[start:stop], patience_s=60.0)
                chunk = list(zip(messages[start:stop], uids[start:stop], spilled))
                outcomes += _write_chunk(holder, raw_id, chunk, times[start:stop], lease_holder=lease_holder,
                                         ttl_s=ttl_s, single=single)
                for offset, outcome in enumerate(outcomes[start:stop]):
                    if outcome.tool_call_uid is not None and uids[start + offset].tool_call_uid is None:
                        uids[start + offset] = replace(uids[start + offset], tool_call_uid=outcome.tool_call_uid)
    except BaseException as exc:
        try:
            exc.batch_progress = BatchAppendProgress(outcomes=tuple(outcomes), uids=tuple(uids))  # ty: ignore[missing-attribute]  # dynamic attachment read by batch_progress()
        except AttributeError:
            pass
        raise
    return BatchAppendResult(outcomes=tuple(outcomes))
