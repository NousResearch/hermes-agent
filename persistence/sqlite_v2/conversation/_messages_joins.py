"""Replies the alternation repair joined for the model (legacy ``compaction_display``, main b87aa628978, 30352cf0934,
d441df00542, 177bf1feb56).

Two adjacent replies reach the model as one message, which names the first reply's uid and lists the others as absorbed.
A compaction that carries such a join writes it as a live row only the model reads, and right before it archived copies
of the replies themselves, which displays show in its place. Each copy names its join's uid in a part of its own
(``JOINED_SLOT``), so a display page looks for the live join only when it holds such a copy.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Optional, Sequence

from persistence import RowVisibility
from persistence.conversation.messages import NewMessage
from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

from .. import sql_registry
from ._messages_display import _marked_model_only, _uids
from ._messages_rows import Row
from ._parts import API_CONTENT_SLOT, CONTENT_SLOT, DISPLAY_METADATA_SLOT, JOINED_SLOT, Part, slot_part
from ._payloads import fill

__all__ = ["as_joined", "joined_replies", "mark_live_replies", "marked", "repaired_replies", "with_join"]

# The ``[session, uid]`` pairs of the JSON array whose join is live: a reply row of that uid naming absorbed uids, for
# the model only, under no cover and not deactivated.
_LIVE_JOINS = sql_registry.declare(
    "messages.display.live_joins", "user read",
    f"""SELECT j.value ->> 0, j.value ->> 1 FROM json_each(?1) j WHERE EXISTS (
    SELECT 1 FROM messages m INDEXED BY messages_legacy_uid
    WHERE m.session_id = j.value ->> 0 AND m.legacy_uid = j.value ->> 1 AND m.role = 'assistant'
      AND m.kind IN ('message', 'observation', 'compaction')
      AND EXISTS (SELECT 1 FROM parts a WHERE a.message_id = m.id AND a.ordinal = 14 AND a.audience != 'display')
      AND EXISTS (SELECT 1 FROM parts p WHERE p.message_id = m.id AND p.ordinal = {CONTENT_SLOT} AND p.audience = 'model')
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits
                      WHERE c.session_id = m.session_id AND c.kind != 'message'
                        AND c.kind IN ('compaction', 'prune', 'rewind') AND c.seq > m.seq
                        AND m.seq BETWEEN c.from_seq AND c.to_seq)
      AND NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                      WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq
                        AND e.edit_op = 'deactivate'))""",
    reason="the joins one display page's archived replies name (a JSON array bounded by the page), each a "
           "messages_legacy_uid range of the join's copies",
    expect="SCAN j",
)


def _reply_uids(row: Row) -> list[Any]:
    return [row.cells.get("message_uid"), *_uids(row.cells.get("absorbed_message_uids"))]


def _is_join(row: Row) -> bool:
    """A model-only row standing for several replies; a model-only reply of its own is itself a source."""
    return len(_reply_uids(row)) > 1 and _marked_model_only(row)


def _is_reply(row: Row, visibility: RowVisibility) -> bool:
    return (row.visibility is visibility and row.role == "assistant" and row.cells.get("tool_calls") is None
            and not row.cells.get("_compressed_summary"))


def _holds(content: Any, uids: Sequence[Any], rows: Sequence[Row]) -> bool:
    """Whether ``rows`` are, in order, exactly the replies ``uids`` whose join reads ``content``."""
    named = [uid for row in rows for uid in _reply_uids(row)]
    if not all(named) or named != list(uids) or len(named) != len(set(named)):
        return False
    texts = [row.cells.get("content") for row in rows]
    bodies = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
    return len(bodies) == len(texts) and "\n".join(bodies) == content


def _archived_replies(holder: Any, rows: Sequence[Row], join: Row) -> list[Row]:
    """The archived replies of the session's ``rows`` shown in place of ``join``: never one matched by its text alone,
    nor a guess between copies of a uid. An older version stored a join as the visible reply; that row is a source."""
    uids = _reply_uids(join)
    found = [row for row in rows if _is_reply(row, RowVisibility.COMPACTION_ARCHIVED)
             and row.cells.get("message_uid") in uids and not _is_join(row)]
    if len(found) < 2:
        return []
    fill(holder, [join, *found])
    return found if _holds(join.cells.get("content"), uids, found) else []


def joined_replies(holder: Any, rows: Sequence[Row]) -> dict[int, list[Row]]:
    """By live join id: the archived replies of the session's ``rows`` the chat shows in its place."""
    return {row.id: replies for row in rows if _is_reply(row, RowVisibility.ACTIVE) and _is_join(row)
            and (replies := _archived_replies(holder, rows, row))}


def _sources(holder: Any, rows: Sequence[Row], message: NewMessage, run: list[Row], uids: list[str],
             rewind: list[int]) -> tuple[list[Row], bool]:
    """``(the replies to copy before the carried message, whether the message is shown itself)``."""
    source = run[0]
    if message.repair_target is not None and int(message.repair_target) != source.id:
        return [], False
    fill(holder, run)
    if len(run) == 1 and uids == _reply_uids(source):
        # The live join already owns the whole uid sequence: its replies are checked against its stored text before an
        # edited version replaces it.
        same = source.cells.get("content") == message.content
        if not _is_join(source):
            return [], source.cells.get("display_kind") is None and same
        replies = _archived_replies(holder, rows, source)
        if not replies or same:
            return replies, False
        if isinstance(message.content, str) and message.content.strip() and source.id in rewind:
            rewind.extend(row.id for row in replies)
            return [], True
        return [], False
    if len(run) < 2:
        return [], False
    if message.absorbed_row_ids:
        # A live message keeps the ids an earlier compaction retired: only the active ones name a source.
        active = {row.id for row in rows if row.visibility is RowVisibility.ACTIVE}
        if [int(i) for i in message.absorbed_row_ids if int(i) in active] != [row.id for row in run[1:]]:
            return [], False
    if not _holds(message.content, uids, run):
        return [], False
    parts = [_archived_replies(holder, rows, row) if _is_join(row) else [row] for row in run]
    return ([row for part in parts for row in part] if all(parts) else []), False


def repaired_replies(holder: Any, rows: Sequence[Row], replacement: Sequence[NewMessage], tail: int, covered: set[int],
                     rewind: list[int]) -> tuple[dict[int, list[Row]], dict[int, bool]]:
    """By index of a carried message (the last ``tail`` of ``replacement``) that joins replies: the replies to copy
    before it, and whether the message itself is for the model only from here on (False: an edit of a join, shown).
    The originals are added to ``rewind``: left in place they would come before the question carried past them."""
    copies: dict[int, list[Row]] = {}
    model_only: dict[int, bool] = {}
    first = max(0, len(replacement) - tail) if tail > 0 else len(replacement)
    joins = [i for i, m in enumerate(replacement) if i >= first and m.role == "assistant" and m.message_uid
             and m.absorbed_message_uids and not m.tool_calls and not m.compressed_summary]
    if not joins:
        return copies, model_only
    by_uid: dict[str, list[Row]] = {}
    for row in rows:
        if _is_reply(row, RowVisibility.ACTIVE) and row.cells.get("message_uid"):
            by_uid.setdefault(row.cells["message_uid"], []).append(row)
    for index in joins:
        message = replacement[index]
        uids = [str(message.message_uid), *message.absorbed_message_uids]
        run = sorted((row for uid in uids for row in by_uid.get(uid, ())), key=lambda row: row.id)
        if not run or any(row.id not in covered for row in run):
            continue
        replies, shown = _sources(holder, rows, message, run, uids, rewind)
        if replies:
            rewind.extend(row.id for row in replies)
            copies[index] = replies
            model_only[index] = True
        elif shown:
            model_only[index] = False
    return copies, model_only


def marked(parts: Sequence[Part], model_only: bool) -> list[Part]:
    """A message's ``parts`` marked for the model only, or with that mark taken off."""
    meta = next((json.loads(p.text or "{}") for p in parts if p.ordinal == DISPLAY_METADATA_SLOT), {})
    if model_only:
        meta[MODEL_ONLY_DISPLAY_METADATA_KEY] = True
    elif not meta.pop(MODEL_ONLY_DISPLAY_METADATA_KEY, False):
        return list(parts)
    audience = "model" if model_only else "display" if any(p.ordinal == API_CONTENT_SLOT for p in parts) else "all"
    out = [replace(p, audience=audience) if p.ordinal == CONTENT_SLOT else p for p in parts
           if p.ordinal != DISPLAY_METADATA_SLOT]
    return sorted([*out, slot_part("display_metadata", meta)] if meta else out, key=lambda p: p.ordinal)


def with_join(parts: Sequence[Part], join_uid: Optional[str]) -> list[Part]:
    """An archived reply's ``parts`` naming the join ``join_uid`` it is shown in place of."""
    return [*(p for p in parts if p.ordinal != JOINED_SLOT),
            Part(JOINED_SLOT, "annotation", "hermes.joined_in", audience="display", body=join_uid)]


def as_joined(row: Row, join_uid: Optional[str]) -> Row:
    """``row`` to copy as a reply shown in place of the join ``join_uid``."""
    kind = "message" if row.entry["kind"] == "compaction" else row.entry["kind"]
    return replace(row, parts=with_join(row.parts, join_uid), entry={**row.entry, "kind": kind})


def mark_live_replies(conn: Any, rows: Sequence[Row]) -> None:
    """A reply shown in place of a live join is as live as the join: flagged archived, a client reads it as summarized
    away and offers no branch on it. Reads only when one of ``rows`` is such a copy."""
    named = {row.id: (row.session_id, part.body) for row in rows if row.visibility is RowVisibility.COMPACTION_ARCHIVED
             for part in row.parts if part.ordinal == JOINED_SLOT}
    if not named:
        return
    live = {tuple(pair) for pair in conn.execute(_LIVE_JOINS, (json.dumps(sorted(set(named.values()))),)).fetchall()}
    for row in rows:
        if named.get(row.id) in live:
            row.visibility = RowVisibility.ACTIVE
