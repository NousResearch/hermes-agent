"""The receipted mutation commands that rewrite rows in place, run inside ``mutate``'s write: the metadata edits
(``rename``, ``archive``, ``sidebar``), ``rewind``, ``delete`` (through the shared delete engine) and ``import``.

Each handler returns ``(affected ids, projection)``: ``mutate`` advances the revision of every affected id and stores
the projection in the receipt. Lineage-wide flags and titles reuse the session repository's own steps on the open
transaction: a flag lands on the owner view row of every session of the addressed row's compression component, a
title on the component's live tip under the title rules.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from persistence import AuthorityRefusal, RowVisibility
from persistence.authority.runtime import COMPACTED_TARGET_DETAIL, parse_project_membership
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.messages import NewMessage, RewindTargetUnavailable
from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE, CanonicalTitleLocked, sanitize_title
from session_rules.turns import split_user_originated_turn, typed_prompt_content

from .. import sql_registry
from ..conversation._messages_append import encode
from ..conversation._messages_joins import joined_replies
from ..conversation._messages_log import fence
from ..conversation._messages_rewrites import _cover_runs, _guards, _insert
from ..conversation._messages_rows import load_ids, load_page
from ..conversation._messages_wire import openai_messages
from ..conversation._payloads import fill
from ..conversation._session_rows import read_rows
from ..conversation._session_writes import (
    advance_peer_generation, is_retired, set_facets, set_title_cells, set_views, title_holder,
)
from ..conversation.lineage import compression_component, compression_tip_in
from ..conversation.sessions import SQLiteV2SessionRepository, _sessions_of
from ..housekeeping import delete_engine
from ._runtime_core import bump
from ._runtime_guards import delete_targets, footprint_children, require_idle
from ._runtime_local import LEGACY_PREFIX, foreign_parent, physical_target

__all__ = ["Context", "delete", "import_sessions", "metadata", "rewind", "write_user_title"]

_PINNED = sql_registry.declare(
    "runtime.delete.pinned", "user read",
    """SELECT 1 FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value
    CROSS JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id
    WHERE v.pinned = 1 LIMIT 1""",
    reason="the json_each argument is the delete's target list; each target is a primary-key seek of its owner view",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
# A deleted chat's legacy binding goes with it once no creation receipt is left for it to bind (a pruned reset ancestor's
# receipt, kept for the segments still living, keeps its binding too).
_DROP_LEGACY_BINDINGS = sql_registry.declare(
    "runtime.delete.legacy_bindings", "user read",
    f"""DELETE FROM state_meta WHERE key IN (
        SELECT '{LEGACY_PREFIX}' || j.value FROM json_each(?1) j
        WHERE NOT EXISTS (SELECT 1 FROM receipts r WHERE r.key = 'create:' || j.value AND r.kind = 'create'))""",
    reason="the json_each argument is the delete's target list; each target probes its creation receipt and its binding "
           "by primary key",
    expect="SCAN j",
)
_MESSAGE = sql_registry.declare(
    "runtime.rewind.message", "user read", "SELECT session_id, role FROM messages WHERE id = ?1",
)
# The newest active row before seq ?2: a backward walk of the (session_id, seq) key that stops at the first entry no
# deactivate edit or cover takes back.
_HEAD_BEFORE = sql_registry.declare(
    "runtime.rewind.head", "hot write",
    """SELECT m.id FROM messages m WHERE m.session_id = ?1 AND m.seq < ?2 AND m.kind IN ('message','observation','compaction')
      AND NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                      WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op = 'deactivate')
      AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                      WHERE c.session_id = m.session_id AND c.kind != 'message' AND c.kind IN ('compaction','prune','rewind')
                        AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
    ORDER BY m.seq DESC LIMIT 1""",
)


@dataclass
class Context:
    """What a command reads beside its payload: the store handle, the write's clock, the caller's owner rule, the
    delete's media folder, the prepared commit and an import's pre-encoded rows."""

    store: Any
    now: float = field(default_factory=time.time)
    owner: Optional[OwnerRule] = None
    media_root: Optional[str] = None
    prepared: Any = None
    encoded: Mapping[str, Any] = field(default_factory=dict)
    memberships: Mapping[str, Optional[str]] = field(default_factory=dict)


# ── metadata ─────────────────────────────────────────────────────────────


def write_user_title(ctx: Context, conn: Any, session_id: str, title: Any) -> set[str]:
    """The user's title on ``session_id`` under the title rules; returns the ids it wrote (the row, and a row the
    uniqueness rule freed the name from)."""
    found = read_rows(conn, [session_id])
    if not found:
        return set()
    row = found[0]
    clean = sanitize_title(title)
    if row["title"] == CANONICAL_BOT_CHAT_TITLE and row["hidden"] and clean != CANONICAL_BOT_CHAT_TITLE:
        raise CanonicalTitleLocked(row["id"])
    written = {row["id"]}
    if clean:
        holder = title_holder(conn, clean, excluding=row["id"])
        ctx.store.sessions._free_title(conn, row["id"], clean)
        if holder is not None:
            written.add(holder)
    set_title_cells(conn, row, clean, "user" if clean else None)
    return written


def _title_voice_chat(ctx: Context, conn: Any, session_id: str, title: Any) -> set[str]:
    """A voice-only chat's name at ``derived`` authority (main 4881d8cfe1f): a later turn's auto-title may replace it,
    and a name another chat holds takes the lineage's next ``#N`` instead of being taken from it."""
    from ._runtime_publish import _TITLE_RANK, _next_title

    found = read_rows(conn, [session_id])
    if not found:
        return set()
    # A title of equal or higher provenance stays, as legacy's non-user title write leaves it.
    if found[0]["title"] is not None and _TITLE_RANK.get(found[0]["title_source"], 0) >= _TITLE_RANK["derived"]:
        return set()
    clean = sanitize_title(title)
    if clean and title_holder(conn, clean, excluding=found[0]["id"]) is not None:
        clean = _next_title(conn, clean)
    set_title_cells(conn, found[0], clean, "derived" if clean else None)
    return {found[0]["id"]}


def _mark_voice_chat(ctx: Context, conn: Any, session_id: str) -> set[str]:
    """Mark a voice-only chat (``_voice_chat`` in its ``model_config``): the listing admits it with no message."""
    found = read_rows(conn, [session_id])
    if not found:
        return set()
    try:
        config = json.loads(found[0]["model_config_json"] or "{}")
    except ValueError:
        config = {}
    config = config if isinstance(config, dict) else {}
    if config.get("_voice_chat") is True:
        return set()
    set_facets(conn, found[0], {"model_config_json": json.dumps({**config, "_voice_chat": True})}, "config",
               now=ctx.now)
    return {found[0]["id"]}


def metadata(ctx: Context, conn: Any, session_id: str, payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    """``rename``, ``archive`` and ``sidebar``: each field in payload order."""
    affected: set[str] = set()
    result: dict[str, Any] = {}
    lineage = compression_component(conn, session_id)
    sessions = _sessions_of(conn, lineage)
    for key, value in payload.items():
        if key == "title":
            # The listing shows a compressed conversation under its live tip's title, so the rename lands there and a
            # committed write advances the whole lineage's revision.
            tip = compression_tip_in(conn, session_id)
            written = (_title_voice_chat(ctx, conn, tip, value) if payload.get("voice_chat")
                       else write_user_title(ctx, conn, tip, value))
            affected |= written
            if written:
                affected.update(lineage)
                if not sanitize_title(value):
                    # An untitled tip lists under an ancestor's title, so a clear clears every row of the lineage.
                    for sid in lineage:
                        affected |= write_user_title(ctx, conn, sid, value)
            tip_row = read_rows(conn, [tip])
            result[key] = tip_row[0]["title"] if tip_row else None
        elif key == "voice_chat":
            affected |= _mark_voice_chat(ctx, conn, compression_tip_in(conn, session_id))
        elif key == "project_membership":
            membership = parse_project_membership(value)
            set_views(conn, sessions, ctx.now, project_id=membership.stored_value())
            affected.update(lineage)
            result["project_membership"] = membership.to_wire()
            result["project_id"] = membership.stored_value()
        else:
            if key == "unread":
                set_views(conn, sessions, ctx.now, last_read_at=0.0 if value else ctx.now)
            elif key == "archived":
                set_views(conn, sessions, ctx.now, archived="user" if value else None)
                if value:
                    # The sidebar's Archive retires the canonical Bot Chat as set_archived does.
                    SQLiteV2SessionRepository._retire_canonical(conn, lineage)
            else:
                set_views(conn, sessions, ctx.now, **{key: int(bool(value))})
            affected.update(lineage)
            result[key] = value
    return affected, result


# ── rewind ───────────────────────────────────────────────────────────────


def _one_row(conn: Any, session_id: str, message_id: int) -> Optional[Any]:
    """The row ``message_id`` of ``session_id`` with its visibility (any visibility), or None."""
    rows, _covers = load_ids(conn, session_id, [message_id], in_write=True)
    return rows[0] if rows else None


def _summarized_by_compaction(conn: Any, physical: str, message_id: int, row: Optional[Any]) -> bool:
    """Whether ``message_id`` is a user turn compaction took out of ``physical``'s live transcript: archived there, or
    still displayed (active or compaction archived) on a compression relative; a row a rewind took back, an assistant
    row or no row is not."""
    found = conn.execute(_MESSAGE, (message_id,)).fetchone()
    if found is None or found[1] != "user":
        return False
    if found[0] == physical:
        return row is not None and row.visibility is RowVisibility.COMPACTION_ARCHIVED
    if found[0] not in compression_component(conn, physical):
        return False
    other = _one_row(conn, found[0], message_id)
    return other is not None and other.visibility in (RowVisibility.ACTIVE, RowVisibility.COMPACTION_ARCHIVED)


def _take_back(holder: Any, conn: Any, physical: str, target: Any, scaffold: Optional[Mapping[str, Any]],
               now: float) -> tuple[int, Optional[Any]]:
    """The rewind write from ``target`` on, reading only the rows from the target to the head: the transcript fences,
    a ``rewind`` cover over each run of active rows from the target on, then the carrier's handoff (``scaffold``) as
    the new head. Returns how many rows went and the handoff row's stamp."""
    session = fence(conn, physical, holder=None, ttl_s=0.0, now=now)
    _guards(conn, session, turn=True, now=now)
    rows = load_page(conn, session, view="all", after=target.seq - 1, in_write=True)[0]
    taken = {row.id for row in rows if row.visibility is RowVisibility.ACTIVE}
    # The archived replies a join of the turn was shown through go with it.
    replies = {row.id for found in joined_replies(holder, rows).values() for row in found}
    _cover_runs(conn, session, rows, taken | replies, "rewind", now)
    if scaffold is None:
        return len(taken), None
    message = NewMessage.from_live(dict(scaffold))
    uids, parts = encode([message])
    (stamp,) = _insert(conn, session, [message], uids, parts, now)
    return len(taken), stamp


def rewind(ctx: Context, conn: Any, session_id: str, payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    """Take back the physical transcript from the user row ``target_message_id`` (a compaction carrier keeps its
    handoff, re-inserted as the new head); the receipt carries the row's typed ask."""
    physical = physical_target(conn, session_id)
    require_idle(conn, [session_id, physical])
    target_id = int(payload["target_message_id"])
    target = _one_row(conn, physical, target_id)
    if target is None or target.visibility is not RowVisibility.ACTIVE or target.role != "user":
        if _summarized_by_compaction(conn, physical, target_id, target):
            raise AuthorityRefusal("invalid_params", field="target_message_id", detail=COMPACTED_TARGET_DETAIL)
        raise AuthorityRefusal("invalid_params", field="target_message_id",
                               detail="target user message is no longer in session history")
    fill(ctx.store.holder(), [target])
    (message,) = openai_messages([target], session_id=physical, include_row_ids=True, summary_markers=True)
    message["id"] = target.id                      # a replayed receipt names the row a client cuts its view at
    handoff, live = split_user_originated_turn(message)
    if handoff is None and payload.get("preserve_compaction_handoff"):
        raise RewindTargetUnavailable("preserve_compaction_handoff requires an active composite carrier")
    taken, stamp = _take_back(ctx.store.holder(), conn, physical, target, handoff, ctx.now)
    if handoff is not None and live is not None:
        message["content"] = live.get("content")
    message["content"] = typed_prompt_content(message.get("content"), message)
    kept = conn.execute(_HEAD_BEFORE, (physical, target.seq)).fetchone()
    head = int(stamp.id) if stamp is not None else (int(kept[0]) if kept is not None else None)
    bump(conn, [session_id], "generation")
    return {session_id, physical}, {"rewound_count": taken, "target_message": message, "new_head_id": head,
                                    "replacement_message_id": int(stamp.id) if stamp is not None else None}


# ── delete ───────────────────────────────────────────────────────────────


_ENGINE_REFUSALS = {"guarded": "session_busy", "folded_session": "storage_unavailable"}


def delete(ctx: Context, conn: Any, session_id: str, payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    """Retire the conversation the target walk reaches, through the shared delete engine in this transaction; the
    engine's victims' projections are purged after the commit."""
    targets = delete_targets(conn, session_id, ctx.owner)
    if payload.get("keep_pinned") and conn.execute(_PINNED, (json.dumps(targets),)).fetchone() is not None:
        # In the writer's transaction, over the writer's own walk: a pin set after the caller's preview, or on a segment
        # or delegate child the listing never showed, still refuses.
        raise AuthorityRefusal("session_pinned", field="session_id", detail="the delete would remove a pinned chat")
    require_idle(conn, targets)
    for row in read_rows(conn, targets):
        advance_peer_generation(conn, row, "session_reset", ctx.now)
    doomed = set(targets)
    bump(conn, [child for child in footprint_children(conn, targets) if child not in doomed])
    result = delete_engine.execute_delete_in_txn(conn, targets, mode="closure", refuse_guarded=True,
                                                 keep_pinned=bool(payload.get("keep_pinned")),
                                                 media_root=ctx.media_root or "", now=ctx.now)
    if result.refusal:
        raise AuthorityRefusal(_ENGINE_REFUSALS.get(result.refusal, result.refusal))
    if set(result.deleted) - doomed:
        # The engine's closure reached rows the walk did not authorize: nothing commits.
        raise AuthorityRefusal("storage_unavailable", field="session_id",
                               detail="the delete closure reached rows outside its target walk")
    conn.execute(_DROP_LEGACY_BINDINGS, (json.dumps(targets),))
    holder = ctx.store.holder()
    conn.after_commit(lambda: delete_engine.post_commit_purge(holder, result))
    return set(), {"deleted_ids": targets}


# ── import ───────────────────────────────────────────────────────────────


def import_sessions(ctx: Context, conn: Any, session_id: str,
                    payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    """Import the payload's absent rows (``ctx.encoded`` holds each one's rows, spilled before the write); a parent
    outside the payload links only when its history-control record agrees with the child's under ``ctx.owner``."""
    from ..housekeeping import _portability

    normalized, errors = _portability.validate_payload(list(payload["sessions"]))
    if errors or not normalized or session_id != str(normalized[0]["session"]["id"]).strip():
        raise AuthorityRefusal("invalid_params")
    imported: list[str] = []
    skipped: list[str] = []
    parents: list[tuple[str, str, str]] = []
    own = ctx.store.sessions.store_owner()
    for item in normalized:
        raw = item["session"]
        sid = str(raw["id"]).strip()
        if is_retired(conn, sid):
            raise AuthorityRefusal("admission_conflict", field="sessions",
                                   detail=f"session {sid} was deleted here; a deleted session is not restored")
        if conn.execute(_portability._EXISTS, (sid,)).fetchone():
            skipped.append(sid)
            continue
        _portability._write_row(conn, raw, item["messages"], ctx.encoded[sid], sid, own_profile=own,
                                project_id=ctx.memberships.get(sid), now=ctx.now)
        parent = str(raw.get("parent_session_id") or "").strip()
        if parent:
            parents.append((sid, parent, _portability._link_kind(raw.get("model_config"), parent)))
        imported.append(sid)
    fresh = set(imported)
    foreign = [edge for edge in parents if edge[1] not in fresh and foreign_parent(conn, edge[0], edge[1], ctx.owner)]
    edges = [edge for edge in parents if edge not in foreign]
    detached = _portability._attach_parents(conn, edges, ctx.now) + len(foreign)
    return fresh, {"ok": True, "imported": len(imported), "skipped": len(skipped), "imported_ids": imported,
                   "skipped_ids": skipped, "detached": detached, "errors": []}
