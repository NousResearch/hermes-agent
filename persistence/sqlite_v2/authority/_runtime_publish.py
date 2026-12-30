"""The receipted mutation commands that publish a new physical target or route inside ``mutate``'s write: ``branch``
(an independent local route with its copied transcript and frozen policy), ``reset`` (a fresh target for a local
conversation) and ``compress`` (a prepared summary, always in place).

A published child is a ``sessions`` row whose ``links`` edge names its kind (``branch`` or
``reset``), created by the lineage repository's own child step (routing, owner, tools and git copied from the
parent; project membership kept except on a reset). A branch's prefix config carries the parent's rejected-thinking
set, ``_branched_from`` and ``_fork_after_row_id``, the child's largest copied message id (``0`` when nothing was
copied), which every later prefix write carries forward. Message bodies over the spill threshold are written to payloads.db before the write opens
(:func:`encode_compress`).
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Mapping, Optional, cast

from persistence import AuthorityRefusal, RowVisibility, SessionId
from persistence.authority.bindings import local_session_id
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY
from session_rules.route_entries import Platform, SessionEntry, SessionSource, _now, build_session_key

from .. import sql_registry
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S
from ..conversation import _messages_append, _payloads
from ..conversation._messages_log import insert_entries, insert_parts
from ..conversation._messages_edits import _REACT, _TAKE
from ..conversation._messages_edits import _current as current_reactions
from ..conversation._messages_display import model_only
from ..conversation._messages_joins import joined_replies
from ..conversation._messages_rows import load_ids, load_page
from ..conversation._parts import JOINED_SLOT, Part
from ..conversation._session_handoff import _shown
from ..conversation._session_listing import numbered_titles
from ..conversation._session_rows import read_rows
from ..conversation._session_writes import (
    advance_peer_generation, set_facets, set_origin, set_title_cells, title_holder,
)
from ..conversation.lineage import _insert_child
from ..conversation.sessions import _SET_END
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._runtime_commands import Context, write_user_title
from ._runtime_core import bump, counters
from ._runtime_guards import (
    active_turn_transcript_mark, has_active_branch_turn, require_branchable, require_idle, require_target_advanceable,
    validate_prepared,
)
from ._runtime_local import advance_local_target, receipt_of, validate_local_lineage, write_receipt, write_route
from ._runtime_picks import picks_on
from ._shared import compression_relatives

__all__ = ["branch", "compress", "encode_compress", "reset"]

_NUMBERED_TITLE = re.compile(r"^(.*?) #(\d+)$")
# Title provenance rank (a pre-provenance NULL title ranks as the user's).
_TITLE_RANK = {None: 2, "user": 2, "auto": 1, "derived": 0}

_RELINK = sql_registry.declare(
    "runtime.publish.relink", "hot write", "UPDATE links SET kind = ?2 WHERE session_id = ?1",
)
# A reset discards the unknown workers of the conversation's lineage (the JSON array) that no admission owns.
_DISCARD_WORKERS = sql_registry.declare(
    "runtime.reset.discard_workers", "hot write",
    """UPDATE runs SET status = 'terminal', ended_at = ?2, updated_at = ?2
    WHERE session_id IN (SELECT value FROM json_each(?1)) AND status = 'unknown' AND id NOT LIKE 'admission-worker:%'
    RETURNING id, session_id""",
    reason="the conversation's lineage ids (a JSON array of a few ids), each one runs_session_status seek",
    expect="runs_session_status (session_id=? AND status=?)",
)


def _local_receipt(conn: Any, session_id: str) -> tuple[dict[str, Any], str]:
    """The session's local receipt and its validated target; ``runtime_coordination_required`` without a receipt."""
    receipt = receipt_of(conn, session_id)
    if receipt is None:
        raise AuthorityRefusal("runtime_coordination_required")
    return receipt, validate_local_lineage(conn, receipt)


def _row(conn: Any, session_id: str) -> Any:
    found = read_rows(conn, [session_id])
    if not found:
        raise AuthorityRefusal("storage_unavailable")
    return found[0]


def _publish_child(ctx: Context, conn: Any, parent: Any, child_id: str, *, kind: str, source: str,
                   model: Optional[str], config: Mapping[str, Any], cwd: Optional[str],
                   system_prompt: Optional[str] = None) -> Any:
    """The child session of ``parent`` with its ``kind`` edge; returns the child's row."""
    child = CompressionChild(SessionId(child_id), source, model=model, model_config=dict(config), system_prompt=system_prompt,
                             cwd=cwd, profile_name=parent["profile_name"])
    _insert_child(conn, parent, child, ctx.store.sessions.store_owner(), ctx.now)
    if kind != "continuation":
        conn.execute(_RELINK, (child_id, kind))            # _insert_child's prefix entry bumped the revision
    return _row(conn, child_id)


def _profile_from_session_key(session_key: Any) -> Optional[str]:
    """The profile namespace of an ``agent:<ns>:...`` key, else None: ``default`` for ``main``, ``main`` for the
    marked ``main~``, else the slot is the profile id."""
    parts = str(session_key or "").split(":")
    if len(parts) < 2 or parts[0] != "agent":
        return None
    namespace = parts[1] or "main"
    if namespace == "main":
        return "default"
    return "main" if namespace == "main~" else namespace


def _next_title(conn: Any, base_title: str) -> str:
    """The next name in ``base_title``'s lineage (``"my session"`` then ``"my session #2"``)."""
    match = _NUMBERED_TITLE.match(base_title)
    base = match.group(1) if match else base_title
    titles = [title for _sid, title, _started in numbered_titles(conn, base)]
    if title_holder(conn, base, excluding="") is not None:
        titles.append(base)
    if not titles:
        return base
    numbers = [int(found.group(2)) for found in map(_NUMBERED_TITLE.match, titles) if found]
    return f"{base} #{max([1, *numbers]) + 1}"


# ── branch ───────────────────────────────────────────────────────────────


# How many active rows past an assistant boundary one read takes while looking for the end of its tool results.
_TOOL_PAGE = 16
# Interim answers the stop gates stamp with the reason that made them interim: they complete no turn.
_INTERIM_FINISH = frozenset({"incomplete", "verification_required", "background_completion_pending",
                             "verify_hook_continue", "kanban_terminal_required"})
_CONTINUED = sql_registry.declare(
    "runtime.branch.continued", "hot read",
    """SELECT 1 FROM links k JOIN sessions p ON p.id = k.from_session_id
    WHERE k.session_id = ?1 AND p.end_reason = 'compression' LIMIT 1""",
)


def _completed_boundary(rows: list[Any]) -> int:
    """The id of the last active row that completed a turn: an assistant reply with no tool calls, not hidden and not
    interim, or a standalone compaction summary (a hidden user row marked ``_compressed_summary``, the whole
    transcript after a compression; a summary merged into a live user turn is not one); 0 when none did."""
    done = [row.id for row in rows if (
        row.role == "user" and row.cells.get("_compressed_summary") and row.cells.get("display_kind") == "hidden") or (
        # Not ``tool_call_list``: inside the write a large call is only a preview, which decodes to no calls.
        row.role == "assistant" and row.cells.get("tool_calls") in (None, "", "[]")
        and (row.cells.get("display_kind") or "") != "hidden"
        and (row.entry.get("finish_reason") or "") not in _INTERIM_FINISH)]
    return max(done, default=0)


def _active_turn_ceiling(conn: Any, target: str, watermark: Optional[int]) -> int:
    """The highest row id a branch may copy while a turn is in flight on ``target`` (main aadeec779fd): with the
    claim's mark, the newest active row at or below it, every row the turn writes lying above; when a mid-turn
    compression left no row there (a continuation, or rows archived at or below the mark), the last completed row; a
    fresh turn copies nothing. Without a mark (a bare lease), the last completed row."""
    active = load_page(conn, target, view="active", in_write=True)[0]
    if watermark is None:
        return _completed_boundary(active)
    below = max((row.id for row in active if row.id <= watermark), default=0)
    if below:
        return below
    moved = conn.execute(_CONTINUED, (target,)).fetchone() is not None or any(
        row.id <= watermark and row.visibility is RowVisibility.COMPACTION_ARCHIVED
        for row in load_page(conn, target, view="all", in_write=True)[0])
    return _completed_boundary(active) if moved else 0


def _separate_replies(holder: Any, conn: Any, target: str, rows: list[Any]) -> dict[int, list[Any]]:
    """By id of a join among the target's active ``rows``: the archived replies the chat shows in its place (main
    30352cf0934). Read only when a row is for the model alone."""
    if not any(model_only(row) and row.cells.get("absorbed_message_uids") for row in rows):
        return {}
    return joined_replies(holder, load_page(conn, target, view="all", in_write=True)[0])


def _copied_rows(holder: Any, conn: Any, target: str, through: Optional[int],
                 ceiling: Optional[int] = None) -> list[Any]:
    """The target's rows the branch copies, in seq order: every active one, or those through ``through`` (an active
    row of the target, or a reply shown in place of a live join, else ``invalid_params``) and, after an assistant
    boundary, the tool results that answer its calls. A ``ceiling`` (a turn in flight) bounds both: a ``through`` above
    it names that turn's own rows (``session_busy``), and attached tool results never cross it. A join is copied as the
    separate replies: the child's display would skip it, and its own replay joins them again."""
    rows, bound = _boundary_rows(holder, conn, target, through, ceiling)
    joins = _separate_replies(holder, conn, target, rows)
    if not joins:
        return [row for row in rows if bound is None or row.id <= bound]
    replies = {reply.id: reply for found in joins.values() for reply in found}
    kept = [*(row for row in rows if row.id not in joins), *replies.values()]
    return sorted((row for row in kept if bound is None or row.id <= bound), key=lambda row: row.seq)


def _boundary_rows(holder: Any, conn: Any, target: str, through: Optional[int],
                   ceiling: Optional[int]) -> tuple[list[Any], Optional[int]]:
    """``(active rows, highest id copied)`` of :func:`_copied_rows`; None for no bound. The rows reach past the bound
    when it is a reply shown in place of a later join."""
    if through is None:
        return load_page(conn, target, view="active", in_write=True)[0], ceiling
    found, _covers = load_ids(conn, target, [through], in_write=True)
    if not found:
        raise AuthorityRefusal("invalid_params")
    last = found[0]
    if last.visibility is not RowVisibility.ACTIVE:
        rows = load_page(conn, target, view="active", in_write=True)[0]
        joins = _separate_replies(holder, conn, target, rows)
        if not any(reply.id == through for replies in joins.values() for reply in replies):
            raise AuthorityRefusal("invalid_params")
        if ceiling is not None and through > ceiling:
            raise AuthorityRefusal("session_busy")
        return rows, through
    if ceiling is not None and through > ceiling:
        raise AuthorityRefusal("session_busy")
    if last.role == "assistant":
        while True:
            page = load_page(conn, target, view="active", after=last.seq, limit=_TOOL_PAGE, in_write=True)[0]
            tools = next((i for i, row in enumerate(page)
                          if row.role != "tool" or (ceiling is not None and row.id > ceiling)), len(page))
            if tools:
                last = page[tools - 1]
            if tools < len(page) or len(page) < _TOOL_PAGE:
                break
    return load_page(conn, target, view="active", before=last.seq + 1, in_write=True)[0], last.id


def _copy_rows(conn: Any, child_id: str, rows: list[Any]) -> int:
    """Append copies of ``rows`` (their current parts, uids kept) to the child; an active compaction summary lands as
    a message. Returns the largest copied id, 0 when nothing was copied."""
    if not rows:
        return 0
    entries = [("message" if row.kind == "compaction" else row.kind, row.entry["role"], row.entry["created_at"],
                row.entry["finish_reason"], row.entry["token_count"], row.entry["legacy_uid"]) for row in rows]
    placed = insert_entries(conn, child_id, entries)
    call_seqs: dict[str, int] = {}
    batch = []
    for (message_id, seq), row in zip(placed, rows):
        # A copy a compaction kept is hidden behind its archived original, which the child does not have.
        # ``_shown`` is annotated with the handoff's own Part; it returns the parts it is given, or ``replace`` copies.
        copied: Any = [Part(p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect, p.body,
                            p.blob_sha256) for p in row.parts if p.ordinal != JOINED_SLOT]
        parts = cast(list[Part], _shown(copied))
        batch.append((message_id, seq, parts, dict(call_seqs)))
        call_seqs.update({p.call_id: seq for p in parts if p.kind == "tool_call" and p.call_id})
    insert_parts(conn, child_id, batch)
    for (message_id, _seq), row in zip(placed, rows):
        for reaction in current_reactions(conn, row.id) if row.reactions else ():
            cur = conn.execute(_REACT, (message_id, child_id, reaction.author, reaction.emoji, reaction.at))
            if reaction.seen:
                conn.execute(_TAKE, (cur.lastrowid, reaction.at))
    return max(int(message_id) for message_id, _seq in placed)


def _child_policy(policy: Mapping[str, Any], child: str, prepared: Any) -> dict[str, Any]:
    """The parent's frozen policy, except editor MCP servers (the owner prepared the child's own selection under the
    child's scope); a branch starts at the ``ask`` edit policy."""
    out = dict(policy)
    if "edit_approval_policy" in out:
        out["edit_approval_policy"] = "ask"
    if prepared is None:
        if out.get("editor_mcp_json"):
            raise AuthorityRefusal("runtime_coordination_required")
        return out
    values = prepared.values
    if child != values["child"] or out.get("editor_mcp_json") != values["parent_editor_mcp_json"]:
        raise AuthorityRefusal("revision_conflict")
    return {**out, "editor_mcp_json": values["editor_mcp_json"], "toolsets": values["toolsets"],
            "config_secret_ref": values["config_secret_ref"]}


def branch(ctx: Context, conn: Any, session_id: str, payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    saved, target = _local_receipt(conn, session_id)
    ids = [session_id, target]
    require_branchable(conn, ids)
    # A turn in flight keeps its prompt, partial tool rows and anything queued behind it out of the child.
    ceiling = (_active_turn_ceiling(conn, target, active_turn_transcript_mark(conn, ids))
               if has_active_branch_turn(conn, ids) else None)
    prepared = ctx.prepared
    request_id = prepared.values["request_id"] if prepared is not None else "branch:" + uuid.uuid4().hex
    child_id = str(local_session_id(saved["profile_id"], saved["principal_id"], request_id))
    policy = _child_policy(saved["policy"], child_id, prepared)
    copied = _copied_rows(ctx.store.holder(), conn, target, payload.get("through_message_id"), ceiling)
    # The child keeps the parent's owning profile: a served secondary's origin names it.
    origin = (saved.get("entry") or {}).get("origin") or {}
    source = SessionSource(Platform.LOCAL, child_id, user_id=saved["principal_id"], chat_type="dm",
                           profile=origin.get("profile") if isinstance(origin, dict) else None)
    route = build_session_key(source, profile=_profile_from_session_key(saved.get("route")))
    stamp = _now()
    entry = SessionEntry(route, child_id, stamp, stamp, origin=source, platform=Platform.LOCAL)
    parent = _row(conn, target)
    child = _publish_child(ctx, conn, parent, child_id, kind="branch", source=policy["source"],
                           model=policy.get("model"), config={"_branched_from": target}, cwd=policy.get("cwd"),
                           system_prompt=parent["system_prompt"])
    set_origin(conn, child, session_key=route, chat_id=child_id, origin_text=json.dumps(source.to_dict()))
    fork_after = _copy_rows(conn, child_id, copied)
    # Keeps what the child was published with (the marker and the parent's rejected-thinking set).
    set_facets(conn, child, {"model_config_json": json.dumps({**child.config, "_fork_after_row_id": fork_after})},
               "config", now=ctx.now)
    if payload.get("title"):
        write_user_title(ctx, conn, child_id, payload["title"])
    else:
        # Untitled: the next name in the parent's lineage, so the child is its own titled sidebar row.
        title = _next_title(conn, parent["title"] or "branch")
        ctx.store.sessions._free_title(conn, child_id, title)
        set_title_cells(conn, child, title, "derived")
    receipt = {"profile_id": saved["profile_id"], "principal_id": saved["principal_id"], "request_id": request_id,
               "session_id": child_id, "route": route, "entry": entry.to_dict(), "policy": policy,
               # The copied policy holds the parent's picks; the child's refresh keeps them as picks.
               "picks": sorted(picks_on(conn, session_id))}
    write_route(conn, route, entry.to_dict(), ctx.now)
    write_receipt(conn, child_id, receipt, ctx.now)
    return {session_id}, {"branched_session_id": child_id, "copied_messages": len(copied)}


# ── reset ────────────────────────────────────────────────────────────────


def reset(ctx: Context, conn: Any, session_id: str, payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    """Publish a fresh child of the local conversation's target and end the target; queued input does not hold it."""
    saved, target = _local_receipt(conn, session_id)
    lineage = sorted(compression_relatives(conn, {session_id, target}))
    from ..workers._core import retire
    for run_id, sid in conn.execute(_DISCARD_WORKERS, (json.dumps(lineage), ctx.now)).fetchall():
        retire(ctx.store.holder(), conn, run_id, sid, now=ctx.now)     # with its read receipts
    require_target_advanceable(conn, [session_id, target])
    parent = _row(conn, target)
    policy = saved["policy"]
    previous = SessionEntry.from_dict(saved["entry"])
    stamp = _now()
    child_id = uuid.uuid4().hex
    entry = SessionEntry(previous.session_key, child_id, stamp, stamp, origin=previous.origin,
                         platform=previous.platform, chat_type=previous.chat_type,
                         display_name=previous.display_name, is_fresh_reset=True)
    _publish_child(ctx, conn, parent, child_id, kind="reset", source=policy["source"], model=policy.get("model"),
                   config={"_reset_from": target}, cwd=policy.get("cwd"))
    conn.execute(_SET_END, (parent["sid"], ctx.now, "session_reset"))
    bump_session_projection_revision(conn)
    advance_peer_generation(conn, parent, "session_reset", ctx.now)
    advance_local_target(conn, target, child_id, ctx.now, entry=entry.to_dict())
    bump(conn, [session_id], "generation")
    found = counters(conn, session_id)
    # The receipt advance already moved the logical owner's revision.
    return set(), {"target_session_id": child_id, "previous_target_session_id": target,
                   "execution_generation": 0 if found is None else found[1]}


# ── compress ─────────────────────────────────────────────────────────────


def encode_compress(holder: Any, prepared: Any) -> Optional[tuple[Any, ...]]:
    """The prepared summary's rows ready to write (bodies over the spill threshold written to payloads.db, in their
    own transaction, before the mutation's write opens): ``(messages, uids, parts)``; None without them."""
    values = getattr(prepared, "values", None)
    if not isinstance(values, Mapping):
        return None
    raw = values.get("messages")
    if not isinstance(raw, list) or not all(isinstance(m, Mapping) for m in raw):
        return None
    messages = [NewMessage.from_live(dict(m)) for m in raw]
    uids, parts = _messages_append.encode(messages)
    return messages, uids, _payloads.spill(holder, parts, patience_s=TRANSCRIPT_WRITE_PATIENCE_S)


def _retired_thinking_patch(conn: Any, target: str, values: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The config patch adding the prepared ``retired_thinking`` fingerprints to the target's stored rejected-thinking
    set, read on the receipt's connection so a concurrent refusal's entries are kept; None when nothing was retired
    (main e50b563404)."""
    retired = values.get("retired_thinking") or ()
    if not retired:
        return None
    stored = read_rows(conn, [target], texts=False)[0].config.get(ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY)
    known = {v for v in stored if isinstance(v, str) and v} if isinstance(stored, list) else set()
    return {ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY: sorted(known | set(retired))}


def compress(ctx: Context, conn: Any, session_id: str, payload: Mapping[str, Any]) -> tuple[set[str], dict[str, Any]]:
    snapshot = validate_prepared(conn, session_id, ctx.prepared)
    values = ctx.prepared.values
    encoded = ctx.encoded.get("compress")
    if encoded is None:
        raise AuthorityRefusal("invalid_params")
    target = snapshot.target
    # Compaction is always in place (main d460d3f2249): the conversation keeps its id and its name. The one compaction
    # body marks each kept copy, so a display shows its message once and in its place.
    from ..workers._session import _ReceiptStore
    _ReceiptStore(ctx.store.holder(), conn).messages.compact(
        SessionId(target), encoded[0], watermark=None, model_config_patch=_retired_thinking_patch(conn, target, values))
    bump(conn, [session_id], "generation")
    found = counters(conn, session_id)
    return {session_id, target}, {"target_session_id": target, "previous_target_session_id": target,
                      "execution_generation": 0 if found is None else found[1],
                      "message_count": len(values.get("messages") or ()), "summary": values.get("summary")}
