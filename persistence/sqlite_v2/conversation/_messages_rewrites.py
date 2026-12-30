"""The whole-transcript rewrites on the log: user-turn rewinds, refused-turn retention, replace, compact, in-place
prune rewrites, the stale marker purge and the held-row compare.

No row is ever updated. A rewind is a ``rewind`` cover entry over each run of live rows it takes out; a compaction is
one ``compaction`` entry (the summary row) covering the live rows up to the watermark, followed by the rest of the
replacement and clones of the rows that arrived after the watermark (a clone keeps its row's uid); a prune rewrite is a
``prune_rewrite`` edit carrying the rewritten parts. Each runs in one state.db transaction that pins what it read.
Configuration patches land as a ``prefix`` entry (cause ``compaction`` or ``config``) on the session.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import re
import time
from typing import Any, Mapping, Optional, Sequence

from persistence import (
    CompressionInProgress, MessageId, PruneRowStale, PruneRowUnresolved, RowVisibility, SessionId,
    SessionRowMissing, TurnLeaseLost,
)
from persistence.conversation.messages import (
    CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_METADATA_KEY, HeldMessage, MarkerPurgeReport, NewMessage,
    PrunedRowChange, PruneRewriteResult, Reaction, ReplaceMode, ReplaceResult, RowStamp,
)
from persistence.core.canonical import canonical_json
from process_identity import holder_process_is_dead
from session_rules.turns import (
    _durable_content, _is_ephemeral_scaffolding, _loaded_view_content, flatten_message_text,
    history_before_user_originated_turn, retryable_user_text, sanitize_context, split_user_originated_turn,
    user_originated_turn_view,
)

from .. import sql_registry
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._messages_append import drop_shadowed_checkpoints, encode
from ._messages_edits import _REACT, _TAKE, queue_purge
from ._messages_edits import _current as current_reactions
from ._messages_joins import joined_replies
from ._messages_log import append_edit, fence, insert_entries, insert_parts, transcript_write
from ._messages_rows import Row, load_ids, load_page
from ._messages_wire import openai_messages
from ._parts import (
    CONTENT_SLOT, OWNED_SLOTS, RAW_TOOL_CALLS_SLOT, UNSET, Part, entry_kind, entry_role, epochs, parts_from_cells,
    row_snapshot, slot_part,
)
from ._payloads import fill, spill
from ._session_rows import SIDECAR_CONFIG_KEYS, same_json, sidecars_of
from ._session_writes import prefix_cells, put_prefix_bodies, put_sidecars

__all__ = [
    "HISTORY_CHANGED", "RewindTargetUnavailableError", "carry_reactions", "held_mismatches", "held_reactions",
    "plan_from", "plan_rewind", "purge_markers", "replace", "retain_refused", "rewind_result", "rewind_write",
    "rewrite_pruned", "rewritten_held",
]

HISTORY_CHANGED = "session history changed before the rewind could be persisted"
_ACTIVE_CHANGED = "active transcript changed before the rewind could be persisted"
_UNIDENTIFIED = "rewind target has no durable row identity"
_TARGET_CHANGED = "rewind target changed before it could be persisted"
_HANDOFF_LOST = "rewind did not retain its compaction handoff"
_MARKER = re.compile(r"^\[[A-Za-z_][A-Za-z0-9_.-]*\]$")


class RewindTargetUnavailableError(ValueError):
    """No rewindable user turn at the requested ordinal (mapped to ``RewindTargetUnavailable``)."""


_COVER = sql_registry.declare(
    "messages.rewrite.cover", "hot write",
    """INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq)
SELECT ?1, COALESCE(MAX(seq), 0) + 1, ?2, ?3, ?4, ?5 FROM messages WHERE session_id = ?1""",
)
_COMPACTION = sql_registry.declare(
    "messages.rewrite.compaction", "hot write",
    """INSERT INTO messages(session_id, seq, kind, role, created_at, finish_reason, token_count, from_seq, to_seq,
                     legacy_uid)
SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'compaction', ?2, ?3, ?4, ?5, ?6, ?7, ?8 FROM messages WHERE session_id = ?1
RETURNING id, seq""",
)
_DEACTIVATE_MANY = sql_registry.declare(
    "messages.rewrite.deactivate_many", "hot write",
    """INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op)
SELECT ?1, (SELECT COALESCE(MAX(seq), 0) FROM messages WHERE session_id = ?1) + j.key + 1, 'edit', ?2, j.value, j.value,
       'deactivate'
FROM json_each(?3) j""",
    reason="one deactivate edit per retired row (a JSON array of its seqs), at seqs after the session's newest entry (a "
           "(session_id, seq) autoindex probe)",
    expect="VIRTUAL TABLE INDEX",
)
_LEASES = sql_registry.declare(
    "messages.rewrite.leases", "hot write",
    "SELECT resource, holder, expires_at FROM leases WHERE session_id = ?1 AND resource IN ('turn', 'compaction')",
)
_DELETE = sql_registry.declare(
    "messages.rewrite.delete", "admin",
    "DELETE FROM messages WHERE id IN (SELECT value FROM json_each(?2)) AND session_id = ?1",
    reason="the named entries only (a JSON array), each a rowid seek; parts and reactions go by cascade",
    expect="VIRTUAL TABLE INDEX",
)
_ALL_IDS = sql_registry.declare(
    "messages.rewrite.all_ids", "admin",
    "SELECT id FROM messages WHERE session_id = ?1 AND kind != 'prefix' ORDER BY seq",
    reason="one session's entries (its (session_id, seq) autoindex range)",
    expect="(session_id=?)",
)
_PREFIX = sql_registry.declare(
    "messages.rewrite.prefix", "hot write",
    """SELECT (SELECT pp.system_prompt FROM prefix_prompts pp WHERE pp.sha256 = x.system_prompt_sha256),
       (SELECT pt.tools_json FROM prefix_tools pt WHERE pt.sha256 = x.tools_sha256),
       x.model, x.model_config_json, x.cwd, x.git_repo_root, x.git_branch,
       (SELECT r.sidecars_json FROM session_runtime r WHERE r.session_id = s.id), x.system_prompt_sha256, x.tools_sha256
FROM sessions s LEFT JOIN prefixes x ON x.sha256 = (
    SELECT e.prefix_sha256 FROM messages e INDEXED BY messages_edits
    WHERE e.session_id = s.id AND e.kind != 'message' AND e.kind = 'prefix' ORDER BY e.seq DESC LIMIT 1)
WHERE s.id = ?1""",
    reason="the session by primary key; its newest prefix entry by a backward seek of messages_edits stopped by LIMIT 1",
    expect="messages_edits (session_id=? AND kind=?)",
)
_PUT_PREFIX = sql_registry.declare(
    "messages.rewrite.prefix_put", "hot write",
    """INSERT OR IGNORE INTO prefixes(sha256, system_prompt_sha256, tools_sha256, model, model_config_json, cwd,
                            git_repo_root, git_branch, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)""",
)
_PREFIX_ENTRY = sql_registry.declare(
    "messages.rewrite.prefix_entry", "hot write",
    """INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause)
SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'prefix', ?2, ?3, ?4 FROM messages WHERE session_id = ?1""",
)
_FACETS = ("system_prompt", "tools_json", "model", "model_config_json", "cwd", "git_repo_root", "git_branch")


# ------------------------------------------------------------------ shared pieces

def _rows(conn: Any, session_id: str) -> list[Row]:
    return load_page(conn, session_id, view="all", in_write=True)[0]


def _active(rows: Sequence[Row]) -> list[Row]:
    return [r for r in rows if r.visibility is RowVisibility.ACTIVE]


def _cover(conn: Any, session_id: str, kind: str, lo: int, hi: int, now: float) -> None:
    conn.execute(_COVER, (session_id, kind, now, int(lo), int(hi)))
    bump_session_projection_revision(conn)


def _cover_runs(conn: Any, session_id: str, rows: Sequence[Row], taken: set[int], kind: str, now: float) -> None:
    """One ``kind`` cover per run of consecutive rows (in seq order) whose ids are in ``taken``."""
    run: list[Row] = []
    for row in list(rows) + [None]:                                  # type: ignore[list-item]
        if row is not None and row.id in taken:
            run.append(row)
            continue
        if run:
            _cover(conn, session_id, kind, run[0].seq, run[-1].seq, now)
            run = []


def _retire(conn: Any, session_id: str, rows: Sequence[Row], taken: set[int], now: float, *,
            cover: bool) -> None:
    """Take ``taken`` out of the transcript as rewound without counting a user-turn rewind: a ``deactivate`` edit
    over each, plus (``cover``) a ``prune`` cover over each run so the totals retract them (a compaction's own cover
    already spans what it retires)."""
    seqs = [r.seq for r in rows if r.id in taken]
    if not seqs:
        return
    conn.execute(_DEACTIVATE_MANY, (session_id, now, json.dumps(seqs)))
    bump_session_projection_revision(conn)
    if cover:
        _cover_runs(conn, session_id, rows, taken, "prune", now)


def _guards(conn: Any, raw_id: str, *, turn: bool = True, compaction: Optional[str] = "reject",
            now: Optional[float] = None) -> None:
    """The holder-blind lease guard of a user mutation, run before the session checks: a live compaction lease on the
    id refuses (``CompressionInProgress``), then a live turn lease on its conversation (``TurnLeaseLost``). A stale
    lease (expired, or held by a provably dead process) is reclaimed: its holder is cleared, fencing a late flush.
    ``turn=False`` skips the turn lease; ``compaction`` None skips the compaction lease, a holder name lets that
    holder's own live lease through (``"reject"`` refuses any)."""
    from ..authority._shared import conversation_key
    from ..authority.coordination import _LEASE, _LEASE_RELEASE
    now = time.time() if now is None else now
    leases = {resource: (holder, expires) for resource, holder, expires in conn.execute(_LEASES, (raw_id,))}
    checks: list[tuple[str, str, type]] = []
    if compaction is not None:
        checks.append(("compaction", raw_id, CompressionInProgress))
    if turn:
        key = conversation_key(conn, raw_id)
        if key != raw_id:
            found = conn.execute(_LEASE, (key, "turn")).fetchone()
            leases["turn"] = (found[0], found[1]) if found is not None else (None, None)
        checks.append(("turn", key, TurnLeaseLost))
    for resource, lease_key, refusal in checks:
        holder, expires = leases.get(resource, (None, None))
        if holder is None or (resource == "compaction" and holder == compaction):
            continue
        if expires is not None and float(expires) > now and not holder_process_is_dead(holder):
            raise refusal(SessionId(raw_id))
        conn.execute(_LEASE_RELEASE, (lease_key, resource, holder))


def _insert(conn: Any, session_id: str, messages: Sequence[NewMessage], uids: Sequence[Any],
            parts: Sequence[Sequence[Part]], now: float) -> list[RowStamp]:
    times = epochs([m.timestamp for m in messages], now)
    entries = [(entry_kind(m), entry_role(m.role), t,
                m.finish_reason, m.token_count if type(m.token_count) is int else None, u.message_uid)
               for m, u, t in zip(messages, uids, times)]
    placed = insert_entries(conn, session_id, entries)
    call_seqs: dict[str, int] = {}
    rows = []
    for (mid, seq), p in zip(placed, parts):
        rows.append((mid, seq, p, dict(call_seqs)))
        call_seqs.update({part.call_id: seq for part in p if part.kind == "tool_call" and part.call_id})
    insert_parts(conn, session_id, rows)
    return [RowStamp(id=MessageId(mid), timestamp=entry[2], db_row_snapshot=row_snapshot(mid, seq),
                     message_uid=u.message_uid, tool_call_uids=u.tool_call_uids, tool_call_uid=u.tool_call_uid)
            for (mid, seq), entry, u in zip(placed, entries, uids)]


def _clone(conn: Any, session_id: str, rows: Sequence[Row]) -> list[tuple[int, int]]:
    """Append copies of ``rows`` (their entry columns and current parts; a clone keeps its row's uid); returns each
    copy's ``(id, seq)``."""
    if not rows:
        return []
    entries = [(r.entry["kind"], r.entry["role"], r.entry["created_at"], r.entry["finish_reason"],
                r.entry["token_count"], r.entry["legacy_uid"]) for r in rows]
    placed = insert_entries(conn, session_id, entries)
    insert_parts(conn, session_id, [(mid, seq, [Part(p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name,
                                                     p.effect, p.body, p.blob_sha256) for p in r.parts], {})
                                    for (mid, seq), r in zip(placed, rows)])
    for (mid, _seq), r in zip(placed, rows):
        _put_reactions(conn, session_id, mid, current_reactions(conn, r.id) if r.reactions else ())
    return placed


def _put_reactions(conn: Any, session_id: str, message_id: int, reactions: Sequence[Reaction]) -> None:
    """Give a copy of a row that row's current ``reactions``, seen or not."""
    for reaction in reactions:
        cur = conn.execute(_REACT, (message_id, session_id, reaction.author, reaction.emoji, reaction.at))
        if reaction.seen:
            conn.execute(_TAKE, (cur.lastrowid, reaction.at))


def held_reactions(conn: Any, rows: Sequence[Row]) -> dict[str, list[Reaction]]:
    """The current reactions of ``rows`` by message uid: what a write that takes those rows out of the transcript hands
    to the rows it writes for the same messages (:func:`carry_reactions`). Read before a write that deletes them."""
    return {r.cells["message_uid"]: found for r in rows if r.reactions and r.cells.get("message_uid")
            and (found := current_reactions(conn, r.id))}


def carry_reactions(conn: Any, session_id: str, held: dict[str, list[Reaction]], written: Sequence[RowStamp]) -> None:
    for stamp in written:
        _put_reactions(conn, session_id, int(stamp.id), held.pop(stamp.message_uid, ()))


def _patch_config(conn: Any, session_id: str, patch: Mapping[str, Any], cause: str, now: float, *,
                  system_prompt: Optional[str] = None) -> None:
    """Append a ``prefix`` entry carrying the session's current prefix with ``patch`` merged into its model config (a
    None value removes the key) and, when given, ``system_prompt`` as its prompt; a sidecar key
    (:data:`SIDECAR_CONFIG_KEYS`) is set or removed on the session's runtime row instead, and leaves the prefix
    config."""
    row = conn.execute(_PREFIX, (session_id,)).fetchone()
    facets = dict(zip(_FACETS, row)) if row is not None else dict.fromkeys(_FACETS)
    if system_prompt is not None:
        facets["system_prompt"] = system_prompt
    try:
        config = json.loads(facets["model_config_json"]) if facets["model_config_json"] else {}
    except ValueError:
        config = {}
    if not isinstance(config, dict):
        config = {}
    sidecars = {key: value for key, value in patch.items() if key in SIDECAR_CONFIG_KEYS}
    for key, value in patch.items():
        if value is None or key in sidecars:            # a sidecar key's value lives on the runtime row
            config.pop(key, None)
        else:
            config[key] = value
    facets["model_config_json"] = canonical_json(config) if config else None
    sha = hashlib.sha256(canonical_json(facets).encode("utf-8")).hexdigest()
    known = dict(zip(("system_prompt", "tools_json"), row[len(_FACETS) + 1:])) if row is not None else None
    put_prefix_bodies(conn, facets, known)
    conn.execute(_PUT_PREFIX, (sha, *prefix_cells(facets), now))
    conn.execute(_PREFIX_ENTRY, (session_id, now, sha, cause))
    bump_session_projection_revision(conn)
    if sidecars:
        current = sidecars_of(row[len(_FACETS)] if row is not None else None)
        merged = dict(current)
        for key, value in sidecars.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
        if not same_json(merged, current):
            put_sidecars(conn, session_id, merged, now)


def _comparable(row: Row) -> tuple:
    """A row's identity as a held message names it: role, content (loaded view), call id and calls."""
    calls = json.loads(row.cells["tool_calls"]) if row.cells.get("tool_calls") else []
    return (row.role, _loaded_view_content(row.role, row.cells.get("content")), row.cells.get("tool_call_id"),
            tuple(json.dumps(c, sort_keys=True) for c in calls))


def _held_key(held: HeldMessage) -> tuple:
    return (held.role, _loaded_view_content(held.role, held.content), held.tool_call_id,
            tuple(json.dumps(c, sort_keys=True) for c in held.tool_calls))


def _rewritten(row: Row, held: HeldMessage) -> bool:
    if held.db_row_snapshot is not None:
        return held.db_row_snapshot != row.snapshot
    return _held_key(held) != _comparable(row)


# ------------------------------------------------------------------ rewinds

def _user_indices(messages: Sequence[Mapping[str, Any]]) -> list[int]:
    return [i for i, m in enumerate(messages) if user_originated_turn_view(m) is not None]


def _comparison_content(message: Mapping[str, Any]) -> Any:
    return _loaded_view_content(str(message.get("role") or ""), _durable_content(message.get("content")))


def plan_rewind(conn: Any, session_id: str, user_ordinal: int, *, warm_history: Optional[Sequence[Mapping]] = None,
                require_retryable: bool = False, require_composite: bool = False) -> dict[str, Any]:
    """Every read and check of a user-turn rewind (the legacy plan, on the log's active rows)."""
    active = load_page(conn, session_id, view="active")[0]
    return plan_from([r.id for r in active], openai_messages(active, session_id=session_id, include_row_ids=True),
                     openai_messages(active, session_id=session_id, include_row_ids=True, repair_alternation=True),
                     user_ordinal, warm_history=warm_history, require_retryable=require_retryable,
                     require_composite=require_composite)


def plan_from(expected: Sequence[int], stored: Sequence[Mapping[str, Any]], durable: Sequence[Mapping[str, Any]],
              user_ordinal: int, *, warm_history: Optional[Sequence[Mapping]] = None, require_retryable: bool = False,
              require_composite: bool = False) -> dict[str, Any]:
    """The rewind plan's checks on its three durable reads: the active ids, the stored projection and the repaired
    one (with row ids)."""
    expected = [int(i) for i in expected]
    stored = [dict(m) for m in stored]
    durable = [dict(m) for m in durable]
    durable_user = _user_indices(durable)
    if user_ordinal < 0:
        user_ordinal = max(len(durable_user) + user_ordinal, 0)
    if user_ordinal >= len(durable_user):
        raise RewindTargetUnavailableError("target user message is no longer in session history")
    target_index = durable_user[user_ordinal]
    target = durable[target_index]
    durable_prefix, live_view = history_before_user_originated_turn(durable, target_index)
    scaffold, _ = split_user_originated_turn(target)
    if require_composite and scaffold is None:
        raise RewindTargetUnavailableError("target user message is not a compaction carrier")
    prefix = durable_prefix
    if warm_history is not None:
        warm = [dict(m) for m in warm_history if not _is_ephemeral_scaffolding(m)]
        warm_user = _user_indices(warm)
        if len(warm_user) != len(durable_user):
            raise RuntimeError(HISTORY_CHANGED)
        prefix, warm_live_view = history_before_user_originated_turn(warm, warm_user[user_ordinal])
        if _comparison_content(live_view) != _comparison_content(warm_live_view):
            raise RuntimeError(HISTORY_CHANGED)
    live_text = retryable_user_text(live_view.get("content")) if require_retryable else None
    target_row_id = target.get("_row_id")
    if not isinstance(target_row_id, int):
        raise RuntimeError(_UNIDENTIFIED)
    stored_view = next((user_originated_turn_view(m) for m in stored if m.get("_row_id") == target_row_id), None)
    if stored_view is None:
        raise RuntimeError(HISTORY_CHANGED)
    return {"target_row_id": target_row_id, "expected_active_ids": expected,
            "expected_target_content": stored_view.get("content"), "scaffold": scaffold, "prefix": prefix,
            "durable_prefix": durable_prefix, "live_view": live_view, "live_text": live_text,
            "durable_user": durable_user, "user_ordinal": user_ordinal}


def _rewind_in(conn: Any, holder: Any, session_id: str, target_id: int, *,
               expected_active: Optional[Sequence[int]], expected_content: Any,
               scaffold: Optional[Mapping[str, Any]], now: float,
               keep_target: bool = False) -> tuple[Row, int, Optional[RowStamp]]:
    """The rewind write inside an open transaction: guards, pins, a ``rewind`` cover over each live run from the
    target on (with ``keep_target`` the target takes a ``prune`` cover instead, staying displayed), then the
    scaffold as the new head. Returns the target row, the rows taken out and the scaffold's stamp."""
    _guards(conn, session_id, now=now)
    fence(conn, session_id, holder=None, ttl_s=0.0, now=now)
    rows = _rows(conn, session_id)
    active = _active(rows)
    if expected_active is not None and [r.id for r in active] != list(expected_active):
        raise RuntimeError(_ACTIVE_CHANGED)
    target = next((r for r in rows if r.id == target_id), None)
    if target is None or target.role != "user":
        raise ValueError(f"rewind target {target_id} is not a user message of session {session_id}")
    if target.visibility is not RowVisibility.ACTIVE:
        raise ValueError("rewind target is not active")
    fill(holder, [target])
    _handoff, live = split_user_originated_turn({"role": "user", "content": target.cells["content"],
                                                 "display_metadata": target.display_metadata()})
    if live is None and not keep_target:
        raise ValueError("rewind target is not a user-originated turn")
    live_content = None if live is None else live.get("content")
    if isinstance(live_content, str):
        live_content = sanitize_context(live_content).strip()
    if expected_content is not None and live_content != expected_content:
        raise RuntimeError(_TARGET_CHANGED)
    taken = {r.id for r in active if r.seq >= target.seq and not (keep_target and r.id == target.id)}
    # The archived replies a join of the turn was shown through go with it.
    replies = {r.id for found in joined_replies(holder, rows).values() for r in found if r.seq >= target.seq}
    _cover_runs(conn, session_id, rows, taken | replies, "rewind", now)
    if keep_target:
        _cover(conn, session_id, "prune", target.seq, target.seq, now)
    stamp = None
    if scaffold is not None:
        message = NewMessage.from_live(scaffold)
        uids, parts = encode([message])
        (stamp,) = _insert(conn, session_id, [message], uids, parts, now)
    return target, len(taken) + (1 if keep_target else 0), stamp


def rewind_write(holder: Any, session_id: str, plan: Mapping[str, Any]) -> tuple[int, Optional[RowStamp]]:
    """The pinned rewind write of ``plan``: the rows rewound and the scaffold's stamp (None without a scaffold)."""
    now = time.time()
    try:
        _target, rewound, stamp = transcript_write(holder, lambda conn: _rewind_in(
            conn, holder, session_id, plan["target_row_id"], expected_active=plan["expected_active_ids"],
            expected_content=plan["expected_target_content"], scaffold=plan["scaffold"], now=now))
    except ValueError as exc:
        raise RewindTargetUnavailableError(str(exc)) from exc
    return rewound, stamp


def rewind_result(plan: Mapping[str, Any], rewound: int, stamp: Optional[RowStamp], *, warm: bool,
                  adopt_row_ids: bool) -> dict[str, Any]:
    """The rewind's outcome from its plan and write: the prefix (the scaffold carrying its stored identity), the live
    view and text, the counts."""
    durable_prefix = [dict(m) for m in plan["durable_prefix"]]
    prefix = durable_prefix if not warm else [dict(m) for m in plan["prefix"]]
    if plan["scaffold"] is not None:
        if stamp is None or not durable_prefix:
            raise RuntimeError(_HANDOFF_LOST)
        durable_prefix[-1].update({"_row_id": int(stamp.id), "_db_persisted": True, "message_uid": stamp.message_uid})
        prefix[-1] = durable_prefix[-1]
    if adopt_row_ids and warm and len(prefix) == len(durable_prefix) and all(
            w.get("role") == d.get("role") and bool(w.get("display_kind")) == bool(d.get("display_kind"))
            and _comparison_content(w) == _comparison_content(d) for w, d in zip(prefix, durable_prefix)):
        for warm_message, durable_message in zip(prefix, durable_prefix):
            if isinstance(durable_message.get("_row_id"), int):
                warm_message["_row_id"] = durable_message["_row_id"]
            if durable_message.get("message_uid"):
                warm_message["message_uid"] = durable_message["message_uid"]
    live_view = dict(plan["live_view"])
    live_text = plan["live_text"] if plan["live_text"] is not None else flatten_message_text(live_view.get("content"))
    return {"prefix": tuple(prefix), "live_view": live_view, "live_text": live_text, "rewound_count": rewound,
            "turns_undone": len(plan["durable_user"]) - plan["user_ordinal"]}


def retain_refused(holder: Any, session_id: str, *, notice: str, boundary_row_id: Optional[int]) -> bool:
    """Take a safety-refused turn out of the model context, keeping its user row in the display projection."""
    with holder.read(snapshot=True) as conn:
        active = load_page(conn, session_id, view="active")[0]
        target = next((r for r in active if r.id == boundary_row_id and r.role == "user"), None) \
            if isinstance(boundary_row_id, int) and boundary_row_id > 0 else None
        if target is not None:
            handoff, _live = split_user_originated_turn({"role": "user", "content": target.cells["content"],
                                                         "display_metadata": target.display_metadata()})
            target_id, keep_handoff, expected = target.id, handoff is not None, [r.id for r in active]
        else:
            try:
                plan = plan_rewind(conn, session_id, -1)
            except RewindTargetUnavailableError:
                return False
            target_id, keep_handoff, expected = plan["target_row_id"], plan["scaffold"] is not None, \
                plan["expected_active_ids"]
    now = time.time()

    def write(conn: Any) -> bool:
        rows = _rows(conn, session_id)
        target = next((r for r in rows if r.id == target_id), None)
        scaffold = None
        if keep_handoff and target is not None:
            fill(holder, [target])
            scaffold, _live = split_user_originated_turn({"role": "user", "content": target.cells["content"],
                                                          "display_metadata": target.display_metadata()})
        target, _count, _stamp = _rewind_in(conn, holder, session_id, target_id, expected_active=expected,
                                            expected_content=None, scaffold=scaffold, now=now, keep_target=True)
        meta = dict(target.display_metadata() or {})
        meta.pop("reactions", None)
        meta[CONTENT_REFUSED_METADATA_KEY] = {"notice": notice}
        append_edit(conn, session_id, target.seq, "display",
                    [slot_part("display_metadata", meta), slot_part("display_kind", CONTENT_REFUSED_DISPLAY_KIND)],
                    now=now)
        return True
    try:
        return bool(transcript_write(holder, write))
    except ValueError as exc:
        raise RewindTargetUnavailableError(str(exc)) from exc


# ------------------------------------------------------------------ replace

def _replace_identity(role: str, content: Any, tool_call_id: Any, calls: Sequence[Any]) -> tuple:
    """What a kept-prefix match compares, serialized as the legacy columns held it: structured content and the calls
    as JSON in their own key order (a reordered mapping is a different row)."""
    content = _loaded_view_content(role, content)
    if isinstance(content, (dict, list)):
        content = ("json", json.dumps(content))
    return (role, content, tool_call_id, json.dumps(list(calls)) if calls else None)


def _repeats(row: Row, message: NewMessage) -> bool:
    calls = json.loads(row.cells["tool_calls"]) if row.cells.get("tool_calls") else []
    return (_replace_identity(row.role, row.cells.get("content"), row.cells.get("tool_call_id"), calls)
            == _replace_identity(message.role, message.content, message.tool_call_id, list(message.tool_calls)))


_RECOUNT = sql_registry.declare(
    "messages.replace.recount", "hot write",
    """INSERT INTO messages(session_id, seq, kind, created_at, edit_op)
       SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'edit', ?2, 'recount' FROM messages WHERE session_id = ?1""",
)


def replace(holder: Any, raw_id: str, messages: Sequence[NewMessage], mode: ReplaceMode, *,
            reject_active_turn_lease: bool) -> ReplaceResult:
    # Reasoning travels on assistant rows only, as the legacy row insert kept it.
    messages = [m if m.role == "assistant" else dataclasses.replace(
        m, reasoning=None, reasoning_content=None, reasoning_details=None, codex_reasoning_items=None,
        codex_message_items=None) for m in messages]
    uids, parts = encode(messages)
    parts = spill(holder, parts, patience_s=60.0)
    now = time.time()

    def write(conn: Any) -> tuple[ReplaceResult, list[int]]:
        if reject_active_turn_lease:
            _guards(conn, raw_id, now=now)
        try:
            session_id = fence(conn, raw_id, holder=None, ttl_s=0.0, now=now)
        except SessionRowMissing:
            if messages:
                raise
            return ReplaceResult(rows=()), []                         # nothing to write: the id stays absent
        rows = _rows(conn, session_id)
        active = _active(rows)
        deleted: list[int] = []
        kept: list[RowStamp] = []
        start = 0
        if mode is ReplaceMode.DESTRUCTIVE:
            deleted = [int(r[0]) for r in conn.execute(_ALL_IDS, (session_id,))]
        elif mode is ReplaceMode.PRESERVE_EXISTING_ARCHIVE:
            deleted = [r.id for r in active]
            if any(r.kind == "compaction" for r in active):
                # The archive a deleted summary covered stays archived under its own cover.
                _cover_runs(conn, session_id, rows, {r.id for r in rows
                                                     if r.visibility is RowVisibility.COMPACTION_ARCHIVED}, "prune", now)
        else:
            fill(holder, active[:len(messages)])               # a spilled body is compared whole, not by its preview
            while start < min(len(active), len(messages)) and _repeats(active[start], messages[start]):
                row = active[start]
                kept.append(RowStamp(id=MessageId(row.id), timestamp=float(row.cells["timestamp"]),
                                     db_row_snapshot=None, message_uid=row.cells.get("message_uid") or ""))
                start += 1
            _retire(conn, session_id, rows, {r.id for r in active[start:]}, now, cover=True)
            if kept:
                conn.execute(_RECOUNT, (session_id, now))
                bump_session_projection_revision(conn)
        reactions = held_reactions(conn, active[start:])
        if deleted:
            conn.execute(_DELETE, (session_id, json.dumps(deleted)))
            bump_session_projection_revision(conn)
        stamps = _insert(conn, session_id, messages[start:], uids[start:], parts[start:], now)
        carry_reactions(conn, session_id, reactions, stamps)
        drop_shadowed_checkpoints(conn, holder, session_id, [(s.id, m) for s, m in zip(stamps, messages[start:])], now)
        return ReplaceResult(rows=tuple(kept + stamps)), deleted

    result, deleted = transcript_write(holder, write)
    if deleted:
        queue_purge(holder, raw_id, deleted)
    return result


# ------------------------------------------------------------------ prune rewrites and the held compare

def _changed(before: NewMessage, after: NewMessage) -> list[Part]:
    """The parts of ``after`` in every slot whose value differs from ``before`` (a slot ``after`` drops is unset)."""
    old = {p.ordinal: (p.format, p.body) for p in parts_from_cells(before)}
    new_parts = parts_from_cells(after)
    new = {p.ordinal: p for p in new_parts}
    out: list[Part] = []
    for ordinal in sorted(set(old) | set(new)):
        if ordinal not in OWNED_SLOTS and ordinal < RAW_TOOL_CALLS_SLOT:
            continue
        part = new.get(ordinal)
        if part is None:
            out.append(Part(ordinal, "annotation", UNSET, body=""))
        elif old.get(ordinal) != (part.format, part.body):
            out.append(part)
    if any(p.ordinal >= RAW_TOOL_CALLS_SLOT for p in out):
        out = [p for p in out if p.ordinal < RAW_TOOL_CALLS_SLOT] + [p for p in new_parts
                                                                      if p.ordinal >= RAW_TOOL_CALLS_SLOT]
    return out


def rewrite_pruned(holder: Any, raw_id: str, changes: Sequence[PrunedRowChange], *,
                   model_config_patch: Optional[Mapping[str, Any]], lease_holder: Optional[str],
                   ttl_s: float) -> PruneRewriteResult:
    now = time.time()

    def write(conn: Any) -> PruneRewriteResult:
        try:
            session_id = fence(conn, raw_id, holder=lease_holder, ttl_s=max(0.1, ttl_s), now=now)
        except SessionRowMissing:
            if changes:
                raise PruneRowUnresolved(SessionId(raw_id)) from None
            if model_config_patch is not None:
                raise ValueError(f"Session not found: {raw_id}") from None
            return PruneRewriteResult(rewritten=0, snapshots=())
        rows = _active(_rows(conn, session_id))
        plans: list[tuple[Row, list[Part]]] = []
        for change in changes:
            held = change.original
            row = None
            if held.row_id is not None:
                row = next((r for r in rows if r.id == int(held.row_id)), None)
            elif held.message_uid:
                named = [r for r in rows if r.cells.get("message_uid") == held.message_uid]
                row = named[0] if len(named) == 1 else None
            if row is None:
                raise PruneRowUnresolved(SessionId(raw_id))
            if held.db_row_snapshot is None:
                fill(holder, [row])                            # without a version the bodies are compared, whole
            if _rewritten(row, held):
                raise PruneRowStale(SessionId(raw_id))
            plans.append((row, _changed(change.before, change.replacement)))
        snapshots: list[Optional[str]] = []
        rewritten = 0
        for row, parts in plans:
            if not parts:
                snapshots.append(None)
                continue
            _eid, seq = append_edit(conn, session_id, row.seq, "prune_rewrite", parts, now=now)
            snapshots.append(row_snapshot(row.id, seq))
            rewritten += 1
        if model_config_patch:
            _patch_config(conn, session_id, model_config_patch, "config", now)
        return PruneRewriteResult(rewritten=rewritten, snapshots=tuple(snapshots))

    return transcript_write(holder, write)


def held_mismatches(rows: Sequence[Row], held: Sequence[HeldMessage]) -> list[int]:
    """Ids of persisted held messages whose active row no longer holds what they hold: the ownership version when
    the message carries one, else the load-lens identity; a message without a row id is named by its uid when it
    carries a version. Absent and inactive rows are not reported."""
    by_id = {r.id: r for r in rows}
    out: list[int] = []
    for message in held:
        if not message.persisted or message.role not in ("user", "assistant", "tool"):
            continue
        if message.row_id is not None:
            row = by_id.get(int(message.row_id))
        elif message.db_row_snapshot is not None and message.message_uid:
            row = next((r for r in reversed(rows) if r.visibility is RowVisibility.ACTIVE and r.role == message.role
                        and r.cells.get("message_uid") == message.message_uid), None)
        else:
            continue
        if row is not None and row.visibility is RowVisibility.ACTIVE and _rewritten(row, message):
            out.append(row.id)
    return out


def rewritten_held(conn: Any, session_id: str, held: Sequence[HeldMessage]) -> tuple[MessageId, ...]:
    return tuple(MessageId(i) for i in held_mismatches(load_page(conn, session_id, view="active")[0], held))


# ------------------------------------------------------------------ marker purge

_MARKER_ROWS = sql_registry.declare(
    "messages.markers.find", "admin",
    """SELECT m.session_id, m.id FROM messages m CROSS JOIN parts c ON c.message_id = m.id AND c.ordinal = 4
WHERE m.role = 'assistant' AND m.kind IN ('message', 'observation', 'compaction')
  AND EXISTS (SELECT 1 FROM parts t WHERE t.message_id = m.id AND t.ordinal >= 100)
  AND length(c.body) < 256 AND substr(ltrim(c.body), 1, 1) = '['""",
    reason="admin repair over every assistant entry of the store (O(messages), as legacy's scan)",
    expect="SCAN m",
)


_SNAPSHOT = sql_registry.declare(
    "messages.markers.snapshot", "admin",
    "VACUUM INTO ?",
    reason="a whole-store copy of state.db before an admin repair writes (as legacy's pre-clean backup)",
)


def _snapshot(holder: Any) -> str:
    """Copy state.db beside itself (``VACUUM INTO`` on a reader) and return the copy's path."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = str(holder.db_path.with_name(f"{holder.db_path.name}.pre-clean-markers-backup-{stamp}"))
    with holder.read() as conn:
        conn.execute(_SNAPSHOT, (path,))
    return path


def purge_markers(holder: Any, *, dry_run: bool, backup: bool) -> MarkerPurgeReport:
    def find(conn: Any, in_write: bool) -> list[tuple[str, int, int]]:
        found = []
        by_session: dict[str, list[int]] = {}
        for sid, mid in conn.execute(_MARKER_ROWS):
            by_session.setdefault(sid, []).append(int(mid))
        for sid, ids in by_session.items():
            for row in load_ids(conn, sid, ids, in_write=in_write)[0]:
                content = row.cells.get("content")
                if isinstance(content, str) and _MARKER.fullmatch(content.strip()) and row.cells.get("tool_calls"):
                    found.append((sid, row.id, row.seq))
        return found

    with holder.read() as conn:
        affected = find(conn, False)
    if dry_run or not affected:
        return MarkerPurgeReport(dry_run=dry_run, rows_affected=len(affected),
                                 row_ids=tuple(MessageId(i) for _s, i, _q in affected), backup_path=None)
    backup_path = _snapshot(holder) if backup else None

    def write(conn: Any) -> list[tuple[str, int, int]]:
        rows = find(conn, True)
        for sid, _mid, seq in rows:
            append_edit(conn, sid, seq, "content", [Part(CONTENT_SLOT, "text", "plain", body="")])
        return rows
    affected = transcript_write(holder, write)
    return MarkerPurgeReport(dry_run=False, rows_affected=len(affected),
                             row_ids=tuple(MessageId(i) for _s, i, _q in affected), backup_path=backup_path)
