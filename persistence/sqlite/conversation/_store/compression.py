"""Compression lineage: the chain walks, child publication, orphan repair, cooldowns and the durable counters."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import partial
from typing import Any, Optional, TypeVar

from persistence.sqlite._state.common import _BOUNDARY_END_REASONS, _ended_by_compression, is_automatic_end_reason
from persistence.sqlite._state.packed_rows import fetch_rows
from persistence.sqlite._schema_ddl import _RESET_CHILD_SQL, _non_continuation_child_sql, _sql_json_extract
from persistence.sqlite.conversation._store.compaction_display import carried_text
from persistence.sqlite.conversation._store.core import _session_row_dict
from persistence.sqlite.conversation._store.messages import _clone_message_rows, _execute_transcript_write, _insert_message_rows, _is_explicit_fork_child_row, _tail_rows_after_watermark
from persistence.sqlite.conversation._store.messages_sql import _min_timestamp, _stamp_compaction_summary_timestamps
from persistence.sqlite.conversation._store.uid_carry import _carry_parent_timestamps
from persistence.conversation.sessions import path_text
from persistence.sqlite.conversation._store.sql_common import (
    _COMPRESSION_LOCK_ROW_SQL as _LOCK_ROW_SQL, _ENDED_ROW_SQL, _PUBLISHED_CONTINUATION_SQL,
    _SUBAGENT_CHILD_CLAUSE, _placeholders, _sql_session_last_active, absent_optional_columns,
)
from persistence.sqlite.conversation._store.reply_clock import recompute
from persistence.sqlite.conversation._store.turn_clock import _running_claim_started_at, restore_turn_clock
from persistence.sqlite._holder import ReadHolder, StoreHolder
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY

logger = logging.getLogger("hermes_state")

_T = TypeVar("_T")
_Row = dict[str, Any]

_COOLDOWN_ROW_SQL = "SELECT compression_failure_cooldown_until, compression_failure_error FROM sessions WHERE id = ?"
_SET_COOLDOWN_SQL = (
    "UPDATE sessions SET compression_failure_cooldown_until = ?, compression_failure_error = ? WHERE id = ?")
# Merge-max with any longer live deadline so a later shorter write cannot reopen the thrash window (#96775).
# The error column always takes the latest diagnostic. Binds (deadline, deadline, error, id).
_RECORD_COOLDOWN_SQL = (
    "UPDATE sessions SET compression_failure_cooldown_until = CASE "
    "WHEN compression_failure_cooldown_until IS NOT NULL AND compression_failure_cooldown_until > ? "
    "THEN compression_failure_cooldown_until ELSE ? END, compression_failure_error = ? WHERE id = ?")

_CHAIN_STEP_SQL = f"""
                    SELECT child.id
                    FROM sessions parent
                    JOIN sessions child ON child.parent_session_id = parent.id
                    WHERE parent.id = ?
                      AND parent.end_reason = 'compression'
                      AND {_sql_json_extract('child.model_config', '$._branched_from')} IS NULL
                      AND {_sql_json_extract('child.model_config', '$._delegate_from')} IS NULL
                      AND NOT ({_RESET_CHILD_SQL.format(a='child')})
                      AND COALESCE(child.source, '') != 'tool'
                      {_SUBAGENT_CHILD_CLAUSE}
                    ORDER BY
                      CASE
                        WHEN child.end_reason = 'compression' THEN 0
                        WHEN child.ended_at IS NULL THEN 1
                        ELSE 2
                      END,
                      {_sql_session_last_active("child")} DESC,
                      child.started_at DESC,
                      child.id DESC
                    LIMIT 1
                    """
# Every ``(parent, id)`` step the walks from a JSON list of ids take. UNION drops a step taken before, so walks
# that meet share the rest and a cycle ends.
_CHAIN_STEPS_SQL = f"""
        WITH RECURSIVE walk(parent, id) AS (
            SELECT NULL, value FROM json_each(?)
            UNION
            SELECT walk.id, ({_CHAIN_STEP_SQL.replace("parent.id = ?", "parent.id = walk.id")}) FROM walk WHERE walk.id IS NOT NULL
        )
        SELECT parent, id FROM walk WHERE parent IS NOT NULL AND id IS NOT NULL"""

_CHAIN_CAP = 1000

# Conversation-level keys a rotation carries. ``_chat_adopted`` (``gateway.session_lifecycle.CHAT_ADOPTED_MARKER``):
# a delegate row the user resumed a chat onto stays that chat's conversation, or the route guard rejects the new tip.
# ``cron_inbox*`` (cron/inbox.py): or a continued item leaves the Inbox, or re-badges as unread. ``_worktrees``
# (agent/session_worktrees.py): or the composer's branch list empties.
_CONVERSATION_MODEL_CONFIG_KEYS = ("onboarding_run", "prompt_refresh_epoch", "_chat_adopted",
                                   "cron_inbox", "cron_inbox_continued", "_worktrees")

# What a branch (``_branched_from``) starts with from its parent: the retired and rejected signed-thinking
# fingerprints (agent/anthropic_thinking_replay.py). The branch copies the parent's transcript, so its first request
# would otherwise replay the retired blocks and draw the same 400 (#139791). A copy: what the branch learns later
# never reaches the parent. Reset and delegate children copy no transcript and start with none.
_BRANCH_MODEL_CONFIG_KEYS = (ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY,)


def branch_model_config(parent_model_config: Any, model_config: _Row) -> _Row:
    """*model_config* for a branch child, over the ``_BRANCH_MODEL_CONFIG_KEYS`` of its parent's stored
    *parent_model_config*. Every branch writer inserts through here, in the transaction that creates the child row."""
    from persistence.sqlite.conversation._store.sessions import _parse_model_config
    parent = _parse_model_config(parent_model_config)
    return {**{key: parent[key] for key in _BRANCH_MODEL_CONFIG_KEYS if key in parent}, **model_config}


# --- chain walks ----------------------------------------------------------------------------------


def _walk_compression_chain(session_id: str, step) -> list[str]:
    """Root-first ids from *session_id* through its tip; ``step(id)`` returns the ``_CHAIN_STEP_SQL`` row.
    ``_CHAIN_CAP`` is a defensive bound above real lineages (~180 deep, #125041); cycles end on their own."""
    chain = {session_id: None} if session_id else {}
    current = session_id
    for _ in range(_CHAIN_CAP):
        row = step(current)
        current = row["id"] if row is not None else None
        if not current or current in chain:
            break
        chain[current] = None
    return list(chain)


def _chain_sql_reader(sql: str, read: Callable[..., _T]) -> Callable[..., _T]:
    """``read(sql, *args)``. A reader never migrates, so a store from before ``created_source`` lacks the column;
    none of its rows can then be subagent-created without the ``_delegate_from`` marker the step already excludes.
    The first refusal switches every later read."""
    def attempt(*args) -> _T:
        nonlocal sql
        try:
            return read(sql, *args)
        except sqlite3.OperationalError as exc:
            if "created_source" not in str(exc):
                raise
            sql = sql.replace(_SUBAGENT_CHILD_CLAUSE, "")
            return read(sql, *args)
    return attempt


def get_compression_chain(holder: ReadHolder, session_id: str) -> list[str]:
    """Walk the compression-continuation chain forward: root-first through the tip (``[session_id]`` when no
    continuation). A continuation is a child of a session with ``end_reason='compression'`` that is no
    branch/delegate/tool child; children that continue the chain or are still live win over stale closed siblings
    such as ``ws_orphan_reap``. Timestamps do not decide: racing writers insert the real continuation before the
    parent's ``ended_at`` and a stale websocket later creates a sibling after it."""
    with holder._read_ctx() as conn:
        return _walk_compression_chain(session_id, _chain_sql_reader(
            _CHAIN_STEP_SQL, lambda sql, current: conn.execute(sql, (current,)).fetchone()))


def get_compression_chains(holder: ReadHolder, session_ids: Collection[str]) -> dict[str, list[str]]:
    """``get_compression_chain`` of each of *session_ids*, in one query."""
    if not session_ids:
        return {}
    ids = (json.dumps(list(session_ids)),)
    with holder._read_ctx() as conn:
        steps = _chain_sql_reader(_CHAIN_STEPS_SQL, lambda sql: fetch_rows(conn, sql, ids))()
    step_from = {row["parent"]: row for row in steps}
    return {session_id: _walk_compression_chain(session_id, step_from.get) for session_id in session_ids}


def get_compression_tip(holder: ReadHolder, session_id: str) -> Optional[str]:
    """Live tip of a compression chain; the input id when no continuation exists."""
    chain = get_compression_chain(holder, session_id)
    return chain[-1] if chain else session_id


def _compression_tip_on(holder: StoreHolder, conn, session_id: str) -> str:
    """``get_compression_tip`` read on a writer's own connection: inside its transaction no rotation
    can publish between finding the tip and writing it."""
    return _walk_compression_chain(session_id, lambda current: conn.execute(_CHAIN_STEP_SQL, (current,)).fetchone())[-1]


def _is_compression_child_row(holder: ReadHolder, child: _Row) -> bool:
    from persistence.sqlite.conversation._store.sessions import get_session
    parent_id = child.get("parent_session_id")
    # A reset fork of a compression-ended parent is its own conversation, not the continuation (#114271).
    if not parent_id or _is_explicit_fork_child_row(holder, child, include_reset=True):
        return False
    parent = get_session(holder, parent_id)
    return bool(parent and parent.get("end_reason") == "compression")


def _continues_parent(holder: ReadHolder, row: _Row, *, tool: bool) -> bool:
    """``_is_compression_child_row``. Every ``tool`` row reads as a fork there, but rotation copies the parent's
    source onto its continuation, so a ``--source tool`` run's own rows are judged without it."""
    return _is_compression_child_row(holder, {**row, "source": None} if tool else row)


def _lineage_root(holder: ReadHolder, session: _Row, *, tool: bool) -> _Row:
    """The first segment above *session* in its lineage; a ``tool`` climb takes only hops where both rows are ``tool``."""
    from persistence.sqlite.conversation._store.sessions import get_session
    root, seen = session, {session["id"]}
    while _continues_parent(holder, root, tool=tool):
        parent = get_session(holder, root["parent_session_id"])
        if not parent or parent["id"] in seen or (tool and parent.get("source") != "tool"):
            break
        root = parent
        seen.add(root["id"])
    return root


def _lineage_from(holder: ReadHolder, root: _Row, *, tool: bool) -> list[str]:
    """*root* and its compression continuations, in chronological order."""
    children_sql = "SELECT * FROM sessions WHERE parent_session_id = ?" + (" AND source = 'tool'" if tool else "")
    lineage: dict[str, None] = {}
    current: Optional[_Row] = root
    while current and current["id"] not in lineage:
        lineage[current["id"]] = None
        if current.get("end_reason") != "compression":
            break
        rows = holder._read_all(f"{children_sql} ORDER BY started_at ASC", (current["id"],))
        current = next((row for row in map(dict, rows) if _continues_parent(holder, row, tool=tool)), None)
    return list(lineage)


def get_compression_lineage(holder: ReadHolder, session_id: str) -> list[str]:
    """Return compression ancestors through tip in chronological order."""
    from persistence.sqlite.conversation._store.sessions import get_session
    session = get_session(holder, session_id)
    if not session or _is_explicit_fork_child_row(holder, session):
        return [session_id] if session else []
    lineage = _lineage_from(holder, _lineage_root(holder, session, tool=False), tool=False)
    # Later tips are included only when the requested session itself was compacted.
    return lineage if session_id in lineage else [session_id]


def get_tool_rotation_root(holder: ReadHolder, session_id: str) -> str:
    """Root of a ``--source tool`` run's compression chain (``_continues_parent``). A ``tool`` fork of another
    source's session keeps its own id."""
    from persistence.sqlite.conversation._store.sessions import get_session
    session = get_session(holder, session_id)
    if not session or session.get("source") != "tool":
        return session["id"] if session else session_id
    return _lineage_root(holder, session, tool=True)["id"]


def get_rotation_lineage(holder: ReadHolder, session_id: str) -> list[str]:
    """``get_compression_lineage``, with a ``--source tool`` run's rotations joined by ``get_tool_rotation_root``'s rule."""
    from persistence.sqlite.conversation._store.sessions import get_session
    session = get_session(holder, session_id)
    if not session or session.get("source") != "tool":
        return get_compression_lineage(holder, session_id)
    lineage = _lineage_from(holder, _lineage_root(holder, session, tool=True), tool=True)
    return lineage if session_id in lineage else [session_id]


def _session_turn_lease_key_on_conn(holder: StoreHolder, conn, session_id: str) -> str:
    """Walk compression parents on ``conn`` to the conversation lease key. Must share
    the connection of the lease INSERT/UPDATE/DELETE: a failed lookup must not yield a
    child id the write then persists. Markers bind to ``parent_session_id``. Lock
    errors propagate so ``_execute_write`` can retry."""
    def _row(sid: str) -> Optional[_Row]:
        row = conn.execute(
            "SELECT id, parent_session_id, source, model_config, end_reason FROM sessions WHERE id = ?",
            (sid,)).fetchone()
        return dict(row) if row else None

    current = _row(session_id) if session_id else None
    if current is None:
        return session_id
    seen = {session_id}
    while (parent_id := current["parent_session_id"]) and parent_id not in seen:
        if _is_explicit_fork_child_row(holder, current, include_reset=True):
            break
        parent = _row(parent_id)
        if not parent or parent["end_reason"] != "compression":
            break
        seen.add(parent_id)
        current = parent
    return str(current["id"] or session_id)


# --- creating surface -----------------------------------------------------------------------------

_UNSET_CREATED_SOURCES = frozenset({None, "", "unknown", "local"})
_UNSET_CREATED_SQL = "COALESCE({col}, '') IN ('', 'unknown', 'local')"
_CREATED_ROW_SQL = "SELECT parent_session_id, created_source FROM sessions WHERE id = ?"
_UNSET_ANCESTOR_SQL = """
    WITH RECURSIVE up(pid, n) AS (
        SELECT parent_session_id, 1 FROM sessions WHERE id = ?
        UNION ALL
        SELECT s.parent_session_id, up.n + 1 FROM up JOIN sessions s ON s.id = up.pid
        WHERE s.end_reason = 'compression' AND s.created_source = ? AND up.n < ?
    )
    SELECT 1 FROM up CROSS JOIN sessions s ON s.id = up.pid
    WHERE s.end_reason = 'compression' AND """ + _UNSET_CREATED_SQL.format(col="s.created_source") + """
    LIMIT 1
"""
_UNSTAMPED_EDGE_CHILD_SQL = f"""
    SELECT child.id FROM sessions parent JOIN sessions child ON child.parent_session_id = parent.id
    WHERE parent.end_reason = 'compression' AND {_UNSET_CREATED_SQL.format(col="parent.created_source")}
      AND NOT {_UNSET_CREATED_SQL.format(col="child.created_source")}
{_non_continuation_child_sql("child.", "parent.id")}"""


def stamp_compression_ancestors(conn, session_id: str) -> None:
    """Copy *session_id*'s ``created_source`` onto compression ancestors that have none.

    A list page shows a compressed conversation as its root, painted as the tip, and filters on the root's
    ``created_source``. Automatic compression publishes the child before any writer knows the surface, so the turn's
    usage write stamps only the tip; stamping the chain in that same transaction keeps the root matchable without a
    list-time chain walk. Each hop must be the parent's preferred continuation (``_CHAIN_STEP_SQL``); ``unknown``
    and ``local`` count as unset. An ancestor already on the same surface is walked through; another surface stops
    it. A chain with no unset ancestor returns after one query."""
    row = conn.execute(_CREATED_ROW_SQL, (session_id,)).fetchone()
    surface = row["created_source"] if row else None
    if surface in _UNSET_CREATED_SOURCES:
        return
    if conn.execute(_UNSET_ANCESTOR_SQL, (session_id, surface, _CHAIN_CAP)).fetchone() is None:
        return
    current, parent_id = session_id, row["parent_session_id"]
    for _ in range(_CHAIN_CAP):
        parent = parent_id and conn.execute(_CREATED_ROW_SQL, (parent_id,)).fetchone()
        if not parent or parent["created_source"] not in (*_UNSET_CREATED_SOURCES, surface):
            return
        step = conn.execute(_CHAIN_STEP_SQL, (parent_id,)).fetchone()
        if step is None or step["id"] != current:
            return
        if parent["created_source"] != surface:
            conn.execute("UPDATE sessions SET created_source = ? WHERE id = ?", (surface, parent_id))
        current, parent_id = parent_id, parent["parent_session_id"]


def stamp_legacy_compression_chains(holder: StoreHolder) -> int:
    """Stamp the unset ancestors of chains compressed before write-time stamping, through
    ``stamp_compression_ancestors``. One idempotent write transaction, so the owner runs it on every start: a store
    with nothing to repair pays one scan of sessions under the write lock. Returns the rows stamped."""
    def _do(conn):
        before = conn.total_changes
        for row in conn.execute(_UNSTAMPED_EDGE_CHILD_SQL).fetchall():
            stamp_compression_ancestors(conn, row["id"])
        return conn.total_changes - before
    return holder._execute_write(_do)


# --- recovery of closed parents -------------------------------------------------------------------


def reopen_if_explicitly_closed(
    holder: StoreHolder, session_id: str, *, provenance: str, patience_s: Optional[float] = None,
) -> Optional[str]:
    """Clear an explicit-close stamp (``tui_close``, ``cli_close``, ``webhook_complete``, ...) from a
    session a HOST has just proven is still routed to it, returning the reason cleared or None (#106459).
    Automatic stamps are left to publish (#88197); ``compression``, boundary (reset reasons, CLI
    ``new_session``) and stamps with a published continuation own lineage elsewhere and are never touched.
    The UPDATE is conditional on the exact stamp read, so a close landing between read and write survives.

    Only the routing host can make this call. Publication cannot: ``end_session()`` is first-stamp-wins,
    so a close made during a turn that began on a stale stamp is a no-op write. Turn-lease admission
    cannot: the TUI starts its worker before it reaches ``run_conversation()``, so ``session.close`` can
    stamp ``tui_close`` in between and a late lease would clear a deliberate close. Call it under the
    lock that makes the host's registry claim atomic with its teardown (#54878 on the routing table)."""
    from persistence.sqlite.conversation._store.sessions import _NON_CONTINUATION_CHILD_FILTER_SQL
    if not session_id:
        return None

    def _do(conn):
        row = conn.execute(_ENDED_ROW_SQL, (session_id,)).fetchone()
        if row is None or row["ended_at"] is None:
            return None
        reason = row["end_reason"]
        if is_automatic_end_reason(reason) or reason == "compression" or reason in _BOUNDARY_END_REASONS:
            return None
        superseded = conn.execute(
            "SELECT 1 FROM sessions WHERE parent_session_id = ?"
            + _NON_CONTINUATION_CHILD_FILTER_SQL.format(alias="") + " LIMIT 1",
            (session_id,) * 4).fetchone()
        if superseded is not None:
            return None
        conn.execute(
            "UPDATE sessions SET ended_at = NULL, end_reason = NULL "
            "WHERE id = ? AND ended_at = ? AND end_reason = ?",
            (session_id, row["ended_at"], reason))
        restore_turn_clock(conn, session_id)
        return str(reason)
    reason = holder._execute_write(_do, patience_s=patience_s)
    if reason is not None:
        logger.warning(
            "Session %s carried a stale %r end stamp while %s; cleared so the conversation can "
            "compress and a later close is recorded (#106459)", session_id, reason, provenance)
    return reason


def find_live_compression_child(holder: StoreHolder, parent_session_id: str) -> Optional[_Row]:
    """The unique live direct child of a compression-ended session, else None (more than one fails closed)."""
    from persistence.sqlite.conversation._store.sessions import _NON_CONTINUATION_CHILD_FILTER_SQL
    with holder._read_ctx() as conn:
        if not _ended_by_compression(conn.execute(_ENDED_ROW_SQL, (parent_session_id,)).fetchone()):
            return None
        rows = conn.execute(
            "SELECT s.*, COALESCE(sp.prompt, s.system_prompt) AS _system_prompt_resolved "
            "FROM sessions s LEFT JOIN system_prompts sp ON sp.hash = s.system_prompt_hash "
            "WHERE s.parent_session_id = ? AND s.ended_at IS NULL"
            + _NON_CONTINUATION_CHILD_FILTER_SQL.format(alias="s.") + " ORDER BY s.started_at ASC LIMIT 2",
            (parent_session_id,) * 4).fetchall()
    return _session_row_dict(rows[0]) if len(rows) == 1 else None


def _reopen_orphan_on_conn(conn, session_id: str) -> bool:
    """:func:`reopen_orphaned_compression_session` on the caller's write transaction."""
    if (not _ended_by_compression(conn.execute(_ENDED_ROW_SQL, (session_id,)).fetchone())
            or conn.execute(_PUBLISHED_CONTINUATION_SQL, (session_id,)).fetchone() is not None):
        return False
    # refresh_compression_lock() lets an owner revive its own expired row, so reclaim it inside this write txn:
    # refresh-first makes the lease active and aborts recovery; recovery-first deletes the holder so a refresh
    # can't resurrect it.
    lock_row = conn.execute(_LOCK_ROW_SQL, (session_id,)).fetchone()
    if lock_row is not None:
        expires_at = lock_row["expires_at"]
        if expires_at is None or float(expires_at) >= time.time():
            return False
        conn.execute("DELETE FROM compression_locks WHERE session_id = ?", (session_id,))
    conn.execute("UPDATE sessions SET ended_at = NULL, end_reason = NULL WHERE id = ?", (session_id,))
    restore_turn_clock(conn, session_id)
    return True


def reopen_orphaned_compression_session(holder: StoreHolder, session_id: str) -> bool:
    """Reopen a compression parent only when no continuation was published (older
    builds could leave a closed parent after an interrupted handoff). Conservative:
    an active lease or any canonical child means another path owns the lineage."""
    return bool(session_id) and holder._execute_write(lambda conn: _reopen_orphan_on_conn(conn, session_id))


def finalize_orphaned_compression_sessions(holder: StoreHolder) -> int:
    """Mark orphaned compression continuations (parent ended by compression; child has
    messages, no end_reason/ended_at, api_call_count=0, older than 7 days) as
    ``orphaned_compression``. Non-destructive (#20001)."""
    now = time.time()
    return holder._write_rowcount(
        """
                UPDATE sessions
                SET ended_at = ?,
                    end_reason = 'orphaned_compression'
                WHERE api_call_count = 0
                  AND end_reason IS NULL
                  AND ended_at IS NULL
                  AND started_at < ?
                  AND parent_session_id IS NOT NULL
                  AND EXISTS (
                      SELECT 1 FROM sessions p
                      WHERE p.id = sessions.parent_session_id
                        AND p.end_reason = 'compression'
                        AND p.ended_at IS NOT NULL
                  )
                  AND EXISTS (
                      SELECT 1 FROM messages m
                      WHERE m.session_id = sessions.id
                  )
                """,
        (now, now - 7 * 86400)) or 0


# --- child publication ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildPublication:
    """One rotation: the closed parent, its child row and the handoff.

    *watermark* is the parent's highest row already represented in the handoff: later rows (appends landed during the
    slow summary) are column-cloned into the child after it, up to *watermark_ceiling* (None = up to commit).
    *excluded_tail_ids* and *excluded_tail_uids* name rows above it that belong to this rotation's own pre-publish
    flush, unacknowledged ones included. *require_lease_refresh* renews the holder's lease on the same connection
    before the expiry check, so a refresher that died on transient DB errors gets one last chance (#75316, #47202)."""

    parent_session_id: str
    child_session_id: str
    source: str
    messages: list[_Row]
    model: str | None = None
    model_config: _Row | None = None
    system_prompt: str | None = None
    cwd: str | None = None
    profile_name: str | None = None
    compression_lock_holder: str | None = None
    require_compression_lease: bool = True
    require_lease_refresh: bool = False
    lease_ttl_seconds: float = 300.0
    watermark: int | None = None
    watermark_ceiling: int | None = None
    excluded_tail_ids: Collection[int] | None = None
    excluded_tail_uids: Collection[str] | None = None


def publish_compression_child(holder: StoreHolder, **publication) -> None:
    """Atomically close a parent and publish its durable compression child (:class:`ChildPublication` fields):
    closure, child row, and handoff commit in one transaction, so readers see the live parent or a complete child,
    never an ended parent with a missing/empty child."""
    child = ChildPublication(**publication)
    _execute_transcript_write(
        holder, lambda conn: _publish_compression_child_on_conn(holder, conn, child), child.messages)


def _publish_compression_child_on_conn(holder: StoreHolder, conn, child: ChildPublication) -> None:
    """:func:`publish_compression_child` on the caller's write transaction (never commits). The
    owner and the worker/canonical-mutation verbs share this one body so they cannot drift."""
    from persistence.sqlite.conversation._store.local_lineage import advance_local_target
    from persistence.sqlite.conversation._store.sessions import _unarchive_auto_archived_lineage
    parent_id, child_id, messages = child.parent_session_id, child.child_session_id, child.messages
    _hold_publication_lease(conn, child)
    parent = _open_publication_parent(conn, parent_id)
    if not messages:
        raise RuntimeError("Compression child handoff must not be empty")
    _publish_child_session_row(
        holder, conn, parent, parent_session_id=parent_id, child_session_id=child_id, source=child.source,
        model=child.model, model_config=child.model_config, system_prompt=child.system_prompt, cwd=child.cwd,
        profile_name=child.profile_name)
    # Carried handoff tail rows arrive without a timestamp and would otherwise be stamped
    # `now`, breaking their _display_dedupe_key identity with the parent's durable originals
    # and duplicating them in the lineage display read (#59661).
    _carry_parent_timestamps(holder, conn, parent_id, messages)
    # Clone the parent's concurrent tail into the child after the handoff;
    # originals stay in the closed parent for lineage recovery.
    tail_ids, tail_tool_calls = _publication_tail(holder, conn, child)
    # The child's summary sorts with the tail it precedes, cloned tail included, not at rotation time (#156992).
    _stamp_compaction_summary_timestamps(messages, cloned_after_ts=_min_timestamp(conn, tail_ids))
    total_messages, total_tool_calls = _insert_message_rows(
        holder, conn, child_id, messages, originals=carried_text(conn, parent_id, messages))
    if tail_ids:
        _clone_message_rows(holder, conn, tail_ids, session_id=child_id)
    conn.execute(
        "UPDATE sessions SET message_count = ?, tool_call_count = ? WHERE id = ?",
        (total_messages + len(tail_ids), total_tool_calls + tail_tool_calls, child_id))
    updated = conn.execute(
        "UPDATE sessions SET ended_at = ?, end_reason = 'compression' "
        "WHERE id = ? AND ended_at IS NULL", (time.time(), parent_id))
    if updated.rowcount != 1:
        raise RuntimeError(f"Compression parent changed during publication: {parent_id}")
    # A child on a real surface stamps the chain's unset ancestors, so compressing a conversation
    # whose root predates write-time stamping lists it again under its surface.
    stamp_compression_ancestors(conn, child_id)
    advance_local_target(conn, parent_id, child_id)
    if parent["archived"]:
        # A live continuation under an idle-sweep archive re-activates the chat; after the
        # closure above the child is linked into the lineage walk (#117713).
        _unarchive_auto_archived_lineage(conn, child_id)
    # After the handoff rows, the cloned tail and the parent's closure: the child continues the chain,
    # so it starts from the newest reply the chain has finished (``reply_clock.py``).
    recompute(conn, child_id)


def _hold_publication_lease(conn, child: ChildPublication) -> None:
    """Raise unless the publisher still holds the parent's unexpired compression lease (when it must)."""
    from persistence.sqlite._state.errors import CompressionSessionBusyError
    lock_holder, parent_id = child.compression_lock_holder, child.parent_session_id
    if child.require_lease_refresh and lock_holder:
        conn.execute(
            "UPDATE compression_locks SET expires_at = ? WHERE session_id = ? AND holder = ?",
            (time.time() + child.lease_ttl_seconds, parent_id, lock_holder))
    if not child.require_compression_lease:
        return
    row = conn.execute(_LOCK_ROW_SQL, (parent_id,)).fetchone()
    if row is None or not lock_holder or row["holder"] != lock_holder or float(row["expires_at"]) <= time.time():
        raise CompressionSessionBusyError(f"Compression lease lost before publication: {parent_id}")


def _open_publication_parent(conn, parent_id: str) -> sqlite3.Row:
    """The parent's row, live again when only an AUTOMATIC end stamp (tui_shutdown, ws_disconnect, orphan reap,
    idle/LRU evict) closed it: that stamp is stale while this lease holder continues the conversation, and left alone
    it wedges rotation forever (#88197). Deliberate boundaries fail closed."""
    parent = conn.execute(
        """SELECT ended_at, end_reason, cwd, git_branch, git_repo_root,
                      user_id, session_key, chat_id, chat_type,
                      thread_id, display_name, origin_json, profile_name, tool_names,
                      archived, auto_archived, pinned, model_config, created_source,
                      project_id, turn_started_at
               FROM sessions WHERE id = ?""",
        (parent_id,)).fetchone()
    if parent is None:
        raise RuntimeError(f"Compression parent not found: {parent_id}")
    if parent["ended_at"] is not None:
        if not is_automatic_end_reason(parent["end_reason"]):
            raise RuntimeError(f"Compression parent already ended: {parent_id}")
        conn.execute("UPDATE sessions SET ended_at = NULL, end_reason = NULL WHERE id = ?", (parent_id,))
    return parent


def _publication_tail(holder: StoreHolder, conn, child: ChildPublication) -> tuple[list[int], int]:
    """``(ids, tool_call_count)`` of the parent's rows to clone after the handoff (:class:`ChildPublication`)."""
    if child.watermark is None:
        return [], 0
    sql = "SELECT id, tool_calls FROM messages WHERE session_id = ? AND active = 1 AND id > ?"
    params: list[str | int] = [child.parent_session_id, int(child.watermark)]
    if child.watermark_ceiling is not None:
        sql += " AND id <= ?"
        params.append(int(child.watermark_ceiling))
    if ids := sorted({int(i) for i in child.excluded_tail_ids or ()}):
        sql += f" AND id NOT IN ({_placeholders(ids)})"
        params += ids
    if uids := sorted({str(u) for u in child.excluded_tail_uids or () if u}):
        sql += f" AND (message_uid IS NULL OR message_uid NOT IN ({_placeholders(uids)}))"
        params += uids
    return _tail_rows_after_watermark(holder, conn, f"{sql} ORDER BY id", params)


# Copied from the parent as stored: the child keeps its tools[] pin (or its first hop to another surface re-derives
# the array) and its gateway routing/origin columns.
_CHILD_COPIED_COLUMNS = ("tool_names", "git_branch", "git_repo_root", "user_id", "session_key", "chat_id", "chat_type",
                         "thread_id", "display_name", "origin_json")


def _publish_child_session_row(holder: StoreHolder, conn, parent, *, parent_session_id, child_session_id, source,
                               model, model_config, system_prompt, cwd, profile_name) -> None:
    """INSERT the compression child's ``sessions`` row copied from *parent*. Same contract as
    _insert_session_row's compression-fork backfill: the child stays on the parent's profile and keeps
    gateway routing/origin columns; no owner on either side -> this store's profile."""
    from persistence.sqlite.conversation._store.sessions import _own_profile_name, _parse_model_config
    from session_rules.surfaces import created_surface
    config = dict(model_config or {})
    # Pin/archive, the turn clock and the conversation keys are compression-lineage state; canonical branch/reset
    # verbs also publish through here, and their child is its own conversation.
    lineage = {"pinned": 0, "archived": 0, "auto_archived": 0, "turn_started_at": None}
    if "_branched_from" not in config and "_reset_from" not in config:
        stored = _parse_model_config(parent["model_config"])
        config = {**{key: value for key, value in stored.items() if key in _CONVERSATION_MODEL_CONFIG_KEYS}, **config}
        # The pin is lineage-wide (set_session_pinned). So is the archive state: a mixed lineage let the sweep
        # re-stamp a manually archived chat's fresh tip as auto-archived. A turn that compacts mid-run goes on in
        # the child on the same clock; when an automatic end stamp cleared the parent's, the running claim answers.
        clock = parent["turn_started_at"]
        lineage = {"pinned": int(parent["pinned"] or 0), "archived": parent["archived"] or 0,
                   "auto_archived": parent["auto_archived"] or 0,
                   "turn_started_at": _running_claim_started_at(conn, parent_session_id) if clock is None else clock}
    if "_branched_from" in config:
        config = branch_model_config(parent["model_config"], config)
    row = {
        **{column: parent[column] for column in _CHILD_COPIED_COLUMNS}, **lineage,
        "id": child_session_id, "parent_session_id": parent_session_id, "source": source, "model": model,
        # Copy a real creating surface; ``local`` (automatic compression passes the parent's live label) and
        # ``unknown`` are none, so those stay NULL for the turn's ``update_token_counts(source=...)`` to fill.
        "created_source": created_surface(parent["created_source"]) or created_surface(source),
        "model_config": json.dumps(config) if config else None,
        "system_prompt_hash": holder._store_system_prompt(conn, system_prompt),
        "cwd": path_text(cwd) or parent["cwd"],
        "profile_name": profile_name or parent["profile_name"] or _own_profile_name(holder),
        "started_at": time.time(),
        # Continuations and branches carry the explicit project membership; /new resets start unassigned.
        "project_id": None if "_reset_from" in config else parent["project_id"],
    }
    conn.execute(f"INSERT INTO sessions ({', '.join(row)}) VALUES ({_placeholders(row)})", tuple(row.values()))


# --- failure cooldown -----------------------------------------------------------------------------


def _cooldown_row(exists: bool, cooldown_until, error) -> _Row:
    return {"session_exists": exists,
            "cooldown_until": float(cooldown_until) if cooldown_until is not None else None, "error": error}


def record_compression_failure_cooldown(
    holder: StoreHolder, session_id: str, cooldown_until: float, error: Optional[str] = None) -> None:
    """Persist the active compression-failure cooldown (``_RECORD_COOLDOWN_SQL``).
    A store failure raises: the compressor keeps a local cooldown only when it learns the row was not written."""
    if session_id:
        holder._write_sql(_RECORD_COOLDOWN_SQL, (cooldown_until, cooldown_until, error, session_id))


def clear_compression_failure_cooldown(holder: StoreHolder, session_id: str) -> None:
    """Clear any persisted compression-failure cooldown for a session. A store failure raises."""
    if session_id:
        holder._write_sql(_SET_COOLDOWN_SQL, (None, None, session_id))


def get_compression_failure_cooldown_row(holder: StoreHolder, session_id: str) -> _Row:
    """Exact stored cooldown columns, no expiry filtering, so compression cancellation
    can roll back an expired, partially-null, or absent row exactly."""
    row = holder._read_one(_COOLDOWN_ROW_SQL, (session_id,)) if session_id else None
    return _cooldown_row(False, None, None) if row is None else _cooldown_row(True, row[0], row[1])


def get_compression_failure_cooldown(holder: StoreHolder, session_id: str) -> Optional[_Row]:
    """Return the active (unexpired) compression-failure cooldown, or None."""
    now = time.time()
    row = get_compression_failure_cooldown_row(holder, session_id)
    until = row["cooldown_until"]
    if until is None or until <= now:
        return None
    return {"cooldown_until": until, "remaining_seconds": until - now, "error": row["error"]}


def restore_compression_failure_cooldown_row(holder: StoreHolder, session_id: str, snapshot: _Row) -> None:
    """Restore and verify an exact cooldown-row snapshot. Like record/clear this
    rollback API propagates write failures, and verification failures too: cancellation must not be
    reported mutation-free when compensation failed. The tolerated exception is a
    session row that vanished mid-attempt — before or after the compensating write —
    since its cooldown died with it and there is nothing left to restore (#106271)."""
    if not snapshot.get("session_exists", False):
        if get_compression_failure_cooldown_row(holder, session_id)["session_exists"]:
            raise RuntimeError("cannot restore absent compression cooldown row: session now exists")
        return
    expected = _cooldown_row(True, snapshot.get("cooldown_until"), snapshot.get("error"))
    holder._write_sql(_SET_COOLDOWN_SQL, (snapshot.get("cooldown_until"), snapshot.get("error"), session_id))
    actual = get_compression_failure_cooldown_row(holder, session_id)
    if not actual["session_exists"]:
        logger.warning("compression cooldown rollback session missing: %s", session_id)
    elif actual != expected:
        raise RuntimeError(
            f"compression cooldown rollback verification failed: expected={expected!r}, actual={actual!r}")


# --- durable counters -----------------------------------------------------------------------------


def _read_session_number(holder: StoreHolder, session_id: str, *, column: str, cast: type = int) -> Any:
    """Read one numeric ``sessions`` column clamped at zero; a missing session,
    NULL, or unparsable value also reads as zero, and so does an infinite one on an integer column
    (SQLite keeps ``1e999`` as ``Inf``), which ``int()`` refuses with ``OverflowError``."""
    zero = cast(0)
    row = holder._read_one(f"SELECT {column} FROM sessions WHERE id = ?", (session_id,)) if session_id else None
    try:
        return zero if row is None else max(zero, cast(row[0] or zero))
    except (TypeError, ValueError, OverflowError):
        return zero


def _write_session_column(holder: StoreHolder, session_id: str, value: Any, *, column: str) -> None:
    if session_id:
        holder._write_sql(f"UPDATE sessions SET {column} = ? WHERE id = ?", (value, session_id))


def _write_count(holder: StoreHolder, session_id: str, count: int, *, column: str) -> None:
    _write_session_column(holder, session_id, max(0, int(count)), column=column)


# The durable half of the built-in compressor's guards: the gateway rebuilds the compressor on every turn / cache
# eviction, and a fresh one bound to a resumed session inherits them.
# Deterministic-fallback summaries in a row:
get_compression_fallback_streak = partial(_read_session_number, column="compression_fallback_streak")
set_compression_fallback_streak = partial(_write_count, column="compression_fallback_streak")
# Ineffective-compaction strikes (anti-thrash):
get_compression_ineffective_count = partial(_read_session_number, column="compression_ineffective_count")
set_compression_ineffective_count = partial(_write_count, column="compression_ineffective_count")
# Sustained-overload aborts in a row (#123167):
get_compression_overload_streak = partial(_read_session_number, column="compression_overload_streak")
set_compression_overload_streak = partial(_write_count, column="compression_overload_streak")
# Committed compactions (#146153):
set_compression_count = partial(_write_count, column="compression_count")
# When a tripped anti-thrash guard earns its probe (epoch; ``0.0`` = not armed). A process-local deadline would
# restart the wait on each rebuild (#100185):
get_compression_recovery_deadline = partial(_read_session_number, column="compression_recovery_deadline", cast=float)


def get_compression_count(holder: StoreHolder, session_id: str) -> int:
    """Committed compactions. A read-only store its gateway has not reconciled yet lacks the column
    (``READER_OPTIONAL_COLUMNS``) and reads 0."""
    if session_id and "compression_count" in absent_optional_columns(holder, "sessions"):
        return 0
    return _read_session_number(holder, session_id, column="compression_count")


def set_compression_recovery_deadline(holder: StoreHolder, session_id: str, deadline: Optional[float]) -> None:
    """Persist the anti-thrash recovery deadline; ``0`` / ``None`` disarms it."""
    try:
        normalized = max(0.0, float(deadline or 0.0))
    except (TypeError, ValueError):
        normalized = 0.0
    _write_session_column(holder, session_id, normalized or None, column="compression_recovery_deadline")


def increment_compression_overload_streak(holder: StoreHolder, session_id: str) -> Optional[int]:
    """Atomically bump the overload streak and return the new value (None when no row).
    One UPDATE ... RETURNING, so concurrent agents on one session cannot lose a strike."""
    def _do(conn):
        row = conn.execute(
            "UPDATE sessions SET compression_overload_streak = compression_overload_streak + 1"
            " WHERE id = ? RETURNING compression_overload_streak", (session_id,)).fetchone()
        return None if row is None else int(row[0])
    return holder._execute_write(_do) if session_id else None
