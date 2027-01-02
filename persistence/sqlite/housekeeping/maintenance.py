"""``SessionMaintenance`` on SQLite: the prune selection and delete, the ghost and orphan sweeps, the idle archive,
backend heartbeats, the export bound, the session projection digest and the retained-worktree reads, each one
transaction or read through the store holder. The export and import verbs come from ``SessionPortability``.

Post-commit effects of a delete (the delete hook, retired media, transcript files) are not run here: callers run
them over the ids ``prune_sessions`` and ``prune_empty_ghost_sessions`` return."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3

from storage_errors import is_sqlite_lock_error
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from collections.abc import Collection, Mapping, Sequence
from typing import Optional

from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE
from persistence.core.errors import ExportTooLarge
from persistence.core.identity import SessionId
from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL, SESSION_PROJECTION_FIELDS,
    STALE_OPEN_EMPTY_MIN_AGE, STALE_OPEN_EMPTY_SOURCES,
    PruneCandidate, PruneCriteria, PruneReclaimEstimate, PruneResult, SessionChangeWindow, SessionFingerprint, TreeServeFacts,
    session_fingerprints,
)

from .._backend import SQLiteStore, register_repository, translated
from .._schema_ddl import SESSIONS_LIST_REVISION_KEY, SESSIONS_LIST_REVISION_TRIGGERS
from ..conversation._store.core import _delete_unreferenced_system_prompts
from ..conversation._store.retirement import _local_conversations, retire_prunable
from ..conversation._store.sessions import _cwd_prefix_clause, _set_lineage_column_in_transaction
from ..conversation._store.sql_common import _CONTINUATION_EDGE_SQL, _DELEGATE_CHILD_SQL, _not_pinned_sql
from ..conversation._store.write_guards import _guarded_ids, _write_guards_reject
from ..gateway._routes import _sql_session_last_active
from ._portability import SessionPortability
from ._retirement import prune_retired_tombstones
from ._settled_results import compact_settled_results, settled_results_due

__all__ = ["SQLiteSessionMaintenance"]

# The prune and archive selection SQL.
_LAST_ACTIVE_SQL = _sql_session_last_active("s")
_TOKENS_SQL = "(COALESCE(s.input_tokens, 0) + COALESCE(s.output_tokens, 0))"

# Ids per ``IN (?,...)`` list: SQLite caps bound parameters at SQLITE_MAX_VARIABLE_NUMBER (999 on builds
# < 3.32, 32766 after), and a bulk prune of a cron-heavy store binds tens of thousands of ids.
_SQL_IN_CHUNK = 900


# Sessions deleted per write transaction during bulk prunes: keeps each writer-mutex hold brief
# (tens of milliseconds instead of minutes on multi-GB stores) so turn-lease refreshes, heartbeats,
# and live session turns interleave without hitting SQLITE_BUSY / WriterMutexTimeout.
logger = logging.getLogger("hermes_state")
_PRUNE_TX_BATCH = 200


def _group_lineage_batches(
    session_ids: list[str],
    conversations: dict[str, tuple[str, ...]],
    parents: Optional[Mapping[str, Optional[str]]] = None,
    batch_size: Optional[int] = None,
) -> list[list[str]]:
    """Pack *session_ids* into write-transaction batches of up to *batch_size* without splitting
    any local reset/compression conversation or ``parent_session_id`` compression chain across two
    transactions. A single lineage larger than *batch_size* stays together in one batch."""
    limit = _PRUNE_TX_BATCH if batch_size is None else batch_size
    candidate_set = set(session_ids)
    uf: dict[str, str] = {sid: sid for sid in session_ids}

    def find(x: str) -> str:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[rb] = ra

    seen_conversations: set[int] = set()
    for sid in session_ids:
        whole = conversations.get(sid)
        if whole is not None and id(whole) not in seen_conversations:
            seen_conversations.add(id(whole))
            present = [member for member in whole if member in candidate_set]
            for member in present[1:]:
                union(present[0], member)
        if parents:
            parent_id = parents.get(sid)
            if parent_id and parent_id in candidate_set:
                union(sid, parent_id)

    groups: dict[str, list[str]] = {}
    for sid in session_ids:
        groups.setdefault(find(sid), []).append(sid)

    batches: list[list[str]] = []
    current: list[str] = []
    for unit in groups.values():
        if current and len(current) + len(unit) > limit:
            batches.append(current)
            current = []
        current.extend(unit)
    if current:
        batches.append(current)
    return batches


def _continuation_parents(conn, candidate_ids: list[str]) -> dict[str, str]:
    """Map candidate child id -> parent id ONLY along compression continuation edges
    (``_CONTINUATION_EDGE_SQL``), so independent subagent/branch trees never collapse into one batch."""
    if not candidate_ids:
        return {}
    edges: dict[str, str] = {}
    for chunk in _id_chunks(candidate_ids):
        rows = conn.execute(
            f"SELECT c.id, p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id "
            f"WHERE c.id IN ({_placeholders(chunk)}) AND {_CONTINUATION_EDGE_SQL}",
            chunk,
        ).fetchall()
        for child_id, parent_id in rows:
            edges[child_id] = parent_id
    return edges


def _drop_parents_with_surviving_continuations(conn, candidate_ids: list[str]) -> list[str]:
    """Exclude any session in *candidate_ids* that has a compression continuation child outside
    *candidate_ids* (or an ancestor of one) in a single recursive CTE. Prevents severing a
    compression lineage if a continuation was imported after discovery, excluded by write
    guards/busy ledger, or survived a ghost sweep while its empty root qualified."""
    if not candidate_ids:
        return []
    payload = json.dumps(list(candidate_ids))
    kept = {
        row[0]
        for row in conn.execute(
            "WITH RECURSIVE cand(id) AS (SELECT value FROM json_each(?1)), "
            "kept(id) AS ("
            "  SELECT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id "
            f" WHERE p.id IN (SELECT id FROM cand) AND {_CONTINUATION_EDGE_SQL} "
            "  AND c.id NOT IN (SELECT id FROM cand) "
            "  UNION "
            "  SELECT p.id FROM kept k JOIN sessions c ON c.id = k.id "
            "  JOIN sessions p ON p.id = c.parent_session_id "
            f" WHERE p.id IN (SELECT id FROM cand) AND {_CONTINUATION_EDGE_SQL}"
            ") SELECT id FROM kept",
            (payload,),
        ).fetchall()
    }
    if not kept:
        return list(candidate_ids)
    return [sid for sid in candidate_ids if sid not in kept]


def _select_matching_ids(conn, batch: list[str], sql_template: str, extra_params: tuple = ()) -> list[str]:
    """Run a chunked ``IN (...)`` re-verification query so lineages larger than SQLite's variable
    limit never abort a sweep."""
    matched: list[str] = []
    for chunk in _id_chunks(batch):
        rows = conn.execute(sql_template.format(ph=_placeholders(chunk)), (*chunk, *extra_params)).fetchall()
        matched.extend(row[0] for row in rows)
    return matched


@contextmanager
def _prune_progress(removed_ids: list[str]):
    """Record progress on the translated exception, not its SQLite cause."""
    try:
        yield
    except BaseException as exc:
        if removed_ids:
            exc.__dict__["committed_ids"] = tuple(SessionId(sid) for sid in removed_ids)
        raise


_GHOST_PREDICATE = (
    "source = 'tui' AND title IS NULL AND ended_at IS NOT NULL AND started_at < ? "
    f"AND {_not_pinned_sql('sessions')} "
    "AND NOT EXISTS (SELECT 1 FROM messages WHERE messages.session_id = sessions.id)"
)


def _id_chunks(ids, size: int = _SQL_IN_CHUNK):
    """Yield *ids* (any iterable) as lists of at most *size* elements."""
    ids = list(ids)
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def _placeholders(items) -> str:
    """``?,?,?`` for one bound parameter per element of *items* (a sequence or an int count)."""
    return ",".join("?" for _ in range(items if isinstance(items, int) else len(items)))


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards (``%``, ``_``) so derived text matches literally; pair with ``ESCAPE '\\'``."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _like(value: str) -> str:
    return f"%{_escape_like(value.lower())}%"


def _cwd_prefix_filter(value: str) -> tuple[list[str], list]:
    clause, params = _cwd_prefix_clause(value)
    return [clause], list(params)


def _one(clause: str, conv=None):
    return lambda v: ([clause], [conv(v) if conv else v])


# Prune/archive filters in evaluation order: (kwarg, applies-when, builder -> (clauses, params)).
# ``applies-when``: "notnone" (numeric/time bounds; 0 is a real bound) or "truthy" ("" = unset).
_PRUNE_FILTERS = (
    # Orphan-swept rows age from the sweep, not old activity, or the next prune deletes them before recovery.
    ("last_active_before", "notnone", lambda v: (
        [_LAST_ACTIVE_SQL + " < ?",
         "(COALESCE(s.end_reason, '') != 'startup_orphan_reap' OR s.ended_at < ?)"],
        [v, v])),
    ("last_active_after", "notnone", _one(_LAST_ACTIVE_SQL + " >= ?")),
    ("started_before", "notnone", _one("s.started_at < ?")),
    ("started_after", "notnone", _one("s.started_at >= ?")),
    ("source", "truthy", _one("s.source = ?")),
    ("title_like", "truthy", _one("LOWER(COALESCE(s.title, '')) LIKE ? ESCAPE '\\'", _like)),
    ("end_reason", "truthy", _one("s.end_reason = ?")),
    ("cwd_prefix", "truthy", _cwd_prefix_filter),
    ("min_messages", "notnone", _one("s.message_count >= ?")),
    ("max_messages", "notnone", _one("s.message_count <= ?")),
    ("model_like", "truthy", _one("LOWER(COALESCE(s.model, '')) LIKE ? ESCAPE '\\'", _like)),
    ("provider", "truthy", _one("LOWER(COALESCE(s.billing_provider, '')) = ?", str.lower)),
    ("user_id", "truthy", _one("s.user_id = ?")),
    ("chat_id", "truthy", _one("s.chat_id = ?")),
    ("chat_type", "truthy", _one("s.chat_type = ?")),
    ("branch_like", "truthy", _one("LOWER(COALESCE(s.git_branch, '')) LIKE ? ESCAPE '\\'", _like)),
    ("min_tokens", "notnone", _one(_TOKENS_SQL + " >= ?")),
    ("max_tokens", "notnone", _one(_TOKENS_SQL + " <= ?")),
    ("min_tool_calls", "notnone", _one("COALESCE(s.tool_call_count, 0) >= ?")),
    ("max_tool_calls", "notnone", _one("COALESCE(s.tool_call_count, 0) <= ?")),
)



def _continued_ancestors_sql(candidates_where: str) -> str:
    """Compression ancestors of every row *candidates_where* (alias ``s``) does not select."""
    return ("WITH RECURSIVE kept(id) AS ("
            " SELECT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id"
            f" WHERE {_CONTINUATION_EDGE_SQL}"
            f" AND NOT EXISTS (SELECT 1 FROM sessions s WHERE s.id = c.id AND {candidates_where})"
            " UNION"
            " SELECT p.id FROM kept k JOIN sessions c ON c.id = k.id JOIN sessions p ON p.id = c.parent_session_id"
            f" WHERE {_CONTINUATION_EDGE_SQL}"
            ") SELECT id FROM kept")


def _kept_chats_subagents_sql(selected_where: str) -> str:
    """Subagent rows, at any depth, of every row *selected_where* (alias ``s``) does not select."""
    subagent = _DELEGATE_CHILD_SQL.format(a="c")
    return ("WITH RECURSIVE linked(id) AS ("
            " SELECT c.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id"
            f" WHERE {subagent} AND NOT EXISTS (SELECT 1 FROM sessions s WHERE s.id = p.id AND {selected_where})"
            " UNION"
            f" SELECT c.id FROM linked l JOIN sessions c ON c.parent_session_id = l.id WHERE {subagent}"
            ") SELECT id FROM linked")


_PRUNE_FILTER_NAMES = frozenset(name for name, _, _ in _PRUNE_FILTERS) | {"archived", "include_pinned", "lineage_tips_only"}


def _prune_filter_where(*, archived: Optional[bool] = None, include_pinned: bool = False,
                        lineage_tips_only: bool = False, include_open: bool = False,
                        **filters) -> tuple[str, list]:
    """Shared WHERE clause for bulk prune/archive selection (alias ``s``): ``_PRUNE_FILTERS``
    AND together, only ended sessions are ever candidates, ``archived`` is tri-state
    (None = both), ``*_like`` are case-insensitive substrings, the rest exact.
    ``lineage_tips_only`` (bulk archive) drops compression ancestors: they are archived with
    their tip, never on their own age, and the canonical Bot Chat (the idle sweep's exemption).
    ``include_open`` lifts the ended guard for reversible archive only, never for prune/delete."""
    unknown = set(filters) - _PRUNE_FILTER_NAMES
    if unknown:
        raise TypeError("SessionMaintenanceMixin._prune_filter_where() got an unexpected "
                        f"keyword argument {min(unknown)!r}")
    clauses = [] if include_open else ["s.ended_at IS NOT NULL"]
    if lineage_tips_only:
        clauses.append("COALESCE(s.end_reason, '') <> 'compression'")
        # Bulk archive is housekeeping, like the idle sweep: it never retires the canonical Bot Chat (archiving
        # releases its name). Only a per-chat Archive may. Matched by title alone: compression moves the title
        # onto a visible continuation tip.
        clauses.append("COALESCE(s.title, '') <> 'Bot Chat'")
    params: list = []
    for name, applies, build in _PRUNE_FILTERS:
        value = filters.get(name)
        if (value is not None) if applies == "notnone" else bool(value):
            new_clauses, new_params = build(value)
            clauses.extend(new_clauses)
            params.extend(new_params)
    if isinstance(archived, bool):
        clauses.append(f"s.archived = {int(archived)}")
    # Pinned is a durable "keep" flag: bulk prune/delete/archive exclude pinned rows unless opted in.
    if not include_pinned:
        clauses.append(_not_pinned_sql())
    return " AND ".join(clauses), params


def _prune_where(older_than_days, source, filters, *, whole_lineages: bool = False,
                 keep_linked_subagents: bool = False) -> tuple[str, list]:
    """Translate the legacy age window into the shared activity filter, then build WHERE.
    ``whole_lineages`` (prune) keeps a compression ancestor while any continuation after it
    is unmatched; ``keep_linked_subagents`` (automatic prune) also keeps the subagents of a chat that stays."""
    if (older_than_days is not None and filters.get("last_active_before") is None
            and filters.get("started_before") is None):
        if older_than_days < 0:
            raise ValueError(
                f"older_than_days must be >= 0, got {older_than_days!r}: a negative "
                "retention builds a future cutoff that matches every ended session.")
        filters["last_active_before"] = time.time() - (older_than_days * 86400)
    where, params = _prune_filter_where(source=source, **filters)
    if not whole_lineages:
        return where, params
    # A compressed-away segment ages with its conversation, not on its own: while any later
    # segment stays, deleting it would cut the start off a chat that is still in use.
    where, params = f"{where} AND s.id NOT IN ({_continued_ancestors_sql(where)})", [*params, *params]
    if keep_linked_subagents:
        # A subagent's clock stops when it finishes, so on its own age it would go while the chat that links it stays.
        where, params = f"{where} AND s.id NOT IN ({_kept_chats_subagents_sql(where)})", [*params, *params]
    return where, params


def _row_bytes_sql(holder) -> str:
    """Stored size of one ``messages`` row: the byte length of every text/blob column (read from
    the live schema, so a column added later is counted without touching this)."""
    cols = [r[1] for r in holder._read_all("PRAGMA table_info(messages)", [])
            if str(r[2]).upper() in {"TEXT", "BLOB", ""}]
    return " + ".join(f'COALESCE(LENGTH(CAST(m."{c}" AS BLOB)), 0)' for c in cols) or "0"


# The worktree reads wait at most this long on a busy store (less than the store's default read wait).
_WORKTREE_READ_BUSY_S = 2.0


def _inside_tree(worktree_path: str):
    """``inside(path) -> 0/1``: *path* is the tree or under it (native path identity: Windows is
    case-insensitive, either separator; the tree's own spelling and its resolved one)."""
    def key(value) -> str:
        return os.path.normcase(str(value)).replace("\\", "/").rstrip("/")

    roots = {key(Path(worktree_path)), key(Path(worktree_path).resolve())}

    def inside(cwd) -> int:
        return int(bool(cwd) and any(key(cwd) == r or key(cwd).startswith(r + "/") for r in roots))
    return inside


# Whether the tree still serves a session: the gateway's own records that it will still act in a session after its
# last viewer quits (an active /loop, /heartbeat or /goal row, status ``active`` when the field is absent) and a row
# no viewer close ended.
_SERVED_TREE_SQL = (
    "SELECT 1 FROM sessions s WHERE hermes_inside_tree(s.cwd) AND (s.ended_at IS NULL OR EXISTS ("
    "SELECT 1 FROM state_meta m WHERE m.key IN ('loop:'||s.id, 'heartbeat:'||s.id, 'goal:'||s.id) "
    "AND (json_valid(m.value)=0 OR COALESCE(json_extract(m.value,'$.status'),'active')='active'))) LIMIT 1")


class SQLiteSessionMaintenance(SessionPortability):
    """Maintenance verbs on the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    # ── prune and sweeps ──────────────────────────────────────────────────

    def prune_sessions(self, older_than_days: Optional[float] = 90, source: Optional[str] = None, *,
                       criteria: PruneCriteria = PruneCriteria(), exclude_active_write_guards: bool = False,
                       keep_linked_subagents: bool = False, media_root: str) -> PruneResult:
        filters = asdict(criteria)
        if filters.get("include_open"):
            # Deletion is not reversible, so the ended-session guard is structural here: the
            # archive-only escape hatch must never reach the delete path.
            raise ValueError("prune_sessions() never deletes open sessions: include_open is archive-only")
        where, where_params = _prune_where(older_than_days, source, filters, whole_lineages=True,
                                           keep_linked_subagents=keep_linked_subagents)
        removed_ids: list[str] = []
        incomplete = False
        with _prune_progress(removed_ids):
            with translated():
                holder = self._store.holder()
                # Phase 1: scan candidates and lineage map on a pooled read connection (no writer mutex).
                with holder._read_ctx() as rconn:
                    rows = rconn.execute(f"SELECT s.id FROM sessions s WHERE {where}", where_params).fetchall()
                    candidate_ids = sorted({row["id"] for row in rows})
                    parents = _continuation_parents(rconn, candidate_ids)
                    conversations = _local_conversations(rconn)[0] if candidate_ids else {}
                batches = _group_lineage_batches(candidate_ids, conversations, parents=parents)
                # Phase 2: commit each batch in its own short write transaction so concurrent writers
                # (turn-lease refreshes, heartbeats, active turns) interleave between batches.
                try:
                    for batch in batches:
                        def _do_batch(conn, _batch=batch):
                            # Re-verify the prune predicate inside the write transaction so a session
                            # pinned, reopened, or updated since the read scan is never deleted.
                            ids = set(_select_matching_ids(
                                conn, _batch,
                                f"SELECT s.id FROM sessions s WHERE s.id IN ({{ph}}) AND ({where})",
                                tuple(where_params),
                            ))
                            if exclude_active_write_guards:
                                ids -= _guarded_ids(holder, conn, ids)
                            if not ids:
                                return []
                            retired = retire_prunable(
                                conn, sorted(ids), media_root=media_root,
                                filter_quiet=_drop_parents_with_surviving_continuations,
                            )
                            if not retired:
                                return []
                            for chunk in _id_chunks(retired):
                                ph = _placeholders(chunk)
                                conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({ph})", chunk)
                                conn.execute(f"DELETE FROM messages WHERE session_id IN ({ph})", chunk)
                                conn.execute(f"DELETE FROM sessions WHERE id IN ({ph})", chunk)
                            return retired
                        removed_ids.extend(holder._execute_write(_do_batch))
                except sqlite3.OperationalError as exc:
                    if not removed_ids or not is_sqlite_lock_error(exc):
                        raise
                    incomplete = True
                    logger.warning("prune_sessions stopped early after %d committed deletes due to lock contention", len(removed_ids))
                # Phase 3: reclaim expired tombstones and any newly unreferenced system prompts.
                def _do_cleanup(conn):
                    prune_retired_tombstones(conn)
                    # A previous pass may have committed its last delete but not this cleanup.
                    _delete_unreferenced_system_prompts(conn)
                try:
                    holder._execute_write(_do_cleanup)
                except sqlite3.OperationalError as exc:
                    if not removed_ids or not is_sqlite_lock_error(exc):
                        raise
                    incomplete = True
                    logger.warning("prune_sessions deferred post-delete cleanup after %d committed deletes", len(removed_ids))
        return PruneResult(count=len(removed_ids), deleted_ids=tuple(SessionId(sid) for sid in removed_ids),
                           incomplete=incomplete)

    def prune_empty_ghost_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        cutoff = time.time() - 86400
        removed_ids: list[str] = []
        with _prune_progress(removed_ids), translated():
            holder = self._store.holder()
            with holder._read_ctx() as rconn:
                candidate_ids = [r[0] for r in rconn.execute(
                    f"SELECT id FROM sessions WHERE {_GHOST_PREDICATE}", (cutoff,)
                ).fetchall()]
                parents = _continuation_parents(rconn, candidate_ids)
                conversations = _local_conversations(rconn)[0] if candidate_ids else {}
            try:
                for batch in _group_lineage_batches(candidate_ids, conversations, parents=parents):
                    def _do_batch(conn, _batch=batch):
                        still_empty = _select_matching_ids(
                            conn, _batch,
                            f"SELECT id FROM sessions WHERE id IN ({{ph}}) AND {_GHOST_PREDICATE}",
                            (cutoff,),
                        )
                        if not still_empty:
                            return []
                        retired = retire_prunable(
                            conn, still_empty, media_root=media_root,
                            filter_quiet=_drop_parents_with_surviving_continuations,
                        )
                        if not retired:
                            return []
                        for chunk in _id_chunks(retired):
                            cph = _placeholders(chunk)
                            conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({cph})", chunk)
                            conn.execute(f"DELETE FROM sessions WHERE id IN ({cph})", chunk)
                        return retired
                    removed_ids.extend(holder._execute_write(_do_batch))
            except sqlite3.OperationalError as exc:
                if not removed_ids or not is_sqlite_lock_error(exc):
                    raise
                logger.warning("prune_empty_ghost_sessions stopped early after %d committed deletes", len(removed_ids))
            if removed_ids:
                try:
                    holder._execute_write(_delete_unreferenced_system_prompts)
                except sqlite3.OperationalError as exc:
                    if not is_sqlite_lock_error(exc):
                        raise
                    logger.warning("prune_empty_ghost_sessions deferred prompt cleanup after %d deletes", len(removed_ids))
        return tuple(SessionId(sid) for sid in removed_ids)

    def prune_stale_open_empty_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        cutoff = time.time() - STALE_OPEN_EMPTY_MIN_AGE.total_seconds()
        srcs = STALE_OPEN_EMPTY_SOURCES
        removed_ids: list[str] = []
        with _prune_progress(removed_ids), translated():
            holder = self._store.holder()
            stale_predicate = (
                f"ended_at IS NULL AND {_not_pinned_sql('sessions')} AND title IS NULL "
                f"AND source IN ({_placeholders(srcs)}) AND started_at < ? "
                f"AND {_sql_session_last_active('sessions')} < ? "
                "AND NOT EXISTS (SELECT 1 FROM messages WHERE messages.session_id = sessions.id)"
            )
            stale_params = (*srcs, cutoff, cutoff)
            with holder._read_ctx() as rconn:
                candidate_ids = [r[0] for r in rconn.execute(
                    f"SELECT id FROM sessions WHERE {stale_predicate}", stale_params
                ).fetchall()]
                parents = _continuation_parents(rconn, candidate_ids)
                conversations = _local_conversations(rconn)[0] if candidate_ids else {}
            try:
                for batch in _group_lineage_batches(candidate_ids, conversations, parents=parents):
                    def _do_batch(conn, _batch=batch):
                        still_stale = _select_matching_ids(
                            conn, _batch,
                            f"SELECT id FROM sessions WHERE id IN ({{ph}}) AND {stale_predicate}",
                            stale_params,
                        )
                        if not still_stale:
                            return []
                        # A live turn lease or compression lock means a process is acting in the row right
                        # now; retire_prunable then skips any row whose ledger holds work (one busy row
                        # cannot abort the sweep) and fences reset/compression conversations whole.
                        ids = [sid for sid in still_stale if not _write_guards_reject(holder, conn, sid)]
                        # Deliberately NO filter_quiet here (unlike prune_sessions, the ghost sweep and
                        # prune_stale_closed_empty_sessions): an OPEN untitled empty root is a dead fire's
                        # residue, and a surviving continuation child is detached, not spared — sparing it
                        # would keep the empty root a permanent candidate this sweep can never reap
                        # (test_stale_open_empty_prune_detaches_a_child pins the detach). The closed-empty
                        # sweep below needs filter_quiet because there the row is END: a surviving
                        # continuation can only mean the conversation is still in use.
                        retired = retire_prunable(conn, ids, media_root=media_root)
                        if not retired:
                            return []
                        for chunk in _id_chunks(retired):
                            cph = _placeholders(chunk)
                            conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({cph})", chunk)
                            conn.execute(f"DELETE FROM sessions WHERE id IN ({cph})", chunk)
                        return retired
                    removed_ids.extend(holder._execute_write(_do_batch))
            except sqlite3.OperationalError as exc:
                if not removed_ids or not is_sqlite_lock_error(exc):
                    raise
                logger.warning("prune_stale_open_empty_sessions stopped early after %d committed deletes", len(removed_ids))
            if removed_ids:
                try:
                    holder._execute_write(_delete_unreferenced_system_prompts)
                except sqlite3.OperationalError as exc:
                    if not is_sqlite_lock_error(exc):
                        raise
                    logger.warning("prune_stale_open_empty_sessions deferred prompt cleanup after %d deletes", len(removed_ids))
        return tuple(SessionId(sid) for sid in removed_ids)

    def prune_stale_closed_empty_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        cutoff = time.time() - STALE_OPEN_EMPTY_MIN_AGE.total_seconds()
        srcs = STALE_OPEN_EMPTY_SOURCES
        removed_ids: list[str] = []
        with _prune_progress(removed_ids), translated():
            holder = self._store.holder()
            stale_predicate = (
                f"s.ended_at IS NOT NULL AND COALESCE(s.archived, 0) = 0 AND {_not_pinned_sql('s')} "
                f"AND s.source IN ({_placeholders(srcs)}) AND s.started_at < ? "
                f"AND {_sql_session_last_active('s')} < ? "
                "AND NOT EXISTS (SELECT 1 FROM messages WHERE messages.session_id = s.id)"
            )
            stale_params = (*srcs, cutoff, cutoff)
            # An ended empty row a subagent created is the finished work of the chat that links it: while
            # that chat stays (at any depth), the row is kept — the same retained-chat exclusion the
            # automatic prune applies (c5c1423785e). The compression-continuation filter alone never
            # protects these children. Applied in the candidate scan and again in each write-time recheck.
            stale_where = f"{stale_predicate} AND s.id NOT IN ({_kept_chats_subagents_sql(stale_predicate)})"
            stale_where_params = (*stale_params, *stale_params)
            with holder._read_ctx() as rconn:
                candidate_ids = [r[0] for r in rconn.execute(
                    f"SELECT s.id FROM sessions s WHERE {stale_where}", stale_where_params
                ).fetchall()]
                parents = _continuation_parents(rconn, candidate_ids)
                conversations = _local_conversations(rconn)[0] if candidate_ids else {}
            try:
                for batch in _group_lineage_batches(candidate_ids, conversations, parents=parents):
                    def _do_batch(conn, _batch=batch):
                        still_stale = _select_matching_ids(
                            conn, _batch,
                            f"SELECT s.id FROM sessions s WHERE s.id IN ({{ph}}) AND ({stale_where})",
                            stale_where_params,
                        )
                        if not still_stale:
                            return []
                        # Same guard family as the open-empty prune: a live turn lease or compression lock
                        # means a process is acting in the row right now, and retire_prunable skips any
                        # row whose ledger holds work (one busy row cannot abort the sweep) and fences
                        # reset/compression conversations whole. A compression lineage whose surviving
                        # continuation outran this sweep is never severed (filter_quiet).
                        # An ended row may have ended BY compression, which the transcript write guard
                        # rejects outright; like prune_sessions, the prune asks the guard with the closed
                        # compression parent allowed, so only a live lease or lock spares a row.
                        guarded = _guarded_ids(holder, conn, still_stale)
                        ids = [sid for sid in still_stale if sid not in guarded]
                        retired = retire_prunable(
                            conn, ids, media_root=media_root,
                            filter_quiet=_drop_parents_with_surviving_continuations,
                        )
                        if not retired:
                            return []
                        for chunk in _id_chunks(retired):
                            cph = _placeholders(chunk)
                            conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({cph})", chunk)
                            conn.execute(f"DELETE FROM sessions WHERE id IN ({cph})", chunk)
                        return retired
                    removed_ids.extend(holder._execute_write(_do_batch))
            except sqlite3.OperationalError as exc:
                if not removed_ids or not is_sqlite_lock_error(exc):
                    raise
                logger.warning("prune_stale_closed_empty_sessions stopped early after %d committed deletes", len(removed_ids))
            if removed_ids:
                try:
                    holder._execute_write(_delete_unreferenced_system_prompts)
                except sqlite3.OperationalError as exc:
                    if not is_sqlite_lock_error(exc):
                        raise
                    logger.warning("prune_stale_closed_empty_sessions deferred prompt cleanup after %d deletes", len(removed_ids))
        return tuple(SessionId(sid) for sid in removed_ids)

    def sweep_orphaned_sessions(
        self, *, max_idle_seconds: float, sources: tuple[str, ...] = ("tui", "desktop", "subagent"),
        exclude_ids: tuple[str, ...] = (), exclude_pinned: bool = False,
        heartbeat_staleness_seconds: Optional[float] = None,
        heartbeat_ownership_grace_seconds: Optional[float] = None, respect_gateway_heartbeats: bool = True,
    ) -> tuple[SessionId, ...]:
        srcs = tuple(s for s in sources if s)
        if max_idle_seconds <= 0 or not srcs:
            return ()
        hb_staleness, hb_grace = heartbeat_staleness_seconds, heartbeat_ownership_grace_seconds
        if not (hb_staleness and hb_staleness > 0):
            hb_staleness = max_idle_seconds * 2
        if not (hb_grace is not None and hb_grace >= 0):
            hb_grace = hb_staleness
        cutoff = (now := time.time()) - max_idle_seconds
        pin_scope = f" AND {_not_pinned_sql('sessions')}" if exclude_pinned else ""
        orphan_predicate = f"started_at < ? AND {_sql_session_last_active('sessions')} < ?"
        heartbeat_params: tuple[float, ...] = ()
        if respect_gateway_heartbeats:
            orphan_predicate += (" AND NOT EXISTS (SELECT 1 FROM gateway_heartbeats h WHERE"
                                 " h.last_heartbeat >= ? AND h.started_at <= sessions.started_at + ?)")
            heartbeat_params = (now - hb_staleness, hb_grace)
        scope_sql = f" AND source IN ({_placeholders(srcs)}){pin_scope} AND {orphan_predicate}"
        scope_params = (*srcs, cutoff, cutoff, *heartbeat_params)
        def _do(conn):
            rows = conn.execute(f"SELECT id FROM sessions WHERE ended_at IS NULL{scope_sql}",
                                scope_params).fetchall()
            excluded = {str(x) for x in exclude_ids if x}
            victims = [sid for sid in (str(row["id"]) for row in rows)
                       if sid not in excluded and not _write_guards_reject(holder, conn, sid)]
            if not victims:
                return []
            # Re-apply every predicate under the write lock.
            conn.execute(
                f"UPDATE sessions SET ended_at = ?, end_reason = 'startup_orphan_reap'"
                f" WHERE id IN ({_placeholders(victims)}) AND ended_at IS NULL{scope_sql}",
                (time.time(), *victims, *scope_params))
            return victims
        with translated():
            holder = self._store.holder()
            return tuple(SessionId(sid) for sid in holder._execute_write(_do) or [])

    def compact_settled_results(self) -> int:
        with translated():
            holder = self._store.holder()
            with holder._read_ctx() as conn:
                if not settled_results_due(conn):
                    return 0
            return holder._execute_write(compact_settled_results)

    # ── selection reads and the idle archive ──────────────────────────────

    def list_prune_candidates(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                              criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = False,
                              ) -> tuple[PruneCandidate, ...]:
        where, params = _prune_where(older_than_days, source, asdict(criteria), whole_lineages=whole_lineages)
        with translated():
            rows = self._store.holder()._read_all(
                f"""SELECT s.id, s.source, s.title, s.model, s.started_at,
                           {_LAST_ACTIVE_SQL} AS last_active,
                           s.ended_at, s.message_count, s.archived
                    FROM sessions s WHERE {where}
                    ORDER BY last_active ASC, s.started_at ASC""", params)
        return tuple(PruneCandidate(
            session_id=SessionId(row["id"]), source=row["source"], title=row["title"], model=row["model"],
            started_at=row["started_at"], last_active=row["last_active"], ended_at=row["ended_at"],
            message_count=row["message_count"], archived=row["archived"]) for row in rows)

    def count_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                            criteria: PruneCriteria = PruneCriteria(), pinned_only: bool = False) -> int:
        filters = asdict(criteria)
        if pinned_only:
            filters["include_pinned"] = True
        where, params = _prune_where(older_than_days, source, filters)
        if pinned_only:
            where += " AND COALESCE(s.pinned, 0) = 1"
        with translated():
            row = self._store.holder()._read_one(f"SELECT COUNT(*) FROM sessions s WHERE {where}", params)
            return int(row[0]) if row is not None else 0

    def count_open_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                                 criteria: PruneCriteria = PruneCriteria()) -> int:
        filters = asdict(criteria)
        if filters.get("include_open"):
            return 0
        where, params = _prune_where(older_than_days, source, filters)
        ended_guard = "s.ended_at IS NOT NULL"
        if not where.startswith(ended_guard):
            raise RuntimeError("prune filter lost its ended-session safety guard")
        open_where = f"s.ended_at IS NULL{where[len(ended_guard):]}"
        with translated():
            row = self._store.holder()._read_one(f"SELECT COUNT(*) FROM sessions s WHERE {open_where}", params)
            return int(row[0]) if row is not None else 0

    def prune_reclaim_estimate(self, older_than_days: Optional[float], source: Optional[str] = None, *,
                               criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = True,
                               keep_linked_subagents: bool = False,
                               measure_total_bytes: bool = True) -> PruneReclaimEstimate:
        where, params = _prune_where(older_than_days, source, asdict(criteria), whole_lineages=whole_lineages,
                                     keep_linked_subagents=keep_linked_subagents)
        prunable_bytes, total_bytes = 0, None
        with translated():
            holder = self._store.holder()
            prunable, total = tuple(holder._read_one(
                f"SELECT (SELECT COUNT(*) FROM sessions s WHERE {where}), (SELECT COUNT(*) FROM sessions)",
                params) or (0, 0))
            if prunable:
                # Weight by stored bytes, not message_count: old messages are far smaller than recent
                # ones, and message_count skips the soft-archived rows a prune also deletes.
                row_bytes = _row_bytes_sql(holder)
                prunable_bytes = (holder._read_one(
                    f"SELECT COALESCE(SUM({row_bytes}), 0) FROM messages m WHERE m.session_id IN "
                    f"(SELECT s.id FROM sessions s WHERE {where})", params) or (0,))[0]
                if measure_total_bytes:
                    total_bytes = (holder._read_one(
                        f"SELECT COALESCE(SUM({row_bytes}), 0) FROM messages m", []) or (0,))[0]
        return PruneReclaimEstimate(prunable=int(prunable), total=int(total), prunable_bytes=int(prunable_bytes),
                                    total_bytes=None if total_bytes is None else int(total_bytes))

    def list_idle_archive_candidates(self, idle_days: float, *, exclude_pinned: bool = True) -> tuple[SessionId, ...]:
        if idle_days is None or idle_days < 0:
            return ()
        cutoff = time.time() - float(idle_days) * 86400.0
        pin_clause = f"AND {_not_pinned_sql()}" if exclude_pinned else ""
        with translated():
            rows = self._store.holder()._read_all(
                f"""
                SELECT s.id FROM sessions s
                WHERE s.archived = 0
                  AND COALESCE(s.end_reason, '') <> 'compression'
                  {pin_clause}
                  AND NOT (COALESCE(s.hidden, 0) <> 0 AND COALESCE(s.title, '') = ?)
                  AND {_LAST_ACTIVE_SQL} < ?
                ORDER BY s.started_at ASC
                """, (CANONICAL_BOT_CHAT_TITLE, cutoff))
        return tuple(SessionId(row[0]) for row in rows)

    def auto_archive_lineage(self, session_id: SessionId) -> bool:
        # A row already archived keeps its provenance, so a deliberately archived ancestor is never relabelled
        # as sweep-owned (SQLite evaluates every SET expression against the pre-update row).
        with translated():
            holder = self._store.holder()
            return bool(holder._execute_write(
                lambda conn: _set_lineage_column_in_transaction(
                    holder, conn, "archived", session_id, 1,
                    extra_set_sql=", auto_archived = CASE WHEN archived = 0 THEN 1 ELSE auto_archived END")
            ))

    # ── backend heartbeats ────────────────────────────────────────────────

    def register_backend_heartbeat(self, *, backend_id: str, pid: int, started_at: float,
                                   last_heartbeat: Optional[float] = None, profile: str = "", host: str = "") -> None:
        if not backend_id:
            return
        ts = time.time() if last_heartbeat is None else float(last_heartbeat)
        with translated():
            self._store.holder()._write_sql(
                "INSERT INTO gateway_heartbeats (backend_id, pid, started_at, last_heartbeat, profile, host)"
                " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(backend_id) DO UPDATE SET pid = excluded.pid,"
                " started_at = excluded.started_at, last_heartbeat = excluded.last_heartbeat,"
                " profile = excluded.profile, host = excluded.host",
                (str(backend_id), int(pid), float(started_at), ts, str(profile), str(host)))

    def clear_backend_heartbeat(self, backend_id: str) -> bool:
        if not backend_id:
            return False
        with translated():
            return self._store.holder()._write_rowcount(
                "DELETE FROM gateway_heartbeats WHERE backend_id = ?", (str(backend_id),)) > 0

    # ── read-only probes ──────────────────────────────────────────────────

    def assert_export_safe(self, session_id: SessionId, max_messages: int) -> int:
        if max_messages < 0:
            raise ValueError("max_messages must be non-negative")
        if max_messages == 0:
            return 0
        with translated():
            row = self._store.holder()._read_one(
                "SELECT COUNT(*) FROM (SELECT 1 FROM messages WHERE session_id = ? LIMIT ?)",
                (session_id, max_messages + 1),
            )
        message_count = int(row[0] if row else 0)
        if message_count > max_messages:
            raise ExportTooLarge(session_id, message_count, max_messages)
        return message_count

    def session_projection_revision(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[int, int]]:
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            own_snapshot = not conn.in_transaction
            if own_snapshot:
                conn.execute("BEGIN")
            try:
                if conn.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='state_meta'"
                ).fetchone() is None:
                    return None
                row = conn.execute(
                    "SELECT COALESCE((SELECT value FROM state_meta WHERE key=?), '0') "
                    "WHERE (SELECT COUNT(*) FROM sqlite_schema WHERE type='trigger' AND tbl_name='sessions' "
                    "AND name IN (?, ?, ?)) = ?",
                    (SESSIONS_LIST_REVISION_KEY, *SESSIONS_LIST_REVISION_TRIGGERS, len(SESSIONS_LIST_REVISION_TRIGGERS)),
                ).fetchone()
                if row is None:
                    return None
                # SQLite backup() changes the destination cookie, even when the copied revision ties.
                # Read it in the same snapshot so a concurrent commit cannot mix generations.
                cookie = conn.execute("PRAGMA main.schema_version").fetchone()[0]
                return int(row[0]), int(cookie)
            finally:
                if own_snapshot and conn.in_transaction:
                    conn.rollback()

    def session_projection_digest(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[tuple[str, ...], bytes]]:
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            available = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            fields = tuple(field for field in SESSION_PROJECTION_FIELDS if field in available)
            if not fields:
                return None
            order = " ORDER BY id" if "id" in available else ""
            rows = conn.execute(f"SELECT {', '.join(fields)} FROM sessions{order}")
            digest = hashlib.blake2b(digest_size=16)
            for row in rows:
                digest.update(repr(tuple(row)).encode("utf-8", "backslashreplace"))
                digest.update(b"\0")
            return fields, digest.digest()

    def session_change_window(self, *, max_rows: int, named_ids: Collection[str] = (), since_revision: Optional[int] = None, max_outside: int, touched_only: bool = False, busy_timeout_s: float = 0.05) -> Optional[SessionChangeWindow]:
        if max_rows < 0 or max_outside < 0:
            raise ValueError("max_rows and max_outside must be non-negative")
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            own_snapshot = not conn.in_transaction
            if own_snapshot:
                conn.execute("BEGIN")
            try:
                available = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
                if "id" not in available:
                    return None
                fields = tuple(col for col in SESSION_PROJECTION_FIELDS if col in available)
                return _change_window(conn, fields, available, named_ids, since_revision, max_rows, max_outside, touched_only)
            finally:
                if own_snapshot and conn.in_transaction:
                    conn.rollback()

    def retained_tree_is_live(self, worktree_path: str, *, pending_only: bool = False) -> bool:
        inside = _inside_tree(worktree_path)
        with translated(), self._store.holder()._read_ctx_with_timeout(_WORKTREE_READ_BUSY_S) as conn:
            conn.create_function("hermes_inside_tree", 1, inside, deterministic=True)
            try:
                row = conn.execute(
                    "SELECT 1 FROM sessions s WHERE hermes_inside_tree(s.cwd) AND ("
                    + ("" if pending_only else "s.message_count>0 OR ")
                    + "EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id=s.id "
                    "AND a.status!='terminal')) LIMIT 1").fetchone()
            finally:
                conn.create_function("hermes_inside_tree", 1, None)
        return row is not None

    def tree_served_sessions(self, worktree_path: str) -> TreeServeFacts:
        with translated(), self._store.holder()._read_ctx_with_timeout(_WORKTREE_READ_BUSY_S) as conn:
            conn.create_function("hermes_inside_tree", 1, _inside_tree(worktree_path), deterministic=True)
            try:
                if conn.execute(_SERVED_TREE_SQL).fetchone():
                    return TreeServeFacts(served=True)
                chats = {row[0] for row in conn.execute(
                    "SELECT chat_id FROM sessions WHERE hermes_inside_tree(cwd) AND chat_id IS NOT NULL")}
            finally:
                conn.create_function("hermes_inside_tree", 1, None)
        return TreeServeFacts(served=False, chat_ids=frozenset(chats))


# Well under SQLite's bound-parameter limit, so any ``max_outside`` reads in whole queries.
_OUTSIDE_IDS_PER_QUERY = 500


def _journal_revision(conn: sqlite3.Connection) -> Optional[int]:
    """The list revision, when the store keeps the change journal and every trigger that bumps and journals it."""
    names = (SESSION_CHANGE_JOURNAL, *SESSIONS_LIST_REVISION_TRIGGERS)
    found = conn.execute(
        f"SELECT COUNT(*) FROM sqlite_schema WHERE name IN ({', '.join('?' * len(names))})", names,
    ).fetchone()[0]
    if found != len(names):  # an older build or an interrupted trigger replacement: bumps may go unjournaled
        return None
    row = conn.execute("SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = ?", (SESSIONS_LIST_REVISION_KEY,)).fetchone()
    return 0 if row is None else int(row[0])


def _journaled_ids(conn: sqlite3.Connection, since: Optional[int], revision: Optional[int]) -> Optional[frozenset[str]]:
    """Rows touched in revisions ``(since, revision]``; None unless every bump in that span is still journaled."""
    if since is None or revision is None or revision < since:
        return None
    rows = conn.execute(
        f"SELECT session_id FROM {SESSION_CHANGE_JOURNAL} WHERE revision > ? AND revision <= ?", (since, revision),
    ).fetchall()
    return frozenset(row[0] for row in rows) if len(rows) == revision - since else None


def _fingerprints_by_id(tuples: sqlite3.Cursor, columns: str, fields: tuple[str, ...], ids: Sequence[str], branch_idx: Optional[int]) -> dict[str, SessionFingerprint]:
    """Fingerprint the ``ids`` rows still present, in whole queries of at most ``_OUTSIDE_IDS_PER_QUERY``."""
    rows: dict[str, SessionFingerprint] = {}
    for start in range(0, len(ids), _OUTSIDE_IDS_PER_QUERY):
        chunk = ids[start:start + _OUTSIDE_IDS_PER_QUERY]
        rows.update(session_fingerprints(tuples.execute(
            f"SELECT {columns} FROM sessions WHERE id IN ({', '.join('?' * len(chunk))})", chunk,
        ), fields, branch_idx=branch_idx))
    return rows


def _change_window(
    conn: sqlite3.Connection, fields: tuple[str, ...], available: set[str], named_ids: Collection[str],
    since_revision: Optional[int], max_rows: int, max_outside: int, touched_only: bool = False,
) -> Optional[SessionChangeWindow]:
    has_branch_col = "model_config" in available
    branch_expr = ", CASE WHEN json_valid(model_config) AND json_extract(model_config, '$._branched_from') IS NOT NULL THEN 1 ELSE 0 END" if has_branch_col else ""
    branch_idx = len(fields) if has_branch_col else None
    columns = ", ".join(fields) + branch_expr
    revision = _journal_revision(conn)
    # Plain tuples for the fingerprinted reads: the pool's Row factory costs a conversion per row.
    tuples = conn.cursor()
    tuples.row_factory = None
    # Index-only existence probe at OFFSET max_rows: does the table outgrow the window?
    overflow = conn.execute("SELECT 1 FROM sessions LIMIT 1 OFFSET ?", (max_rows,)).fetchone() is not None
    if overflow and not {"last_activity_at", "started_at"} <= available:
        return None  # Legacy store without the activity index columns: no stable window to diff.
    touched = _journaled_ids(conn, since_revision, revision) if overflow or touched_only else None
    if touched_only and touched is not None and len(touched) <= max_outside:
        # The journal proves every bump since the caller's revision: only the sessions it names can have changed.
        return SessionChangeWindow(
            _fingerprints_by_id(tuples, columns, fields, sorted(touched), branch_idx), {}, overflow, revision, touched, True)
    if not overflow:
        return SessionChangeWindow(
            session_fingerprints(tuples.execute(f"SELECT {columns} FROM sessions"), fields, branch_idx=branch_idx),
            {}, False, revision,
        )
    # Walks idx_sessions_effective_activity, so only the window's rows are read and hashed.
    rows = session_fingerprints(tuples.execute(
        f"SELECT {columns} FROM sessions ORDER BY COALESCE(last_activity_at, started_at) DESC, started_at DESC LIMIT ?",
        (max_rows,),
    ), fields, branch_idx=branch_idx)
    # A row that left the window is usually just older than newer activity, not deleted; a journaled
    # row outside it is a write the window cannot see.
    missing = sorted({sid for sid in (*named_ids, *(touched or ())) if sid not in rows})
    if len(missing) > max_outside:
        return SessionChangeWindow(rows, None, True, revision, touched)
    outside = _fingerprints_by_id(tuples, columns, fields, missing, branch_idx)
    return SessionChangeWindow(rows, outside, True, revision, touched)

register_repository("maintenance", SQLiteSessionMaintenance)
