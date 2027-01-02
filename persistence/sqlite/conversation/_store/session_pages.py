"""Keyset pages of the session listing and the listing's changes since a journal mark.

A page ranks the same rows by the same key as ``list_sessions_rich`` and cuts them after a key instead of at an
offset. The key ends in the root's id, so equal times have one order and a compression does not move a chat's place
in the tie.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from persistence.conversation.sessions import (
    NO_RECENCY, SESSION_CHANGES_MAX_SPAN, SessionChangeMark, SessionListKey, SessionOrder, SessionQuery,
)
from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL, SESSIONS_LIST_REVISION_KEY, SESSIONS_LIST_REVISION_TRIGGERS,
)
from persistence.sqlite._schema_ddl import _RESET_CHILD_SQL, _sql_json_extract
from persistence.sqlite.conversation._store.local import (
    annotate_local_lineages, exclude_superseded_segments, local_conversation_ids,
)
from persistence.sqlite.conversation._store.portability import (
    _PROMPT_RESOLVED_SQL, _compact_session_cols, _rich_row, _rich_select, hydrate_branch_first_messages,
)
from persistence.sqlite.conversation._store.session_list import project_compression_tips
from persistence.sqlite.conversation._store.sessions import _session_filter_where, session_unread
from persistence.sqlite.conversation._store.sql_common import (
    _SQL_IN_WINDOW, _SUBAGENT_CHILD_CLAUSE, _in_one_read, _sql_last_message_at,
)

Key = tuple[float, float, str]

_IDS = "(SELECT value FROM json_each(?))"
_DELEGATE = _sql_json_extract("{a}.model_config", "$._delegate_from")
_FORK = " OR ".join(f"{_sql_json_extract('{a}.model_config', '$.' + m)} IS NOT NULL"
                    for m in ("_branched_from", "_delegate_from", "_reset_from"))
# The edge ``list_sessions_rich`` walks.
_EDGE = f"""parent.end_reason = 'compression'
    AND {_sql_json_extract('child.model_config', '$._branched_from')} IS NULL
    AND {_DELEGATE.format(a='child')} IS NULL
    AND NOT ({_RESET_CHILD_SQL.format(a='child')})
    AND COALESCE(child.source, '') != 'tool' {_SUBAGENT_CHILD_CLAUSE}"""


def _trusted(expr: str) -> str:
    return f"(CASE WHEN {expr} {_SQL_IN_WINDOW} THEN {expr} ELSE {NO_RECENCY!r} END)"


def _recency(alias: str) -> str:
    """``_sql_session_last_active`` without its nested subqueries, ``NO_RECENCY`` for NULL."""
    newest = f"MAX({_trusted(alias + '.last_activity_at')}, COALESCE({_sql_last_message_at(alias + '.id')}, {NO_RECENCY!r}))"
    return f"COALESCE(NULLIF({newest}, {NO_RECENCY!r}), {_trusted(alias + '.started_at')})"


_STARTED = _trusted("s.started_at")
_CHAIN_RECENCY = f"""(CASE WHEN s.end_reason = 'compression' THEN (
    WITH RECURSIVE ch(id) AS (SELECT s.id UNION SELECT child.id FROM ch JOIN sessions parent ON parent.id = ch.id
        JOIN sessions child ON child.parent_session_id = ch.id WHERE {_EDGE})
    SELECT MAX({_recency('m')}) FROM ch JOIN sessions m ON m.id = ch.id) ELSE {_recency('s')} END)"""

# Every row of the conversations the given ids belong to: up the compression chain, then down every branch of it.
_FAMILY = f"""WITH RECURSIVE up(id) AS (SELECT value FROM json_each(?) UNION
    SELECT parent.id FROM up JOIN sessions child ON child.id = up.id JOIN sessions parent ON parent.id = child.parent_session_id
    WHERE {_EDGE}),
down(id) AS (SELECT id FROM up UNION
    SELECT child.id FROM down JOIN sessions parent ON parent.id = down.id JOIN sessions child ON child.parent_session_id = down.id
    WHERE {_EDGE})
SELECT id FROM down"""
# Children whose listing depends on their parent's end: legacy branch and reset children carry no marker.
_DEPENDENTS = (f"SELECT c.id FROM sessions c WHERE c.parent_session_id IN {_IDS} "
               f"AND NOT ({_FORK.format(a='c')}) AND COALESCE(c.source, '') NOT IN ('subagent', 'tool')")


@dataclass(frozen=True)
class _Scope:
    where: str
    params: tuple
    pins: str
    pin_params: tuple
    heads: dict
    recency: str
    include_pinned: bool
    include_subagents: bool


def _scope(holder, query: SessionQuery) -> _Scope:
    shared: dict[str, Any] = dict(exclude_children=True, sources=list(query.sources or ()), session_key=query.session_key,
                  exclude_sources=list(query.exclude_sources), cwd_prefix=query.cwd_prefix,
                  min_message_count=query.min_message_count, include_subagents=query.include_subagents,
                  local_created_sources=list(query.local_created_sources) if query.local_created_sources else None,
                  workspace_key=query.workspace_key, exclude_oneshot_runs=query.exclude_oneshot_runs)
    where, params = _session_filter_where(**shared, archived_only=query.archived_only,
                                          include_archived=query.include_archived, include_hidden=query.include_hidden)
    heads = exclude_superseded_segments(holder, where, params)
    pins, pin_params = _session_filter_where(**shared, include_archived=True,
                                             include_hidden=query.include_hidden or query.archived_only)
    if heads:
        exclude_superseded_segments(holder, pins, pin_params)
    pins.append("s.pinned = 1")
    return _Scope(" AND ".join(where) or "1", tuple(params), " AND ".join(pins), tuple(pin_params), heads,
                  _CHAIN_RECENCY if query.order is SessionOrder.LAST_ACTIVE else _STARTED,
                  query.include_pinned, query.include_subagents)


def _all(conn, sql: str, params: Iterable[Any] = ()) -> list[tuple]:
    cursor = conn.cursor()
    cursor.row_factory = None
    try:
        return cursor.execute(sql, tuple(params)).fetchall()
    except sqlite3.OperationalError as exc:
        if "created_source" not in str(exc):  # a store from before the column, read without migrating it
            raise
        return cursor.execute(sql.replace(_SUBAGENT_CHILD_CLAUSE, ""), tuple(params)).fetchall()


def _ranked(scope: _Scope, where: str, tail: str, extra: str = "") -> str:
    return (f"SELECT k, st, id{extra} FROM (SELECT {scope.recency} AS k, {_STARTED} AS st, s.id AS id "
            f"FROM sessions s WHERE {where}) {tail}")


_ORDER = "ORDER BY k DESC, st DESC, id DESC"


def _key(row) -> Key:
    return float(row[0]), float(row[1]), str(row[2])


def _hydrate(holder, scope: _Scope, keys: list[Key], compact: bool) -> list[tuple[Key, dict[str, Any]]]:
    if not keys:
        return []
    sql = _rich_select(_compact_session_cols(holder) if compact else "s.*", f"s.id IN {_IDS}",
                       prompt_select=None if compact else f", {_PROMPT_RESOLVED_SQL}")
    found = {row["id"]: row for row in map(_rich_row, holder._read_all(sql, (json.dumps([k[2] for k in keys]),)))}
    kept = [k for k in keys if k[2] in found]
    rows = project_compression_tips(holder, [found[k[2]] for k in kept], compact)
    if scope.heads:
        rows = annotate_local_lineages(rows, scope.heads)
    hydrate_branch_first_messages(holder, rows)
    for row in rows:
        row["unread"] = session_unread(row)
        row.pop("_last_message_at", None)
    return list(zip(kept, rows))


def list_page(holder, query: SessionQuery, limit: Optional[int], after: Optional[SessionListKey], count: bool,
              compact: bool, inclusive: bool = False):
    """``(rows, pins, has_more, total)``, rows and pins as ``(key, row)`` pairs."""
    page, pinned, more, total, last = _ranked_page(holder, query, limit, after, count, compact, inclusive)
    while limit is not None and more and len(page) < limit:
        # Chats deleted since the ranking left gaps, and a page without rows would read as the last: fill it from below.
        rest, _, more, _, last = _ranked_page(holder, query, limit - len(page), last, False, compact)
        page += rest
    return page, pinned, more, total


def _ranked_page(holder, query: SessionQuery, limit: Optional[int], after: Optional[SessionListKey], count: bool,
                 compact: bool, inclusive: bool = False):
    """:func:`list_page` of the rows ranked once, without those deleted meanwhile, and the last ranked key."""
    holder.flush_for_read()
    scope = _scope(holder, query)
    where, cut, params = scope.where, "", list(scope.params)
    if after is not None:
        if scope.include_pinned:
            where += " AND COALESCE(s.pinned, 0) = 0"
        cut = f"WHERE (k, st, id) {'<=' if inclusive else '<'} (?, ?, ?)"
        params += [after.recency, after.started_at, after.root_id]
    bound = -1 if limit is None else limit + 1
    in_pass = count and after is None
    sql = _ranked(scope, where, f"{cut} {_ORDER} LIMIT ?", ", COUNT(*) OVER ()" if in_pass else "")

    def read(conn):
        ranked = _all(conn, sql, [*params, bound])
        total = None
        if in_pass:
            total = ranked[0][3] if ranked else 0
        elif count:
            total = _all(conn, f"SELECT COUNT(*) FROM sessions s WHERE {scope.where}", scope.params)[0][0]
        pins = []
        if scope.include_pinned and after is None:
            pins = _all(conn, _ranked(scope, scope.pins, "ORDER BY st DESC, id DESC"), scope.pin_params)
        return ranked, [_key(p) for p in pins], total

    ranked, pins, total = _in_one_read(holder, read)
    keys = [_key(r) for r in ranked]
    more = limit is not None and len(keys) > limit
    keys = keys[:limit] if more else keys
    seen = {k[2] for k in keys}
    rows = _hydrate(holder, scope, keys + [k for k in pins if k[2] not in seen], compact)
    page, pinned = [r for r in rows if r[0][2] in seen], [r for r in rows if r[0][2] not in seen]
    return page, pinned, more, total, SessionListKey(*keys[-1]) if keys else None


# ── changes ──

_JOURNAL_PARTS = (SESSION_CHANGE_JOURNAL, *SESSIONS_LIST_REVISION_TRIGGERS)
_HEAD_SQL = (
    f"SELECT (SELECT COUNT(*) FROM sqlite_schema WHERE name IN ({','.join('?' * len(_JOURNAL_PARTS))})),"
    " (SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = ?),"
    " (SELECT value FROM state_meta WHERE key = 'store_instance_id'),"
    " (SELECT schema_version FROM pragma_schema_version),"
    " (SELECT version FROM schema_version LIMIT 1)")


def _digest(*parts: Any) -> str:
    return hashlib.blake2b(repr(parts).encode("utf-8", "backslashreplace"), digest_size=9).hexdigest()


def _head(conn, db_path) -> Optional[tuple[str, int]]:
    """``(store generation, revision)``. A restore through SQLite's backup moves the schema cookie; a file swapped
    in by rename has another inode."""
    parts, revision, instance, cookie, version = _all(conn, _HEAD_SQL, (*_JOURNAL_PARTS, SESSIONS_LIST_REVISION_KEY))[0]
    if parts != len(_JOURNAL_PARTS):
        return None
    return _digest(instance, cookie, version, os.stat(db_path).st_ino), int(revision or 0)


def _anchor(conn, revision: int) -> str:
    if revision == 0:
        return _digest(0)
    row = conn.execute(f"SELECT session_id FROM {SESSION_CHANGE_JOURNAL} WHERE revision = ?", (revision,)).fetchone()
    # An older version counted revisions without a journal: its last one is a baseline. Every later one needs its row.
    return _digest("baseline", revision) if row is None else _digest(revision, row[0])


def change_mark(holder) -> Optional[SessionChangeMark]:
    def read(conn):
        head = _head(conn, holder.db_path)
        if head is None:
            return None
        return SessionChangeMark(head[0], head[1], _anchor(conn, head[1]))
    return _in_one_read(holder, read)


def _journal_span(conn, db_path, since: SessionChangeMark):
    head = _head(conn, db_path)
    if head is None or head[0] != since.store or not 0 <= head[1] - since.revision <= SESSION_CHANGES_MAX_SPAN:
        return None
    if _anchor(conn, since.revision) != since.anchor:
        return None
    span = _all(conn, f"SELECT revision, session_id FROM {SESSION_CHANGE_JOURNAL} WHERE revision > ? AND revision <= ? "
                      "ORDER BY revision", (since.revision, head[1]))
    return span if len(span) == head[1] - since.revision else None


def _family(conn, ids: Iterable[str], heads: dict) -> set[str]:
    ids = set(ids)
    if heads:
        for sid in list(ids):
            ids.update(local_conversation_ids(conn, sid))
    family = {r[0] for r in _all(conn, _FAMILY, (json.dumps(sorted(ids)),))}
    dependents = {r[0] for r in _all(conn, _DEPENDENTS, (json.dumps(sorted(family)),))} - family
    if dependents:
        family |= {r[0] for r in _all(conn, _FAMILY, (json.dumps(sorted(dependents)),))}
    return family


def _never_listed(conn, scope: _Scope, ids: set[str]) -> set[str]:
    """Delegate runs, which a listing without subagents never shows."""
    if scope.include_subagents or not ids:
        return set()
    return {r[0] for r in _all(conn, f"SELECT s.id FROM sessions s WHERE s.id IN {_IDS} "
                                     f"AND {_DELEGATE.format(a='s')} IS NOT NULL", (json.dumps(sorted(ids)),))}


def _take(conn, scope: _Scope, span: list[tuple], limit: int) -> tuple[set[str], int]:
    """The ids of the leading part of *span* that touches at most *limit* conversations, and its last revision."""
    quiet = _never_listed(conn, scope, {sid for _, sid in span})
    taken: set[str] = set()
    last = span[-1][0]
    for revision, sid in span:
        if sid not in quiet and sid not in taken:
            if len(taken) >= limit:
                break
            taken.add(sid)
        last = revision
    return taken, last


def list_changes(holder, query: SessionQuery, since: SessionChangeMark, limit: int, compact: bool):
    """``(rows, removed, mark, has_more)`` or None when the journal cannot answer."""
    span = _in_one_read(holder, lambda conn: _journal_span(conn, holder.db_path, since))
    if span is None:
        return None
    if not span:
        return [], [], since, False
    scope = _scope(holder, query)

    def read(conn):
        taken, last = _take(conn, scope, span, limit)
        family = _family(conn, taken, scope.heads) if taken else set()
        family -= _never_listed(conn, scope, family)
        where = f"s.id IN {_IDS} AND (({scope.where})" + (f" OR ({scope.pins}))" if scope.include_pinned else ")")
        params = [json.dumps(sorted(family)), *scope.params, *(scope.pin_params if scope.include_pinned else ())]
        keys = [_key(r) for r in _all(conn, _ranked(scope, where, _ORDER), params)] if family else []
        return family, keys, SessionChangeMark(since.store, last, _anchor(conn, last))

    family, keys, mark = _in_one_read(holder, read)
    holder.flush_for_read()
    rows = _hydrate(holder, scope, keys, compact)
    shown = {sid for _, row in rows for sid in (row["id"], *(row.get("_lineage_ids") or ()))}
    return rows, sorted(family - shown), mark, mark.revision < span[-1][0]
