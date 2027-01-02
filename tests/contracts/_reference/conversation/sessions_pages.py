"""Keyset pages and listing changes of the in-memory session reference. The journal is derived by comparing each row's
projection with the one seen at the previous read."""

from __future__ import annotations

import dataclasses
import hashlib
import uuid
from typing import Any, Mapping, Optional

from persistence import SessionId
from persistence.conversation.sessions import (
    NO_RECENCY, SESSION_CHANGES_MAX_SPAN, SessionChangeMark, SessionListChanges, SessionListKey, SessionListPage,
    SessionOrder, SessionQuery, check_paged_query, parse_model_config,
)
from persistence.core.conventions import stored_instant
from persistence.housekeeping.maintenance import SESSION_PROJECTION_FIELDS

from .sessions_delete import _continued_parent
from .sessions_listing import SessionListingMixin

_MARKERS = ("_branched_from", "_delegate_from", "_reset_from", "_chat_adopted", "_voice_chat", "_fork_after_row_id")

_IDENTITY = ("created_source", "user_id", "chat_id", "chat_type", "thread_id", "transport_profile")


def _digest(*parts: Any) -> str:
    return hashlib.blake2b(repr(parts).encode(), digest_size=9).hexdigest()


def _config(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return parse_model_config(row["model_config"])


class SessionPagesMixin(SessionListingMixin):
    _owned_columns: Any

    def _list_key(self, scope, table, row, query: SessionQuery) -> SessionListKey:
        started = stored_instant(row["started_at"])
        start = NO_RECENCY if started is None else started.timestamp()
        if query.order is not SessionOrder.LAST_ACTIVE:
            return SessionListKey(start, start, row["session_id"])
        active = self._effective_last_active(scope, table, row)
        return SessionListKey(NO_RECENCY if active is None else active, start, row["session_id"])

    def _page_rows(self, scope, table, query: SessionQuery, superseded) -> tuple[dict, dict]:
        hidden_ok = query.include_hidden or query.archived_only
        pin_query = dataclasses.replace(query, include_archived=True, archived_only=False)
        visible = {sid: row for sid, row in table.items() if sid not in superseded and (hidden_ok or not row["hidden"])}
        rows = {sid: row for sid, row in visible.items() if self._matches_filters(scope, table, row, query, True)}
        pins = {sid: row for sid, row in visible.items()
                if query.include_pinned and row["pinned"] and self._matches_filters(scope, table, row, pin_query, True)}
        return rows, pins

    def _keyed(self, scope, table, rows, query):
        return sorted(((self._list_key(scope, table, row, query), sid) for sid, row in rows.items()), reverse=True)

    def _entries(self, scope, table, keyed, heads, compact):
        return (tuple(self._entry(scope, table, table[sid], project=True, compact=compact, heads=heads) for _, sid in keyed),
                tuple(key for key, _ in keyed))

    def list_sessions_page(self, query: SessionQuery, *, limit: Optional[int], after: Optional[SessionListKey] = None,
                           inclusive: bool = False, count: bool = False, compact_rows: bool = False) -> SessionListPage:
        check_paged_query(query)
        if limit is not None and limit < 1:
            raise ValueError(f"list_sessions_page needs limit >= 1, got {limit}")
        scope = self._backend.scope
        table = self._table(scope)
        superseded, heads = self._local_lineage_index(scope, table)
        rows, pins = self._page_rows(scope, table, query, superseded)
        keyed = self._keyed(scope, table, rows, query)
        if after is not None:
            keyed = [(k, sid) for k, sid in keyed if (k <= after if inclusive else k < after) and not (query.include_pinned and rows[sid]["pinned"])]
            pins = {}
        more = limit is not None and len(keyed) > limit
        keyed = keyed[:limit] if more else keyed
        seen = {sid for _, sid in keyed}
        extra = sorted(self._keyed(scope, table, {s: r for s, r in pins.items() if s not in seen}, query),
                       key=lambda item: (item[0].started_at, item[1]), reverse=True)
        return SessionListPage(*self._entries(scope, table, keyed, heads, compact_rows), more,
                               *self._entries(scope, table, extra, heads, compact_rows), len(rows) if count else None)

    def _projection(self, scope, sid, row) -> tuple:
        cells = {**row, **self._owned_columns(scope, sid)}
        config = _config(row)
        turns = min(cells["runtime_generation"], 2) if row["source"] == "oneshot" else 0
        turns = (turns, self._preview(scope, sid), *(row[f] for f in _IDENTITY))
        return (*(cells.get(f) for f in SESSION_PROJECTION_FIELDS[1:]), *(repr(config.get(m)) for m in _MARKERS), turns)

    def _journal(self, scope) -> dict[str, Any]:
        table = self._table(scope)
        journal = self._backend.scope_store(scope).setdefault(
            "session_pages_journal", {"store": uuid.uuid4().hex, "log": [], "seen": {}, "parents": {}})
        now = {sid: self._projection(scope, sid, row) for sid, row in table.items()}
        seen, parents = journal["seen"], journal["parents"]
        for sid in sorted(set(now) | set(seen)):
            if now.get(sid) != seen.get(sid):
                journal["log"].append(sid)
                if sid not in now and parents.get(sid) in now:
                    journal["log"].append(parents[sid])
        journal["seen"] = now
        journal["parents"] = {sid: up for sid, row in table.items() if (up := _continued_parent(table, row))}
        return journal

    @staticmethod
    def _mark(journal, revision: int) -> SessionChangeMark:
        return SessionChangeMark(journal["store"], revision, _digest(revision, journal["log"][revision - 1] if revision else ""))

    def session_change_mark(self) -> Optional[SessionChangeMark]:
        journal = self._journal(self._backend.scope)
        return self._mark(journal, len(journal["log"]))

    def _family(self, table, ids, heads) -> set[str]:
        family = set(ids)
        for lineage in heads.values():
            if family & set(lineage):
                family.update(lineage)
        for sid in list(family):
            while sid in table and (up := _continued_parent(table, table[sid])) and up not in family:
                family.add(up)
                sid = up
        for sid in list(family):
            family.update(self._chain_members(table, sid))
        for sid, row in table.items():
            if (row["parent_session_id"] in family and sid not in family and row["source"] not in ("subagent", "tool")
                    and not any(_config(row).get(m) is not None for m in _MARKERS[:3])):
                family.update(self._chain_members(table, sid))
        return family

    def session_list_changes(self, query: SessionQuery, since: SessionChangeMark, *, limit: int,
                             compact_rows: bool = False) -> Optional[SessionListChanges]:
        check_paged_query(query)
        if limit < 1:
            raise ValueError(f"session_list_changes needs limit >= 1, got {limit}")
        scope = self._backend.scope
        table = self._table(scope)
        journal = self._journal(scope)
        log = journal["log"]
        if (since.store != journal["store"] or not 0 <= since.revision <= len(log)
                or len(log) - since.revision > SESSION_CHANGES_MAX_SPAN or self._mark(journal, since.revision) != since):
            return None

        def quiet(sid):
            return not query.include_subagents and sid in table and _config(table[sid]).get("_delegate_from") is not None

        taken: set[str] = set()
        last = since.revision
        for sid in log[since.revision:]:
            if not quiet(sid) and sid not in taken:
                if len(taken) >= limit:
                    break
                taken.add(sid)
            last += 1
        superseded, heads = self._local_lineage_index(scope, table)
        family = {sid for sid in self._family(table, taken, heads) if not quiet(sid)}
        rows, pins = self._page_rows(scope, table, query, superseded)
        keyed = self._keyed(scope, table, {s: r for s, r in {**rows, **pins}.items() if s in family}, query)
        entries, keys = self._entries(scope, table, keyed, heads, compact_rows)
        shown = {str(s) for e in entries for s in (e.session.session_id, *e.lineage_ids)}
        return SessionListChanges(entries, keys, tuple(SessionId(s) for s in sorted(family - shown)),
                                  self._mark(journal, last), last < len(log))
