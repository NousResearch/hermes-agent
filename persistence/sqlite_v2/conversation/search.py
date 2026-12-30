"""The sqlite-v2 ``search`` repository, ``SessionSearch``: message search over the projections.db postings and the
recovery of that index.

Search answers from what the feeder indexed: it never feeds and never reads the feeder's backlog, so a row
committed since the last feeder pass is found once the job runner's next pass indexes it. :meth:`feed_now` runs that
pass on demand (the job runner's entry point, and the seam the contract suites call after seeding a row). The reads
are ``projections.search_query``'s; the feeder, merge and rebuild ``projections.search_feeder``'s; the postings purge
``projections.search_purge``'s.

Index recovery: ``projections.db`` is rebuildable from ``state.db`` alone. ``rebuild_search_index`` refeeds both
indexes under the projections job lease; ``retry_deferred_search_recovery`` finishes a rebuild ``projection_state``
marks deferred; ``search_index_rebuild_status`` reports that deferred rebuild's stored progress (``deferred_total``,
``deferred_indexed``), never the feeder's lag.
"""

from __future__ import annotations

import logging
from typing import Collection, Optional, Sequence

from persistence import MessageId, SessionId
from persistence.conversation.search import (
    SearchContext, SearchHit, SearchIndexRebuildStatus, SearchSort, SenderScope,
)

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ..projections import search_feeder, search_query

__all__ = ["SQLiteV2SessionSearch"]

logger = logging.getLogger("hermes_state")

_ORDER = {SearchSort.RELEVANCE: "relevance", SearchSort.NEWEST: "newest", SearchSort.OLDEST: "oldest"}

_REBUILD_STATUS = sql_registry.declare(
    "search.rebuild_status", "user read",
    "SELECT deferred_total, deferred_indexed FROM pj.projection_state WHERE singleton = 1",
)


def _hit(hit: search_query.Hit, fields: Optional[tuple[str, ...]]) -> SearchHit:
    """``hit`` as the contract's hit, the fields ``fields`` does not name left unset."""
    doc = hit.doc
    wanted = set(fields) if fields is not None else None

    def named(field: str) -> bool:
        return wanted is None or field in wanted

    return SearchHit(
        message_id=MessageId(hit.id) if named("id") else None,
        session_id=SessionId(doc.session_id) if doc and named("session_id") else None,
        role=doc.cells.get("role") if doc and named("role") else None,
        snippet=hit.snippet if named("snippet") else None,
        timestamp=(hit.ts if hit.ts is not None else doc.created_at) if doc and named("timestamp") else None,
        tool_name=doc.tool_name if doc and named("tool_name") else None,
        source=doc.source if doc and named("source") else None,
        model=doc.model if doc and named("model") else None,
        session_started=doc.session_started if doc and named("session_started") else None,
        context=tuple(SearchContext(role, text) for role, text in hit.context) if named("context") else (),
    )


class SQLiteV2SessionSearch:
    """Message search and index recovery over the bound profile's store."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    def feed_now(self) -> int:
        """Index every committed entry the feeder has not reached (the job runner's pass, run now); returns the entry
        ids covered. A read-only store indexes nothing."""
        holder = self._store.holder()
        if holder.read_only:
            return 0
        with translated():
            return search_feeder.feed_now(holder)

    def rebuild_search_index(self) -> int:
        holder = self._store.holder()
        if holder.read_only:
            return 0
        with translated():
            return search_feeder.rebuild(holder)

    def retry_deferred_search_recovery(self) -> bool:
        try:
            holder = self._store.holder()
            return not holder.read_only and search_feeder.retry_deferred(holder)
        except Exception:  # health: allow BLE001 -- the protocol's recovery attempt never raises
            logger.warning("sqlite-v2 deferred search recovery could not run", exc_info=True)
            return False

    def search_messages(self, query: str, *, source_filter: Optional[Sequence[str]] = None,
                        exclude_sources: Optional[Sequence[str]] = None, role_filter: Optional[Sequence[str]] = None,
                        limit: int = 20, offset: int = 0, sort: SearchSort = SearchSort.RELEVANCE,
                        include_inactive: bool = False, fields: Optional[Collection[str]] = None,
                        after_ts: Optional[int] = None, before_ts: Optional[int] = None,
                        session_ids: Optional[Sequence[str]] = None,
                        compacted_in_session: str | Sequence[str] | None = None,
                        sender_scope: Optional[SenderScope] = None) -> tuple[SearchHit, ...]:
        if compacted_in_session is not None and not isinstance(compacted_in_session, str):
            # A sequence of sessions: each one's own page, joined in the given order (main 3a618461dd2).
            return tuple(hit for sid in compacted_in_session for hit in self.search_messages(
                query, source_filter=source_filter, exclude_sources=exclude_sources, role_filter=role_filter,
                limit=limit, offset=offset, sort=sort, include_inactive=include_inactive, fields=fields,
                after_ts=after_ts, before_ts=before_ts, session_ids=session_ids, compacted_in_session=sid,
                sender_scope=sender_scope))
        projection = search_query.result_fields(fields)
        if not query or not query.strip():
            return ()
        if sender_scope is not None and not sender_scope.user_id:
            return ()                                    # a blank sender admits no session
        filters = search_query.Filters(
            include_inactive=include_inactive, source_filter=source_filter, exclude_sources=exclude_sources,
            role_filter=role_filter, after_ts=after_ts, before_ts=before_ts, session_ids=session_ids,
            compacted_in_session=compacted_in_session, sender_scope=sender_scope, limit=limit, offset=offset)
        holder = self._store.holder()
        with translated():
            with holder.read(snapshot=True) as conn:
                hits = search_query.search(conn, query, order=_ORDER[sort], filters=filters, fields=projection)
        return tuple(_hit(hit, projection) for hit in hits)

    def any_term_query(self, query: str) -> Optional[str]:
        return search_query.or_relaxed_query(search_query.sanitize(query or ""))

    def search_index_rebuild_status(self) -> Optional[SearchIndexRebuildStatus]:
        holder = self._store.holder()
        with translated():
            with holder.read() as conn:
                row = conn.execute(_REBUILD_STATUS).fetchone()
        total, indexed = (row[0], row[1]) if row else (None, None)
        if total is None or int(total) <= 0:
            return None
        return SearchIndexRebuildStatus(total=int(total), indexed=int(indexed or 0))


register_repository("search", SQLiteV2SessionSearch, {"full_text_search": True, "substring_search": True})
