"""Cursor paging and change reads for the session list routes.

Cursors and tokens are opaque to clients: URL-safe base64 of compact JSON with a checksum. They hold only what the
caller was shown (a listed row's place, counts) and digests. A forged one buys nothing a plain list read does not,
so they are validated, not signed: a signing key would have to outlive restarts.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

from fastapi import HTTPException

from hermes_cli.session_listing import hide_internal_sources, subagent_listing_scope
from hermes_cli.web_server_sessions import _listing_filters
from persistence.conversation.sessions import (
    SessionChangeMark, SessionCountQuery, SessionListChanges, SessionListKey, SessionListPage, SessionOrder, SessionQuery,
)

_MAX_TOKEN = 32 * 1024
_MAX_NAME = 1024
_MAX_INT = 2 ** 53
_TOKEN = re.compile(r"([A-Za-z0-9_-]+)\.([0-9a-f]{12})")
_DIGEST = re.compile(r"[0-9a-f]{1,64}")


class BadToken(ValueError):
    pass


def digest(value: Any) -> str:
    return hashlib.blake2b(json.dumps(value, sort_keys=True, default=str).encode(), digest_size=8).hexdigest()


def _sum(body: str) -> str:
    return hashlib.blake2b(body.encode(), digest_size=6).hexdigest()


def encode(kind: str, payload: dict) -> str:
    raw = json.dumps({"k": kind, **payload}, separators=(",", ":"), ensure_ascii=False).encode()
    body = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    return f"{body}.{_sum(body)}"


def decode(kind: str, token: str, parse: Callable[[dict], Any], name: str) -> Any:
    """``parse(payload)`` of a token of *kind*; 400 for anything else."""
    try:
        match = _TOKEN.fullmatch(token) if len(token) <= _MAX_TOKEN else None
        if match is None or _sum(match[1]) != match[2]:
            raise BadToken
        payload = json.loads(base64.urlsafe_b64decode(match[1] + "=" * (-len(match[1]) % 4)))
        if not isinstance(payload, dict) or payload.get("k") != kind:
            raise BadToken
        return parse(payload)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError, binascii.Error):
        raise HTTPException(status_code=400, detail=f"invalid {name}") from None


def _need(ok: bool, value: Any) -> Any:
    if not ok:
        raise BadToken
    return value


def as_int(value: Any) -> int:
    return _need(type(value) is int and 0 <= value <= _MAX_INT, value)


def as_time(value: Any) -> float:
    _need(type(value) in (int, float) and abs(value) < 1e12 and math.isfinite(value), value)
    return float(value)


def as_text(value: Any) -> str:
    return as_id(_need(isinstance(value, str) and len(value) <= _MAX_NAME, value))


def as_id(value: Any) -> str:
    """A stored id, of any length a token holds: imports accept ids of every length."""
    _need(isinstance(value, str) and value, value)
    value.encode("utf-8")  # a lone surrogate cannot be bound
    return value


def as_digest(value: Any) -> str:
    return _need(isinstance(value, str) and _DIGEST.fullmatch(value) is not None, value)


def as_list(value: Any, size: int) -> list:
    return _need(isinstance(value, list) and len(value) == size, value)


def as_dict(value: Any) -> dict:
    return _need(isinstance(value, dict), value)


def key_out(key: SessionListKey) -> list:
    return [key.recency, key.started_at, key.root_id]


def key_in(value: Any) -> SessionListKey:
    recency, started, root = as_list(value, 3)
    return SessionListKey(as_time(recency), as_time(started), as_id(root))


def mark_out(mark: SessionChangeMark) -> list:
    return [mark.store, mark.revision, mark.anchor]


def mark_in(value: Any) -> SessionChangeMark:
    store, revision, anchor = as_list(value, 3)
    return SessionChangeMark(as_digest(store), as_int(revision), as_digest(anchor))


def check_paging(limit: int, offset: int) -> None:
    if offset:
        raise HTTPException(status_code=400, detail="offset cannot be combined with cursor paging")
    if limit < 1:
        raise HTTPException(status_code=400, detail="cursor paging needs limit >= 1")


def other_list() -> HTTPException:
    return HTTPException(status_code=400, detail="before_cursor belongs to another list")


def csv(value: Optional[str]) -> list[str]:
    return [s.strip() for s in (value or "").split(",") if s.strip()]


@dataclass(frozen=True)
class ListFilters:
    """The filters a list request names, before a profile's own settings apply."""

    archived: str = "exclude"
    order: str = "recent"
    source: Optional[str] = None
    sources: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    min_messages: int = 0
    cwd_prefix: Optional[str] = None
    include_internal: bool = False

    @classmethod
    def of(cls, *, archived="exclude", order="recent", source=None, sources=None, exclude_sources=None,
           min_messages=0, cwd_prefix=None, include_internal=False) -> ListFilters:
        return cls(archived, order, source or None, tuple(csv(sources)), tuple(csv(exclude_sources)),
                   max(0, min_messages), cwd_prefix or None, bool(include_internal))

    def fingerprint(self, *extra: Any) -> str:
        return digest([self.archived, self.order, self.source, self.sources, self.exclude, self.min_messages,
                       self.cwd_prefix, self.include_internal, *extra])

    def changes_fingerprint(self, *extra: Any) -> str:
        """A token's scope. The order a list was read in does not change what belongs to it; tokens carry it."""
        return replace(self, order="").fingerprint(*extra)

    def query(self, home, *, searching: bool = False) -> SessionQuery:
        """The listing ``get_sessions`` and ``_profiles_sessions_payload`` read for these filters."""
        sources, exclude = list(self.sources) or None, list(self.exclude) or None
        subagents, excluded = subagent_listing_scope(home, source=self.source, sources=sources, exclude_sources=exclude)
        hide = not (self.source or sources or self.include_internal or self.archived == "only" or searching)
        if hide:
            excluded = hide_internal_sources(excluded, chosen=bool(exclude))
        return listing_query(
            self.order, source=self.source, sources=sources, exclude_sources=excluded or None,
            cwd_prefix=self.cwd_prefix, min_message_count=self.min_messages,
            include_archived=self.archived == "include", archived_only=self.archived == "only",
            include_subagents=subagents, exclude_oneshot_runs=hide)


def listing_query(order: str = "recent", **filters) -> SessionQuery:
    return SessionQuery(**_listing_filters(**filters), include_pinned=True,
                        order=SessionOrder.LAST_ACTIVE if order == "recent" else SessionOrder.STARTED_AT)


def rows_of(entries) -> list[dict[str, Any]]:
    return [entry.as_list_row() for entry in entries]


def reset_body() -> dict[str, Any]:
    return {"sessions": [], "deleted_ids": [], "next_token": None, "has_more": False, "reset": True}


def changes_body(changes: SessionListChanges, rows: list, token: Optional[str]) -> dict[str, Any]:
    return {"sessions": rows, "deleted_ids": [str(s) for s in changes.removed], "next_token": token,
            "has_more": changes.has_more, "reset": False}


# ── one profile: /api/sessions ──

@dataclass(frozen=True)
class OneCursor:
    key: SessionListKey
    total: int


def one_cursor(token: Optional[str], filters: ListFilters, profile: str) -> Optional[OneCursor]:
    if token is None:
        return None
    scope, cursor = decode("c1", token, lambda p: (as_digest(p["f"]), OneCursor(key_in(p["a"]), as_int(p["t"]))),
                           "before_cursor")
    if scope != filters.fingerprint(profile):
        raise other_list()
    return cursor


def order_out(order: str) -> dict[str, Any]:
    """The order a token's list was read in, so its changes come back in that order and with those keys."""
    return {"o": "created"} if order == "created" else {}


def order_in(payload: dict) -> str:
    return _need(payload.get("o", "recent") in ("recent", "created"), payload.get("o", "recent"))


OneMark = tuple[str, SessionChangeMark, str]


def one_token(mark: Optional[SessionChangeMark], filters: ListFilters, profile: str, query: SessionQuery) -> Optional[str]:
    if mark is None:
        return None
    return encode("t1", {"f": filters.changes_fingerprint(profile, query.include_subagents), "m": mark_out(mark),
                         **order_out(filters.order)})


def one_mark(token: str) -> OneMark:
    return decode("t1", token, lambda p: (as_digest(p["f"]), mark_in(p["m"]), order_in(p)), "since")


def count_of(store, query: SessionQuery) -> int:
    return store.sessions.count_sessions(SessionCountQuery(
        exclude_children=True, **{f: getattr(query, f) for f in _COUNT_FIELDS}))


_COUNT_FIELDS = ("sources", "exclude_sources", "cwd_prefix", "min_message_count", "include_archived",
                 "archived_only", "include_subagents", "include_hidden", "exclude_oneshot_runs")


def keyed(keys, wanted: bool) -> dict[str, Any]:
    """``sort_keys`` beside ``sessions`` when asked for: each row's place, for a client that merges changes."""
    return {"sort_keys": [key_out(k) for k in keys]} if wanted else {}


def one_changes(store, filters: ListFilters, profile: str, home, limit: int, since: OneMark,
                full: bool, keys: bool = False, totals: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The reply of ``/api/sessions/changes`` and its rows, still to be stamped."""
    scope, mark, order = since
    filters = replace(filters, order=order)
    query = filters.query(home)
    if scope != filters.changes_fingerprint(profile, query.include_subagents):
        return reset_body(), []
    changes = store.sessions.session_list_changes(query, mark, limit=limit, compact_rows=not full)
    if changes is None:
        return reset_body(), []
    rows = rows_of(changes.entries)
    body = {**changes_body(changes, rows, one_token(changes.mark, filters, profile, query)), **keyed(changes.keys, keys)}
    if totals and (changes.entries or changes.removed):
        body["total"] = count_of(store, query)
    return body, rows


def one_page(store, filters: ListFilters, profile: str, home, limit: int, cursor: Optional[OneCursor],
             full: bool, keys: bool = False) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """``(rows, total, extra reply fields)`` of one page of ``/api/sessions``."""
    query = filters.query(home)
    extra: dict[str, Any] = {"next_cursor": None}
    if cursor is None:
        extra["changes_token"] = one_token(store.sessions.session_change_mark(), filters, profile, query)
    page: SessionListPage = store.sessions.list_sessions_page(
        query, limit=limit, after=cursor.key if cursor else None, count=cursor is None, compact_rows=not full)
    total = cursor.total if cursor else page.total or 0
    if page.has_more and page.keys:
        extra["next_cursor"] = encode("c1", {"f": filters.fingerprint(profile), "a": key_out(page.keys[-1]), "t": total})
    extra.update(keyed((*page.keys, *page.pinned_keys), keys))
    return rows_of((*page.entries, *page.pinned)), total, extra
