"""Cursor pages and change reads across profiles, for ``/api/profiles/sessions`` and its ``/sidebar``."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

from fastapi import HTTPException

from hermes_cli import session_list_cursor as codec
from hermes_cli.session_list_cursor import BadToken, ListFilters, as_dict, as_digest, as_int, as_list, as_text
from hermes_cli.session_listing import show_subagent_sessions, subagent_listing_scope
from hermes_cli.web_server_gateway import _strip_session_list_rows
from hermes_cli.web_server_sessions import _session_count
from persistence.conversation.sessions import SessionChangeMark, SessionListKey, SessionQuery

_TOP, _SHARED, _AT_SHARED = 1, 2, 3
_SLICES = ("recents", "cron", "messaging")


def _routes():
    from hermes_cli.web_routers import profiles
    return profiles


# ── cursors ──

@dataclass
class _Place:
    """Where one profile stands in a walk."""

    after: Optional[SessionListKey] = None
    done: bool = False  # no rows left as of this page
    total: Optional[int] = None
    #: Pins were never sent for this profile: its first read failed.
    fresh: bool = False
    #: Resume at ``after`` itself: another profile's row with the same key ended the page.
    tied: bool = False


@dataclass
class _Walk:
    scope: str
    shared: Optional[SessionListKey]
    places: dict[str, _Place]
    part: str = ""


def _place_in(value: Any, shared: Optional[SessionListKey]) -> _Place:
    pos, total = as_list(value, 2)
    count = None if total is None else as_int(total)
    if isinstance(pos, list):
        if len(pos) == 4 and as_int(pos[3]) == _AT_SHARED:
            return _Place(codec.key_in(pos[:3]), False, count, tied=True)
        return _Place(codec.key_in(pos), False, count)
    if type(pos) is not int or pos not in (_TOP, _SHARED, _AT_SHARED) or (
            pos in (_SHARED, _AT_SHARED) and shared is None):
        raise BadToken
    return _Place(shared if pos in (_SHARED, _AT_SHARED) else None, False, count, pos == _TOP,
                  pos == _AT_SHARED)


def _walk_in(payload: dict) -> _Walk:
    shared = None if payload["g"] is None else codec.key_in(payload["g"])
    places = {as_text(name): _place_in(v, shared) for name, v in as_dict(payload["p"]).items()}
    return _Walk(as_digest(payload["f"]), shared, places, as_text(payload.get("s", "-")))


def _walk_out(scope: str, shared: Optional[SessionListKey], places: dict[str, _Place], part: str = "") -> str:
    def pos(place: _Place):
        if place.after is None:
            return _TOP
        if place.after == shared:
            return _AT_SHARED if place.tied else _SHARED
        return [*codec.key_out(place.after), *([_AT_SHARED] if place.tied else [])]
    body = {"f": scope, "g": None if shared is None else codec.key_out(shared),
            "p": {name: [pos(p), p.total] for name, p in places.items()}}
    return codec.encode("cn", {**body, "s": part} if part else body)


def _read_walk(token: str, scope: str, narrow: bool = False) -> _Walk:
    walk = codec.decode("cn", token, _walk_in, "before_cursor")
    if narrow:
        return _Walk(scope, walk.shared, {n: replace(p, total=None) for n, p in walk.places.items()}, walk.part)
    if walk.scope != scope:
        raise codec.other_list()
    return walk


# ── tokens ──

@dataclass(frozen=True)
class _Seen:
    mark: Optional[SessionChangeMark]
    subagents: bool = False
    unread: bool = False  # the profile failed before any mark was taken
    total: Optional[int] = None  # the sidebar's messaging count of this profile
    count_due: bool = False  # a narrowed list has not had this profile's count yet: it could not be read


def _seen_out(seen: _Seen) -> Any:
    if seen.unread:
        return 1
    if seen.mark is None:
        return 0
    # A null fifth cell is a count still due; a number is the sidebar's.
    extra = [seen.total] if seen.count_due or seen.total is not None else []
    return [*codec.mark_out(seen.mark), int(seen.subagents), *extra]


def _seen_in(value: Any) -> _Seen:
    if type(value) is int and value in (0, 1):
        return _Seen(None, unread=value == 1)
    cells = as_list(value, 5 if isinstance(value, list) and len(value) == 5 else 4)
    due = len(cells) == 5 and cells[4] is None
    return _Seen(codec.mark_in(cells[:3]), bool(as_int(cells[3])),
                 total=as_int(cells[4]) if len(cells) == 5 and not due else None, count_due=due)


def _token_out(scope: str, seen: dict[str, _Seen], order: str = "recent") -> str:
    return codec.encode("tn", {"f": scope, "p": {n: _seen_out(s) for n, s in seen.items()}, **codec.order_out(order)})


def _token_in(token: str) -> tuple[str, dict[str, _Seen], str]:
    return codec.decode("tn", token, lambda p: (
        as_digest(p["f"]), {as_text(n): _seen_in(v) for n, v in as_dict(p["p"]).items()}, codec.order_in(p)), "since")


def _mark(store, subagents: bool) -> Optional[_Seen]:
    mark = store.sessions.session_change_mark()
    return None if mark is None else _Seen(mark, subagents)


# ── one merged page ──

@dataclass
class _Read:
    rows: list[tuple[SessionListKey, dict]]
    pins: list[tuple[SessionListKey, dict]]
    more: bool
    total: Optional[int]


def _read(store, query: SessionQuery, limit: int, place: _Place, *, first: bool, count: bool, full: bool,
          keep: Optional[Callable[[dict], bool]] = None) -> _Read:
    pins_too = first or place.fresh
    if keep is None:
        page = store.sessions.list_sessions_page(query, limit=limit, after=place.after, inclusive=place.tied,
                                                 count=count, compact_rows=not full)
        rows = list(zip(page.keys, codec.rows_of(page.entries)))
        return _Read(rows, list(zip(page.pinned_keys, codec.rows_of(page.pinned))), page.has_more, page.total)
    # Row filters match in Python over the whole list, as the offset read does.
    whole = count or place.after is None
    page = store.sessions.list_sessions_page(query, limit=None, after=None if whole else place.after,
                                             inclusive=place.tied and not whole, compact_rows=not full)
    rows = [r for r in zip(page.keys, codec.rows_of(page.entries)) if keep(r[1])]
    total = len(rows) if count else None
    if whole and place.after is not None:
        rows = [r for r in rows if (r[0] < place.after or (place.tied and r[0] == place.after))
                and not r[1].get("pinned")]
    pins = []
    if pins_too:
        pins = [r for r in rows[limit:] if r[1].get("pinned")]
        pins += [r for r in zip(page.pinned_keys, codec.rows_of(page.pinned)) if keep(r[1])]
    return _Read(rows[:limit], pins, len(rows) > limit, total)


def _count(store, query, keep) -> int:
    if keep is None:
        return codec.count_of(store, query)
    page = store.sessions.list_sessions_page(query, limit=None, compact_rows=True)
    return sum(1 for row in codec.rows_of(page.entries) if keep(row))


def _merge(reads: dict[str, _Read], places: dict[str, _Place], limit: int, keys: bool = False):
    """``(rows, pins, shared key, sort keys field)`` of the merged page; advances *places*."""
    merged = sorted(((key, name, row) for name, read in reads.items() for key, row in read.rows),
                    key=lambda item: item[:2], reverse=True)
    window = merged[:limit]
    shared = window[-1][0] if window else None
    taken: dict[str, list[SessionListKey]] = {}
    for key, name, _ in window:
        taken.setdefault(name, []).append(key)
    pins = [pin for read in reads.values() for pin in read.pins]
    pins += [(key, row) for key, _, row in merged[limit:] if row.get("pinned")]
    for name, read in reads.items():
        mine = taken.get(name, [])
        place = places[name]
        if shared is not None and (len(mine) < len(read.rows) or read.more):
            # Every row above the shared key was served, so a profile that gave none resumes there too. Its own
            # row at that very key (one import in two profiles) lost the tie on the profile name and is still due.
            if mine:
                place.after, place.tied = mine[-1], False
            elif place.after is None or shared < place.after:
                place.after, place.tied = shared, bool(read.rows) and read.rows[0][0] == shared
        else:
            place.done = True
            # A cursor issued for the others still names this place: a chat restored here below it comes later.
            if shared is not None and (place.after is None or shared <= place.after):
                place.after, place.tied = shared, False
        place.fresh = False
        if read.total is not None:
            place.total = read.total
    return ([row for _, _, row in window], [row for _, row in pins], shared,
            codec.keyed([key for key, _, _ in window] + [key for key, _ in pins], keys))


def _next(scope: str, shared, places: dict[str, _Place], served: bool, unread: set[str], part: str = "") -> Optional[str]:
    """None once every profile read has no rows left, or a page served nothing and only *unread* ones remain."""
    left = [name for name, place in places.items() if not place.done]
    if not left or (not served and all(name in unread for name in left)):
        return None
    return _walk_out(scope, shared, places, part)


def _start(walk: Optional[_Walk], name: str) -> _Place:
    return _Place() if walk is None else walk.places.get(name) or _Place(fresh=True)


def _gone(walk: Optional[_Walk], targets, profile: str) -> dict[str, _Place]:
    """The places of profiles the walk has met that are not there now. They keep them: one may come back."""
    here = {name for name, _ in targets}
    return {} if walk is None else {name: place for name, place in walk.places.items()
                                    if name not in here and profile in ("", "all", name)}


# ── /api/profiles/sessions ──

@dataclass(frozen=True)
class _ListAsk:
    limit: int
    profile: str
    filters: ListFilters
    full: bool
    row_filter: Any
    keys: bool = False

    def _extra(self):
        f = self.row_filter
        return (self.profile, f.search, f.active_before, f.max_messages, f.exclude_pinned)

    @property
    def scope(self) -> str:
        return self.filters.fingerprint("list", *self._extra())

    @property
    def changes_scope(self) -> str:
        return self.filters.changes_fingerprint("list", *self._extra())

    def targets(self):
        r = _routes()
        return ([r._cron_profile_home(self.profile)] if self.profile and self.profile != "all"
                else r._profile_targets("GET /api/profiles/sessions"))

    def query(self, home) -> SessionQuery:
        return self.filters.query(home, searching=bool(self.row_filter.search))

    def keep(self, store):
        f = self.row_filter
        if not f.active:
            return None
        pinned = _routes()._PinnedReach(store, f.owner) if f.exclude_pinned else None
        return lambda row: f.matches(row, pinned)


def _list_ask(limit, profile, full, search, active_before, max_messages, exclude_pinned, sort_keys=False,
              **filters) -> _ListAsk:
    r = _routes()
    parsed = ListFilters.of(**filters)
    row_filter = r._ListRowFilter(archived=parsed.archived, search=search, active_before=active_before,
                                  max_messages=max_messages, exclude_pinned=exclude_pinned,
                                  owner=r.owner_rule() if exclude_pinned else None)
    return _ListAsk(limit, profile, parsed, full, row_filter, sort_keys)


def _carried(held: Optional[_Seen], subagents: bool, home) -> _Seen:
    """Another list's mark, for a list narrowed from it: its rows were read then."""
    if held is None:
        return _Seen(None, unread=True)
    if held.mark is None:  # no store then, or not readable: the narrowed list knows no more
        return held
    # A source filter leaves delegate runs out on purpose. A changed setting does not show in the journal.
    if held.subagents != subagents and (subagents or not show_subagent_sessions(home)):
        return _Seen(None, unread=True)
    return _Seen(held.mark, subagents)


def _list_page(ask: _ListAsk, walk: Optional[_Walk], narrow: bool,
               carried: Optional[dict[str, _Seen]] = None) -> dict[str, Any]:
    r = _routes()
    targets = ask.targets()
    errors: list[dict[str, str]] = []
    places = _gone(walk, targets, ask.profile)
    gone = set(places)
    reads: dict[str, _Read] = {}
    seen: dict[str, Optional[_Seen]] = {}
    first, marks = walk is None, walk is None or narrow
    if carried is not None:
        carried = _rebound(targets, carried, ask)
    now = time.time()

    def read(store, name, home):
        query, place = ask.query(home), places[name]
        if marks:
            seen[name] = _mark(store, query.include_subagents) if carried is None else carried[name]
        got = _read(store, query, ask.limit, place, first=first, count=place.total is None, full=ask.full,
                    keep=ask.keep(store))
        r._tag_rows([row for _, row in (*got.rows, *got.pins)], name, now)
        reads[name] = got
        return True

    for name, home in targets:
        places[name] = _start(walk, name)
        if not r._read_profile_db(name, home, errors, lambda store, n=name, h=home: read(store, n, h)):
            seen.pop(name, None)
            reads.pop(name, None)
            if any(e["profile"] == name for e in errors):
                seen[name] = _Seen(None, unread=True)
            elif walk is not None and name in walk.places:
                gone.add(name)
            else:
                del places[name]
    rows, pins, shared, keys = _merge(reads, places, ask.limit, ask.keys)
    window = rows + pins
    if not ask.full:
        _strip_session_list_rows(window)
    totals = {n: p.total for n, p in places.items() if p.total is not None}
    unread = gone | {e["profile"] for e in errors}
    body = {"sessions": window, "total": sum(totals.values()), "profile_totals": totals, "limit": ask.limit,
            "offset": 0, "errors": errors, "storage": r._corrupt_profile_stores(targets),
            **({"search": ask.row_filter.search} if ask.row_filter.search else {}),
            "next_cursor": _next(ask.scope, shared or (walk.shared if walk else None), places, bool(rows), unread),
            **keys}
    if marks:
        body["changes_token"] = _issued(ask.changes_scope, {**(carried or {}), **seen}, targets, not ask.row_filter.exclude_pinned,
                                        ask.filters.order)
    return body


def _issued(scope: str, seen: dict, targets, allowed: bool = True, order: str = "recent") -> Optional[str]:
    if not allowed or any(s is None for s in seen.values()):
        return None
    return _token_out(scope, {**{name: _Seen(None) for name, _ in targets}, **seen}, order)


@dataclass
class _Delta:
    rows: list = field(default_factory=list)
    pairs: list = field(default_factory=list)

    def add(self, name, changes, keep=None):
        gone = [str(s) for s in changes.removed]
        for key, row in zip(changes.keys, codec.rows_of(changes.entries)):
            if keep is None or keep(row):
                self.rows.append((key, name, row))
            else:
                # No row carries the lineage now, and the client may hold the chat under an earlier id.
                gone += [row["id"], *(row.get("_lineage_ids") or ())]
        self.pairs += [(name, s) for s in dict.fromkeys(gone)]

    def body(self, now: float, full: bool = False, keys: bool = False) -> dict[str, Any]:
        r = _routes()
        rows = []
        ordered = sorted(self.rows, key=lambda item: item[:2], reverse=True)
        for _, name, row in ordered:
            rows += r._tag_rows([row], name, now)
        if not full:
            _strip_session_list_rows(rows)
        return {"sessions": rows, "deleted_ids": list(dict.fromkeys(str(s) for _, s in self.pairs)),
                "deleted": [{"profile": p, "id": str(s)} for p, s in self.pairs],
                **codec.keyed([key for key, _, _ in ordered], keys)}


class _Reset:
    pass


class _Later:
    pass


def _follow(targets, seen: dict[str, _Seen], limit: int, queries: Callable, take: Callable, full: bool = False,
            later: Optional[Callable] = None):
    """Run ``take(name, store, [changes per query])`` per profile. Returns ``(next seen, has_more, errors)`` or
    None for a reset. A failed profile keeps its mark. ``later(name, store, home)`` sees each profile put off."""
    r = _routes()
    if set(seen) != {name for name, _ in targets}:
        return None
    after, errors, more, budget = dict(seen), [], False, limit
    for name, home in targets:
        held = seen[name]
        if held.unread:
            return None

        def read(store, name=name, home=home, held=held, budget=budget):
            if held.mark is None:
                return _Reset
            wanted, subagents = queries(home)
            if held.subagents != subagents:
                return _Reset
            if budget <= 0:
                if later is not None:
                    later(name, store, home)
                return [] if store.sessions.session_change_mark() == held.mark else _Later
            found = []
            for query in wanted:
                changes = store.sessions.session_list_changes(query, held.mark, limit=budget, compact_rows=not full)
                if changes is None:
                    return _Reset
                found.append(changes)
            take(name, store, found, wanted)
            return found

        found = r._read_profile_db(name, home, errors, read)
        if found is _Reset or (found is None and held.mark is not None and not any(e["profile"] == name for e in errors)):
            return None
        if found is _Later:
            more = True
            continue
        if not found:
            continue
        stop = min((c.mark for c in found), key=lambda m: m.revision)
        after[name] = replace(held, mark=stop)
        more = more or any(c.has_more for c in found)
        budget -= max(len(c.entries) + len(c.removed) for c in found)
    return after, more, errors


def _rebound(targets, seen: dict[str, _Seen], ask: _ListAsk) -> dict[str, _Seen]:
    """*seen* for the narrowed list. Only naming a profile leaves the others out: one that is gone resets the read."""
    others = seen if ask.profile in ("", "all") else {}
    return {**others, **{name: _carried(seen.get(name), ask.query(home).include_subagents, home) for name, home in targets}}


def _list_changes(ask: _ListAsk, since, narrow: bool = False, totals: bool = False) -> dict[str, Any]:
    scope, seen, order = since
    reset = {**codec.reset_body(), "deleted": [], "errors": []}
    if (scope != ask.changes_scope and not narrow) or ask.row_filter.exclude_pinned:
        return reset
    if not narrow:  # a narrowed list is another list and keeps the order it asks for
        ask = replace(ask, filters=replace(ask.filters, order=order))
    targets = ask.targets()
    if narrow:
        scope, seen = ask.changes_scope, _rebound(targets, seen, ask)
    delta = _Delta()
    counts: dict[str, int] = {}
    due = {name for name, held in seen.items() if held.count_due or (totals and narrow)}

    def queries(home):
        query = ask.query(home)
        return [query], query.include_subagents

    def take(name, store, found, wanted):
        keep = ask.keep(store)
        delta.add(name, found[0], keep)
        if totals and (name in due or found[0].entries or found[0].removed):
            counts[name] = _count(store, wanted[0], keep)

    def later(name, store, home):
        if name in due:
            counts[name] = _count(store, ask.query(home), ask.keep(store))

    followed = _follow(targets, seen, ask.limit, queries, take, ask.full, later if totals and due else None)
    if followed is None:
        return reset
    after, more, errors = followed
    after.update({name: replace(after[name], count_due=name not in counts) for name in due})
    return {**delta.body(time.time(), ask.full, ask.keys),
            "next_token": _token_out(scope, after, ask.filters.order), "has_more": more,
            "reset": False, "errors": errors, **({"profile_totals": counts} if counts else {})}


_CACHES: dict[str, Any] = {}


def _through_cache(name: str, request, build, fingerprint, **kwargs):
    """*build* behind the singleflight cache the offset reads use, which keys on named parameters."""
    cached = _CACHES.get(name)
    if cached is None:
        def run(args):
            return build(**dict(args))
        cached = _CACHES.setdefault(name, _routes()._sidebar_singleflight_cache(
            fingerprint=lambda bound: fingerprint(dict(bound["args"])))(run))
    args = tuple(kwargs.items())
    return cached(args) if request is None else cached.response(request, args)


def _list_page_by(before_cursor=None, narrow=False, carried=None, **kwargs):
    ask = _list_ask(**kwargs)
    return _list_page(ask, None if before_cursor is None else _read_walk(before_cursor, ask.scope, narrow), narrow,
                      None if carried is None else _token_in(carried)[1])


def _list_changes_by(since, narrow=False, totals=False, **kwargs):
    return _list_changes(_list_ask(**kwargs), _token_in(since), narrow, totals)


def profiles_sessions(request, kwargs: dict[str, Any], *, cursor_paging: bool, before_cursor: Optional[str],
                      since: Optional[str], narrow_cursor: bool, with_totals: bool = False, sort_keys: bool = False):
    """``/api/profiles/sessions`` with one of the cursor parameters; *kwargs* are the offset read's."""
    kwargs = {**kwargs, "sort_keys": sort_keys}
    offset = kwargs.pop("offset")
    codec.check_paging(kwargs["limit"], offset)
    ask = _list_ask(**kwargs)
    fingerprint = _routes()._profiles_sessions_fingerprint
    if since is not None:
        _token_in(since)
        if not (narrow_cursor and before_cursor is not None):
            if cursor_paging or before_cursor is not None:
                raise HTTPException(status_code=400, detail="since cannot be combined with cursor paging")
            return _through_cache("list-changes", request, _list_changes_by, fingerprint, since=since,
                                  narrow=narrow_cursor, totals=with_totals, **kwargs)
    if before_cursor is not None:
        _read_walk(before_cursor, ask.scope, narrow_cursor)
    return _through_cache("list", request, _list_page_by, fingerprint, before_cursor=before_cursor,
                          narrow=narrow_cursor and before_cursor is not None, carried=since, **kwargs)


# ── /api/profiles/sessions/sidebar ──

@dataclass(frozen=True)
class _SidebarAsk:
    profile: str
    caps: dict
    recents_exclude: tuple
    messaging_exclude: tuple
    messaging_sources: tuple
    keys: bool = False

    @classmethod
    def of(cls, recents_profile="all", recents_limit=20, recents_exclude=None, cron_limit=50, messaging_limit=100,
           messaging_exclude=None, messaging_sources=None, sort_keys=False) -> _SidebarAsk:
        def raw(value):  # the sidebar keeps inner spacing, unlike the list routes
            return tuple(s for s in (value or "").split(",") if s.strip())
        caps = {k: min(max(v, 1), 500) for k, v in zip(_SLICES, (recents_limit, cron_limit, messaging_limit))}
        return cls((recents_profile or "all").strip() or "all", caps, raw(recents_exclude), raw(messaging_exclude),
                   tuple(codec.csv(messaging_sources)), sort_keys)

    def filters(self, home) -> dict[str, dict]:
        subagents, exclude = subagent_listing_scope(home, exclude_sources=list(self.recents_exclude) or None)
        return {
            "recents": dict(exclude_sources=exclude or None, include_subagents=subagents, min_message_count=1),
            "cron": dict(source="cron", min_message_count=1),
            "messaging": dict(sources=list(self.messaging_sources) or None,
                              exclude_sources=list(self.messaging_exclude) or None, min_message_count=1),
        }

    def scope(self, part: str = "") -> str:
        named = {"recents": self.recents_exclude, "cron": (),
                 "messaging": (self.messaging_exclude, self.messaging_sources)}
        return codec.digest(["sidebar", self.profile, part, named[part] if part else named])

    def targets(self):
        return [(n, h) for n, h in _routes()._profile_targets("GET /api/profiles/sessions/sidebar")
                if self.profile in ("all", n)]


def _usage(store, filters: dict) -> dict:
    usage = store.usage.usage_totals()
    return {"tokens": usage.tokens, "cost_usd": usage.cost_usd, "sessions": _session_count(store, **filters)}


def _sidebar_first(store, ask: _SidebarAsk, home) -> dict:
    filters = ask.filters(home)
    seen = _mark(store, filters["recents"]["include_subagents"])
    reads = {k: _read(store, codec.listing_query(**filters[k]), ask.caps[k], _Place(), first=True,
                      count=False, full=False) for k in _SLICES}
    messaging = reads["messaging"]
    # Archived pins ride along outside the counted window, just as on a changes read.
    total = _session_count(store, **filters["messaging"]) if messaging.more else len(messaging.rows)
    return {"seen": seen, "reads": reads, "usage": _usage(store, filters["recents"]), "messaging_total": total}


def _sidebar_cached(ask: _SidebarAsk, name, home, db_path, errors):
    r = _routes()
    subagents = subagent_listing_scope(home, exclude_sources=list(ask.recents_exclude) or None)[0]
    key = (str(db_path), r._sidebar_db_fingerprint(db_path), "cursor", ask.scope(), *ask.caps.values(), subagents)
    found = r._sidebar_profile_cache_get(key)
    if found is None:
        found = r._read_profile_db(name, home, errors, lambda store: _sidebar_first(store, ask, home))
        if found is not None:
            r._sidebar_profile_cache_put(key, found)
            found = copy.deepcopy(found)
    return found


def _sidebar_page(**kwargs) -> dict[str, Any]:
    r = _routes()
    ask = _SidebarAsk.of(**kwargs)
    targets, errors, now = ask.targets(), [], time.time()
    found: dict[str, dict] = {}
    seen: dict[str, Optional[_Seen]] = {}
    for name, home in targets:
        db_path = r._profile_state_db(home)
        if db_path is None:
            r._no_store_file(name, errors)
            seen[name] = _Seen(None, unread=True)
            continue
        if not db_path.exists():
            continue
        got = _sidebar_cached(ask, name, home, db_path, errors)
        seen[name] = _Seen(None, unread=True) if got is None else got["seen"]
        if got is not None:
            found[name] = got
    storage = r._corrupt_profile_stores(targets)
    retryable = r._retryable_profile_errors(errors, targets)
    failed = {e["profile"] for e in retryable if e.get("profile")}
    contributed = any(read.rows or read.pins for got in found.values() for read in got["reads"].values())
    live = [n for n, _ in targets if n not in storage]
    if (ask.profile != "all" and ask.profile in failed and not contributed) or (
            ask.profile == "all" and live and not contributed and all(n in failed for n in live)):
        return {"recents": r._failed_load_slice(retryable, profiles_truncated={}, profiles_usage={}),
                "cron": r._failed_load_slice(retryable), "messaging": r._failed_load_slice(retryable, total=0),
                "errors": errors, "storage": storage}
    body: dict[str, Any] = {}
    for part in _SLICES:
        places = {n: _Place() for n in seen}
        reads = {n: got["reads"][part] for n, got in found.items()}
        for n, read in reads.items():
            r._tag_rows([row for _, row in (*read.rows, *read.pins)], n, now)
        rows, pins, shared, keys = _merge(reads, places, ask.caps[part], ask.keys)
        body[part] = {"sessions": _strip_session_list_rows(rows + pins),
                      "next_cursor": _next(ask.scope(part), shared, places, bool(rows), set(seen) - set(found), part),
                      **keys}
        if part == "recents":
            body[part]["profiles_truncated"] = {n: not places[n].done for n in found}
            body[part]["profiles_usage"] = {n: got["usage"] for n, got in found.items()}
    totals = {n: got["messaging_total"] for n, got in found.items()}
    body["messaging"].update(total=sum(totals.values()), profile_totals=totals)
    seen.update({n: replace(held, total=totals[n]) for n in totals if (held := seen[n]) is not None})
    body.update(errors=errors, storage=storage, changes_token=_issued(ask.scope(), seen, targets))
    stamped = r._profiles_failed(retryable)
    if stamped:
        body["profiles_failed"] = stamped
        for part in _SLICES:
            body[part].update(profiles_failed=stamped, errors=[dict(e) for e in retryable])
    return body


def _sidebar_walk(ask: _SidebarAsk, token: str) -> _Walk:
    walk = codec.decode("cn", token, _walk_in, "before_cursor")
    if walk.part not in _SLICES or walk.scope != ask.scope(walk.part):
        raise codec.other_list()
    return walk


def _sidebar_next(**kwargs) -> dict[str, Any]:
    token = kwargs.pop("before_cursor")
    r = _routes()
    ask = _SidebarAsk.of(**kwargs)
    walk = _sidebar_walk(ask, token)
    part, cap = walk.part, ask.caps[walk.part]
    targets, errors, now = ask.targets(), [], time.time()
    places = _gone(walk, targets, ask.profile)
    gone = set(places)
    reads: dict[str, _Read] = {}
    for name, home in targets:
        places[name] = _start(walk, name)
        got = r._read_profile_db(name, home, errors, lambda store, n=name, h=home: _read(
            store, codec.listing_query(**ask.filters(h)[part]), cap, places[n], first=False, count=False, full=False))
        if got is not None:
            r._tag_rows([row for _, row in (*got.rows, *got.pins)], name, now)
            reads[name] = got
        elif not any(e["profile"] == name for e in errors):
            if name in walk.places:
                gone.add(name)
            else:
                del places[name]
    rows, pins, shared, keys = _merge(reads, places, cap, ask.keys)
    body: dict[str, Any] = {k: {"sessions": [], "next_cursor": None} for k in _SLICES}
    body[part] = {"sessions": _strip_session_list_rows(rows + pins),
                  "next_cursor": _next(walk.scope, shared or walk.shared, places, bool(rows),
                                       gone | {e["profile"] for e in errors}, part), **keys}
    if part == "recents":
        body[part]["profiles_truncated"] = {n: not p.done for n, p in places.items() if n not in gone}
    return {**body, "errors": errors, "storage": r._corrupt_profile_stores(targets)}


def _fresh_totals(store, ask: _SidebarAsk, home) -> tuple[dict, int]:
    """A changed profile's totals, counted once per state of its store however many clients catch up."""
    r = _routes()
    db_path = r._profile_state_db(home)
    filters = ask.filters(home)
    key = (str(db_path), r._sidebar_db_fingerprint(db_path), "totals", ask.scope(), filters["recents"]["include_subagents"])
    found = r._sidebar_profile_cache_get(key)
    if found is None:
        found = (_usage(store, filters["recents"]), _session_count(store, **filters["messaging"]))
        r._sidebar_profile_cache_put(key, found)
    return found


def _sidebar_changes(ask: _SidebarAsk, since, limit: int) -> dict[str, Any]:
    r = _routes()
    scope, seen, _ = since
    targets = ask.targets()
    deltas = {k: _Delta() for k in _SLICES}
    usage: dict[str, dict] = {}
    totals: dict[str, int] = {}

    def queries(home):
        filters = ask.filters(home)
        return [codec.listing_query(**filters[k]) for k in _SLICES], filters["recents"]["include_subagents"]

    homes = dict(targets)

    def take(name, store, found, _wanted):
        for part, changes in zip(_SLICES, found):
            deltas[part].add(name, changes)
        if any(c.entries or c.removed for c in found):
            usage[name], totals[name] = _fresh_totals(store, ask, homes[name])

    counted = all(s.mark is None or s.total is not None for s in seen.values())
    followed = _follow(targets, seen, limit, queries, take) if counted and scope == ask.scope() else None
    now = time.time()
    if followed is None:
        return {**{k: _Delta().body(now) for k in _SLICES}, "next_token": None, "has_more": False, "reset": True,
                "errors": [], "storage": {}}
    after, more, errors = followed
    body: dict[str, Any] = {k: deltas[k].body(now, keys=ask.keys) for k in _SLICES}
    if usage:
        body["recents"]["profiles_usage"] = usage
        after.update({n: replace(after[n], total=total) for n, total in totals.items()})
        # A profile without a store has no count, here as on the first page.
        whole = sum(s.total for s in after.values() if s.total is not None)
        body["messaging"].update(total=whole, profile_totals=totals)
    return {**body, "next_token": _token_out(scope, after), "has_more": more, "reset": False, "errors": errors,
            "storage": r._corrupt_profile_stores(targets)}


def _sidebar_changes_by(since, limit, **kwargs):
    return _sidebar_changes(_SidebarAsk.of(**kwargs), _token_in(since), limit)


def sidebar_sessions(request, *, cursor_paging: bool, before_cursor: Optional[str], since: Optional[str],
                     changes_limit: int, sort_keys: bool = False, **kwargs):
    """``/api/profiles/sessions/sidebar`` with one of the cursor parameters."""
    kwargs["sort_keys"] = sort_keys
    ask = _SidebarAsk.of(**kwargs)
    fingerprint = _routes()._sidebar_sessions_fingerprint
    if since is not None:
        if cursor_paging or before_cursor is not None:
            raise HTTPException(status_code=400, detail="since cannot be combined with cursor paging")
        _token_in(since)
        return _through_cache("changes", request, _sidebar_changes_by, fingerprint, since=since,
                              limit=changes_limit, **kwargs)
    if before_cursor is not None:
        _sidebar_walk(ask, before_cursor)
        return _through_cache("next", request, _sidebar_next, fingerprint, before_cursor=before_cursor, **kwargs)
    return _through_cache("first", request, _sidebar_page, fingerprint, **kwargs)
