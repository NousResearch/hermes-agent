"""Session dashboard routes.

Three routers because global route order matters: ``list_router`` (GET
/api/sessions) mounts before the profiles ``sessions_router``, ``search_router``
right after it, ``manage_router`` (mutation/detail) much later.  web_server-owned
helpers are reached via the late-binding seam so monkeypatching keeps working.
"""

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, Callable, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse

from tui_gateway import git_probe

from hermes_cli.session_listing import hide_internal_sources, subagent_listing_scope
from hermes_cli.web_deps import late
from hermes_cli.web_server_gateway import _strip_session_list_rows
from hermes_cli.web_server_sessions import (
    _session_count, _session_latest_descendant, _session_rows, drop_dead_turn_clock)
from hermes_cli.web_models import (
    BulkDeleteSessions, SessionImport, SessionOwnerBackfill, SessionPrune, SessionRename)
from hermes_cli.web_routers._common import (
    CORRUPT_STORE_DETAIL, corrupt_store_as_status, corrupt_store_status, log as _log, destructive_profile, http_failure,
    is_transient_store_error,
)
from persistence.conversation.messages import TranscriptCursor, TranscriptRead, TranscriptView
from persistence.conversation.sessions import SessionCountQuery, SessionOrder, SessionQuery, SessionWindow, continues_by_compression
from persistence.core.errors import AuthorityRefusal, CorruptStoreError, PersistenceError, SearchIndexCorrupt, StoreReplaced
from session_rules.activity import ACTIVE_WINDOW_S, session_is_active
from persistence.core.health import StorageState
from persistence.housekeeping.maintenance import PruneCriteria
from persistence_assembly import profile_scope, storage_health, store_location
from session_retention import prune_with_cleanup
from storage_errors import is_malformed_db_error

list_router = APIRouter()
search_router = APIRouter()
manage_router = APIRouter()

_cron_default_profile = late("_cron_default_profile", "hermes_cli.web_server_cron")
_cron_profile_home = late("_cron_profile_home", "hermes_cli.web_server_cron")
_open_session_db_for_profile = late("_open_session_db_for_profile", "hermes_cli.web_server_sessions")
_session_db_path_for_profile = late("_session_db_path_for_profile", "hermes_cli.web_server_sessions")

_NOT_FOUND = "Session not found"

# Annotated keeps the Python default a real None, so an in-process call that omits
# it reads full rows instead of handing a Query object to TranscriptRead.
_ToolPreviewChars = Annotated[Optional[int], Query(ge=1, le=65536)]

# CRITICAL — every literal-path route on ``manage_router`` MUST be declared
# BEFORE the templated ``/api/sessions/{session_id}`` family. Starlette matches
# in registration order and ``{session_id}`` is unconstrained, so e.g.
# ``DELETE /api/sessions/empty`` would otherwise be taken as "the session with
# id 'empty'" (404, or worse, deleting the wrong row). Move the block as a unit.

# Stream-safe import: FastAPI otherwise buffers an arbitrarily large JSON body
# before the store can enforce its own per-session and transaction limits.
_SESSION_IMPORT_MAX_BYTES = 25 * 1024 * 1024


async def _read_session_import_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _SESSION_IMPORT_MAX_BYTES:
            raise HTTPException(status_code=413, detail="Session import payload is too large")
        body.extend(chunk)
    return bytes(body)


# Prune filters forwarded to the store; string filters map "" -> None.
_PRUNE_STR_FILTERS = (
    "source", "title_like", "end_reason", "cwd_prefix", "model_like", "provider",
    "user_id", "chat_id", "chat_type", "branch_like")
_PRUNE_NUM_FILTERS = (
    "min_messages", "max_messages", "min_tokens", "max_tokens",
    "min_tool_calls", "max_tool_calls")


_PRUNE_ROW_KEYS = ("id", "source", "title", "model", "started_at", "last_active", "message_count")


def _prune_plan(body: SessionPrune) -> tuple[Optional[float], Optional[str], dict]:
    """``(older_than_days, source, PruneCriteria fields)`` for *body*; 400 on a bad cutoff."""
    has_window = body.started_before is not None or body.started_after is not None
    if body.older_than_days is not None and body.older_than_days < 1 and not has_window:
        raise HTTPException(status_code=400, detail="older_than_days must be >= 1")
    # Mirror the CLI: the implicit 90-day cutoff only applies to a truly bare
    # prune. Any attribute filter suppresses it unless older_than_days was
    # explicitly sent.
    attr_filters_set = any(
        getattr(body, f) is not None for f in _PRUNE_STR_FILTERS + _PRUNE_NUM_FILTERS)
    effective_older_than = body.older_than_days
    if has_window or (attr_filters_set and "older_than_days" not in body.model_fields_set):
        effective_older_than = None
    return effective_older_than, body.source or None, dict(
        started_before=body.started_before, started_after=body.started_after,
        archived=None if body.include_archived else False,
        **{f: (getattr(body, f) or None) for f in _PRUNE_STR_FILTERS if f != "source"},
        **{f: getattr(body, f) for f in _PRUNE_NUM_FILTERS})


def _prune_sessions(body: SessionPrune):
    """Delete ended sessions matching filters (mirrors `hermes sessions prune`)."""
    from hermes_cli.config import get_hermes_home
    effective_older_than, source, fields = _prune_plan(body)
    profile_home = _cron_profile_home(body.profile)[1] if body.profile else get_hermes_home()
    with _profile_store(body.profile, read_only=body.dry_run) as store:
        criteria = PruneCriteria(**fields)
        skipped_open = store.maintenance.count_open_prune_matches(effective_older_than, source, criteria=criteria)
        if body.dry_run:
            # Same whole-lineage selection prune_sessions applies, so the preview lists what it deletes.
            rows = store.maintenance.list_prune_candidates(
                effective_older_than, source, criteria=criteria, whole_lineages=True)
            return {
                "ok": True,
                "removed": 0,
                "matched": len(rows),
                "skipped_open": skipped_open,
                # Rows are ordered by last activity, not creation time.
                "oldest_last_active": rows[0].last_active if rows else None,
                "newest_last_active": rows[-1].last_active if rows else None,
                "oldest_started_at": min(r.started_at for r in rows) if rows else None,
                "newest_started_at": max(r.started_at for r in rows) if rows else None,
                "sessions": [{k: getattr(r, "session_id" if k == "id" else k) for k in _PRUNE_ROW_KEYS}
                             for r in rows]}
        sessions_dir = profile_home / "sessions"
        outcome = prune_with_cleanup(
            store, store.scope.profile_dir, sessions_dir if sessions_dir.exists() else None,
            effective_older_than, source, criteria=criteria, exclude_active_write_guards=True,
            media_root=_media_root())
        return {"ok": True, "removed": outcome.count, "skipped_open": skipped_open}


def _csv(value: Optional[str]) -> list[str]:
    """Split a comma-separated query param into stripped, non-empty items."""
    return [s.strip() for s in (value or "").split(",") if s.strip()]


def _is_active(row: dict, now: float) -> bool:
    last_active = row["last_active"] if "last_active" in row else row.get("started_at")
    return session_is_active(row.get("ended_at"), last_active, now)


def _encode_conditional_list(payload: dict) -> tuple[bytes, str]:
    """Serialize a list payload to compact UTF-8 JSON bytes and its raw SHA-256 hex digest.

    Encoded identically to FastAPI's default JSON response (trying ``json.dumps`` directly
    for plain-JSON payloads and falling back to ``jsonable_encoder`` only on ``TypeError``).
    Storing the raw digest without the ``-gzip`` suffix lets one cached encoding serve both
    compressed and identity callers.
    """
    try:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":"))
    except TypeError:
        encoded = ""
    # jsonable_encoder defaults to sqlalchemy_safe=True and strips dict keys starting with "_sa".
    # Scan the encoded text in C; fall back only when `"_sa` appears (matches nested keys verbatim).
    if not encoded or '"_sa' in encoded:
        encoded = json.dumps(jsonable_encoder(payload), ensure_ascii=False, allow_nan=False,
                             indent=None, separators=(",", ":"))
    body = encoded.encode("utf-8")
    return body, hashlib.sha256(body).hexdigest()


def _conditional_response_from_encoded(request: Optional[Request], body: bytes, digest: str) -> Response:
    """Build a 200 or 304 response from pre-encoded bytes and their SHA-256 hex digest."""
    minimum = request.scope.get("hermes.gzip_minimum") if request is not None else None
    variant = "-gzip" if minimum is not None and len(body) >= minimum else ""
    etag = f'"{digest}{variant}"'
    headers = {"ETag": etag, "Cache-Control": "no-cache"}

    if _if_none_match_hits(request, etag):
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})

    return Response(content=body, media_type="application/json", headers=headers)


def _conditional_list_response(request: Optional[Request], payload: dict) -> Response:
    """Serialize a list payload with a content ETag; honor If-None-Match (#165247).

    A reconnect refreshes session lists even when nothing moved. The ETag covers
    the EXACT response bytes — every volatile field (rows, totals, ``is_active``,
    storage flags) is inside the hashed body, so a 304 can never hide a change —
    and a matching conditional GET answers 304 with no body: zero JSON crosses
    the wire and the client keeps its list.

    ``no-cache`` (store, but always revalidate) is the deliberate pairing: this
    is private per-profile state that any session mutation can change, so a
    heuristic browser freshness window is wrong for it, while revalidation with
    the saved ETag is exactly the cheap path this route offers. The body is
    encoded exactly as FastAPI's default JSON response would encode it.
    """
    body, etag = _encode_conditional_list(payload)
    return _conditional_response_from_encoded(request, body, etag)


def _if_none_match_hits(request: Optional[Request], etag: str) -> bool:
    """RFC 9110 If-None-Match: ``*`` always hits; otherwise any listed
    entity-tag matching our current one hits (weak comparison, so ``W/`` is ignored)."""
    header = request.headers.get("if-none-match") if request is not None else None

    if not header:
        return False

    if header.strip() == "*":
        return True

    return any(token.strip().removeprefix("W/") == etag for token in header.split(","))


@contextlib.contextmanager
def _profile_store(profile: Optional[str], *, read_only: bool):
    """The profile's storage interface handle (a reader when ``read_only``), closed on exit."""
    store = _open_session_db_for_profile(profile, read_only=read_only)
    try:
        yield store
    finally:
        store.close()


def _media_root() -> str:
    """The retained media root a delete's retired admissions are checked against."""
    from gateway.session_ingress_media import native_inputs_root

    return str(native_inputs_root())


async def _write_or_hand_to_owner(profile: Optional[str], fn: Callable, owner_params: dict):
    """``fn(store)`` under the exclusive owner lock, or *owner_params* run by the gateway owning the
    home (``_maintain_via_gateway_owner``): ``(via_owner, result)``."""
    def run():
        with _profile_store(profile, read_only=False) as store:
            return fn(store)
    from hermes_cli.web_server_sessions import _maintain_via_gateway_owner
    return await _maintain_via_gateway_owner(profile, owner_params, run)


def _with_db(profile: Optional[str], fn: Callable, *, read_only: bool):
    """Open the profile's storage interface handle, run ``fn(store)``, always close."""
    def run():
        with _profile_store(profile, read_only=read_only) as store:
            return fn(store)
    if read_only:
        return run()
    from hermes_cli.web_server_sessions import _with_session_maintenance
    return _with_session_maintenance(profile, run)


# One background backfill at a time, never on a request: a damaged segment's first read is served by
# the unindexed path and only queues its heal; the segments queued or running now, by home.
_DISPLAY_INDEX_HEALER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="display-index-heal")
_DISPLAY_INDEX_HEALS: dict[tuple[str, str], asyncio.Future] = {}


def _owner_stopping(authority) -> bool:
    return bool(getattr(authority, "retiring", False) or getattr(authority, "_stopping", False))


def _heal_display_index(authority, profile: Optional[str], home: Path, segment: str) -> None:
    """Backfill *segment*'s missing display slots (``ensure_display_index``, the write the gateway's
    ``session.transcript`` makes) so its pages stop scanning the whole session: on the live owner's own
    store when this process's gateway serves the home, else under this heal's own maintenance
    reservation, held for the whole write (a home anyone else holds raises ``OwnershipConflict``)."""
    from gateway.runtime_ownership import exclusive_maintenance
    if authority is not None:
        if not _owner_stopping(authority):  # queued before the owner stopped, reached after: skipped
            from gateway.session_persistence import authority_persistence
            authority_persistence(authority).messages.ensure_display_index(segment)
        return
    with exclusive_maintenance([home]):
        with _profile_store(profile, read_only=False) as store:
            store.messages.ensure_display_index(segment)


async def _run_display_index_heal(authority, profile: Optional[str], home: Path, segment: str) -> None:
    from gateway.runtime_ownership import OwnershipConflict
    # ``submit`` queues the work before it starts a worker thread, so one whose thread failed to start
    # stays queued and a later submission's worker would run it untracked: it runs only once its own
    # submission returned. The request's profile scope travels with it (``_profile_store(None)``).
    submitted, decided, run = [], threading.Event(), contextvars.copy_context().run

    def heal() -> None:
        decided.wait()
        if submitted:
            run(_heal_display_index, authority, profile, home, segment)
    try:
        try:
            pending = asyncio.get_running_loop().run_in_executor(_DISPLAY_INDEX_HEALER, heal)
            submitted.append(True)
        finally:
            decided.set()
        await pending
    except OwnershipConflict:
        pass  # held elsewhere: pages read the unindexed path until that holder backfills it
    except (PersistenceError, OSError, sqlite3.Error, RuntimeError):  # contention, an unreadable lock, no thread
        _log.debug("display index backfill of %s skipped", segment, exc_info=True)


def _queue_display_index_heal(request: Optional[Request], profile: Optional[str], home: Path, segment: str) -> None:
    """Queue *segment*'s backfill unless it is already queued (on the event loop, so this check and an
    owner's stop never interleave). When this process's gateway serves *home* the heal is that owner's
    tracked work (``track_mutation``): its retirement and shutdown wait for it before the store closes or
    the reservation is released, and a stopping owner queues none. Any failure leaves the unindexed path."""
    from gateway.session_authorities import authority_for_home
    from gateway.session_runtime_workers import track_mutation
    key = (str(home), segment)
    runner = None if request is None else getattr(request.app.state, "gateway_runner", None)
    authority = None if runner is None else authority_for_home(runner, home)
    if key in _DISPLAY_INDEX_HEALS or (authority is not None and _owner_stopping(authority)):
        return
    heal = _run_display_index_heal(authority, profile, home, segment)
    task = asyncio.ensure_future(heal) if authority is None else track_mutation(authority, heal)
    _DISPLAY_INDEX_HEALS[key] = task
    task.add_done_callback(lambda _done: _DISPLAY_INDEX_HEALS.pop(key, None))


# Transcript reads (a page, a prompt window, the timeline, one message) scale with the chat, not the
# request: a long compaction lineage can still cost seconds, and on the loop's default executor a few of
# them in flight held every other endpoint's ``asyncio.to_thread`` call (status, profiles, config) behind
# them (#164919). Their own pool bounds that to transcript reads; a pool thread starts on first use.
_TRANSCRIPT_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="transcript-read")


async def _on_transcript_pool(fn: Callable, *args, **kwargs):
    """``fn(*args, **kwargs)`` on the transcript pool, in this request's context (its profile scope), as
    ``asyncio.to_thread`` would run it on the default executor."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        _TRANSCRIPT_POOL, functools.partial(context.run, fn, *args, **kwargs))


def _serving_profile(profile: Optional[str]) -> str:
    """The profile name rows are stamped with: the requested one, else the
    serving process's own — so default-profile rows never circulate unowned."""
    return _cron_profile_home(profile)[0] if profile else _cron_default_profile()


def _resolve_session_id(store, session_id: str) -> Optional[str]:
    """Resolve *session_id*; a corrupt store (prefix scan raises "malformed") is
    reported as 503 with the actual problem instead of a misleading 404."""
    try:
        return store.sessions.resolve_id(session_id)
    except CorruptStoreError as exc:
        if isinstance(exc.__cause__, sqlite3.DatabaseError) and not is_malformed_db_error(exc.__cause__):
            raise
        _log.error("state.db is corrupt while resolving session %s: %s", session_id, exc)
        raise HTTPException(
            status_code=503,
            detail=(
                "Session store is corrupt (database disk image is malformed). "
                "Sessions cannot be read until it is repaired — run "
                "`hermes doctor` for diagnosis."),
        ) from exc
    except StoreReplaced:
        # Same 503 payload as the analytics reads (#110054).
        with corrupt_store_as_status(store_location(store.scope)):
            raise


_SESSIONS_LIST_CACHE_TTL_S = 5.0
_SESSIONS_LIST_CACHE_MAX = 64
_sessions_list_cache_lock = threading.Lock()
_sessions_list_cache: OrderedDict[tuple, tuple[float, tuple, bytes, str]] = OrderedDict()


def _stat_sig(path: Path) -> Optional[tuple[int, int, int, int, int]]:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _sessions_list_fingerprint(db_path: Path, home: Path, row_profile: str) -> Optional[tuple]:
    from hermes_cli import web_server_sessions as _wss

    if (
        _open_session_db_for_profile is not _DEFAULT_OPEN_SESSION_DB_FOR_PROFILE
        or _wss._open_session_db_for_profile is not _DEFAULT_WSS_OPEN_DB
        or _session_rows is not _DEFAULT_SESSION_ROWS
        or _session_count is not _DEFAULT_SESSION_COUNT
        or subagent_listing_scope is not _DEFAULT_SUBAGENT_LISTING_SCOPE
        or storage_health is not _DEFAULT_STORAGE_HEALTH
    ):
        return None
    db_sig = _stat_sig(db_path)
    if db_sig is None:
        return None
    wal_sig = _stat_sig(Path(f"{db_path}-wal"))
    if wal_sig is not None and wal_sig[2] == 0:
        wal_sig = None
    health = storage_health(profile_scope(home=home))
    return (
        str(db_path),
        row_profile,
        db_sig,
        wal_sig,
        _stat_sig(home / "config.yaml"),
        health.storage_state().value,
    )


from hermes_cli import web_server_sessions as _wss_init
_DEFAULT_WSS_OPEN_DB = _wss_init._open_session_db_for_profile
_DEFAULT_OPEN_SESSION_DB_FOR_PROFILE = _open_session_db_for_profile
_DEFAULT_SESSION_ROWS = _session_rows
_DEFAULT_SESSION_COUNT = _session_count
_DEFAULT_SUBAGENT_LISTING_SCOPE = subagent_listing_scope
_DEFAULT_STORAGE_HEALTH = storage_health


# ``le=100`` on limit: an unbounded limit lets one request drag every session
# row (plus correlated-subquery preview work) out of SQLite in a single hit.
@list_router.get("/api/sessions")
def get_sessions(
    request: Request,
    limit: int = Query(20, ge=0, le=100), offset: int = Query(0, ge=0), min_messages: int = 0,
    archived: str = "exclude", order: str = "created", source: str | None = None, sources: str | None = None,
    exclude_sources: str | None = None, cwd_prefix: str | None = None, full: bool = False,
    profile: Optional[str] = None, include_internal: bool = False):
    """List sessions.

    ``order=recent`` sorts by latest activity across the compression chain, so
    a long-running chat stays on page one after it auto-compresses onto a fresh
    id.  Rows omit ``system_prompt`` / ``model_config`` unless ``full=1``.

    One-shot (never pinned, titled or continued), kanban and tool runs are left out unless
    ``source``/``sources`` names one or ``include_internal=1`` asks for every source.
    ``archived=only`` keeps them: that list is where a run is restored or deleted.
    """
    if archived not in ("exclude", "only", "include"):
        raise HTTPException(
            status_code=400, detail="archived must be one of: exclude, only, include")
    if order not in ("created", "recent"):
        raise HTTPException(status_code=400, detail="order must be one of: created, recent")
    profile_name = _cron_profile_home(profile)[0] if profile else None
    row_profile = profile_name or _cron_default_profile()
    db_path = _session_db_path_for_profile(profile)
    home = db_path.parent
    fp = _sessions_list_fingerprint(db_path, home, row_profile)
    cache_key = (
        str(db_path), row_profile, limit, offset, min_messages, archived, order,
        source, sources, exclude_sources, cwd_prefix, full, include_internal,
    )
    if fp is not None:
        now_wall = time.time()
        with _sessions_list_cache_lock:
            entry = _sessions_list_cache.get(cache_key)
            if entry is not None and now_wall < entry[0] and entry[1] == fp:
                _sessions_list_cache.move_to_end(cache_key)
                return _conditional_response_from_encoded(request, entry[2], entry[3])
    try:
        store = _open_session_db_for_profile(profile, read_only=True)
        try:
            min_message_count = max(0, min_messages)
            archived_only = archived == "only"
            include_archived = archived == "include"
            # Source scoping: the desktop splits recents (exclude=cron) from
            # the cron-jobs section (source=cron) into two independent lists.
            source_list = _csv(sources)
            include_subagents, exclude_list = subagent_listing_scope(
                home, source=source or None, sources=source_list or None,
                exclude_sources=_csv(exclude_sources) or None)
            # After the subagent scope: it reads an empty exclusion list as the recents shape.
            hide_runs = not (source or source_list or include_internal or archived_only)
            if hide_runs:
                exclude_list = hide_internal_sources(exclude_list, chosen=bool(_csv(exclude_sources)))
            scope = dict(
                source=source or None, sources=source_list or None,
                exclude_sources=exclude_list or None, cwd_prefix=(cwd_prefix or None),
                min_message_count=min_message_count, include_archived=include_archived,
                archived_only=archived_only, include_subagents=include_subagents, exclude_oneshot_runs=hide_runs)
            sessions = _session_rows(
                store,
                limit=limit,
                offset=offset,
                order_by_last_active=order == "recent",
                # Skip the system_prompt blob inside SQLite too (pairs with
                # _strip_session_list_rows below).
                compact_rows=not full,
                include_pinned=True,
                **scope)
            total = _session_count(store, **scope)
            now = time.time()
            expires_at = now + _SESSIONS_LIST_CACHE_TTL_S
            for s in sessions:
                s["is_active"] = _is_active(s, now)
                if s["is_active"]:
                    expires_at = min(expires_at, s.get("last_active", s.get("started_at")) + ACTIVE_WINDOW_S)
                drop_dead_turn_clock(s)
                s["profile"] = row_profile
                s["is_default_profile"] = row_profile == "default"
                # SQLite stores the flags as 0/1; expose real JSON booleans.
                s["archived"] = bool(s.get("archived"))
                s["pinned"] = bool(s.get("pinned"))
            if not full:
                _strip_session_list_rows(sessions)
            # ``storage`` tells an empty page apart from an unreadable store (#72046); same
            # ``{profile: "corrupt"}`` shape as the /api/profiles/sessions* lists.
            health = storage_health(profile_scope(home=home))
            storage = {row_profile: StorageState.CORRUPT.value} if health.storage_state() is StorageState.CORRUPT else {}
            body, etag = _encode_conditional_list(
                {"sessions": sessions, "total": total, "limit": limit, "offset": offset,
                 "storage": storage}
            )
            if fp is not None:
                with _sessions_list_cache_lock:
                    _sessions_list_cache[cache_key] = (expires_at, fp, body, etag)
                    _sessions_list_cache.move_to_end(cache_key)
                    while len(_sessions_list_cache) > _SESSIONS_LIST_CACHE_MAX:
                        _sessions_list_cache.popitem(last=False)
            return _conditional_response_from_encoded(request, body, etag)
        finally:
            store.close()
    except HTTPException:
        raise
    except StoreReplaced as exc:
        # RuntimeError family, not sqlite3: same 503 payload as the analytics reads (#110054).
        raise corrupt_store_status(_session_db_path_for_profile(profile), exc) from exc
    except PersistenceError as exc:
        cause = exc.__cause__ if isinstance(exc.__cause__, sqlite3.Error) else None
        if is_transient_store_error(exc) or isinstance(cause, sqlite3.OperationalError):
            _log.exception("GET /api/sessions failed")
            # 503, not 500: the store is busy, not gone — the desktop keeps its
            # sidebar instead of reading a 500 as an authoritative empty list.
            transient = is_transient_store_error(exc)
            raise HTTPException(
                status_code=503 if transient else 500,
                detail=(
                    "Session store is busy (disk I/O or lock). Retry; the list was not cleared."
                    if transient
                    else "Internal server error"),
            ) from exc
        # A damaged store is unavailable, not empty and not an internal error (#72046). Damage SQLite scopes to
        # the search index counts only when it reads as a malformed image.
        db_path = _session_db_path_for_profile(profile)
        if not (isinstance(exc, CorruptStoreError) and (
                cause is None or not isinstance(exc, SearchIndexCorrupt) or is_malformed_db_error(cause))):
            _log.exception("GET /api/sessions failed")
            raise HTTPException(status_code=500, detail="Internal server error") from exc
        _log.error("GET /api/sessions: state.db at %s is corrupt: %s", db_path, exc)
        raise HTTPException(status_code=503, detail=dict(CORRUPT_STORE_DETAIL)) from exc
    except Exception:
        _log.exception("GET /api/sessions failed")
        raise HTTPException(status_code=500, detail="Internal server error")


@search_router.get("/api/sessions/search")
async def search_sessions(
    q: str = "", limit: int = 20, profile: Optional[str] = None, source: str | None = None,
    sources: str | None = None, exclude_sources: str | None = None):
    """Search sessions by ID (first) plus FTS5 message content.

    Results are deduped by compression lineage, not raw ``session_id``:
    auto-compression rotates a chat onto a fresh id and leaves the old segment
    in the FTS index.  Branches also use ``parent_session_id`` but are real
    alternate conversations — they are NOT collapsed into the parent.
    """
    if not q or not q.strip():
        return {"results": []}
    with http_failure("GET /api/sessions/search failed", 500, detail="Search failed"):
        row_profile = _serving_profile(profile)

        def _search(store):
            safe_limit = max(1, min(int(limit or 20), 100))
            source_filter = source or None
            source_list = _csv(sources)
            include_sources = [source_filter] if source_filter else (source_list or None)
            exclude_list = _csv(exclude_sources)
            now = time.time()

            def get_session(sid):
                try:
                    return store.sessions.get(sid)
                except Exception:
                    return None

            # Walk parent_session_id to the compression root, memoized per
            # chain; stops at branch/delegate edges (those stay searchable).
            root_cache: dict = {}

            def compression_root(session_id: str) -> str:
                chain, cur, root = [], session_id, session_id
                while cur and cur not in chain:  # ``not in chain`` guards parent cycles
                    if cur in root_cache:
                        root = root_cache[cur]
                        break
                    chain.append(cur)
                    s = get_session(cur)
                    parent = s.parent_session_id if s is not None else None
                    parent_session = get_session(parent) if parent else None
                    if not parent_session or not continues_by_compression(s, parent_session):
                        root = cur
                        break
                    cur = parent
                for node in chain:
                    root_cache[node] = root
                return root

            tip_cache: dict = {}

            def lineage_tip(session_id: str) -> str:
                # Resolve the tip from the MATCHED id, never from the lineage
                # root: the forward chain walk is defensively bounded, so a
                # lineage deeper than the bound truncates to a stale mid id
                # when started at the root. Resuming from the matched id is
                # what the CLI does and always reaches the live tip (#125041).
                if session_id not in tip_cache:
                    try:
                        tip_cache[session_id] = store.lineage.tip(session_id)
                    except Exception:
                        tip_cache[session_id] = session_id
                return tip_cache[session_id]

            # One keyspace for id-hits and content-hits, keyed by the tip that is shown: segments that reach
            # another tip stay listed. First hit wins, and ID matches run first.
            seen: dict = {}

            def add_lineage_result(raw_sid: str, payload: dict) -> None:
                if not raw_sid:
                    return
                sid = lineage_tip(raw_sid)
                if sid in seen or len(seen) >= safe_limit:
                    return
                root = compression_root(raw_sid)
                end = root
                for _ in range(100):  # one walk is bounded; a deep chain takes several
                    if end == sid or end == (end := lineage_tip(end)):
                        break
                if end != sid:
                    root = sid  # clients key rows by it, so a segment the root does not reach is its own
                payload = dict(payload)
                payload["session_id"] = sid
                payload["lineage_root"] = root
                payload["profile"] = row_profile
                payload["is_default_profile"] = row_profile == "default"
                try:
                    entry = store.sessions.summary(sid)
                except Exception:
                    entry = None
                if entry:
                    row = entry.session
                    last_active = entry.last_active or row.started_at
                    payload.update({
                        "id": row.session_id or sid,
                        "source": row.source,
                        "created_source": row.created_source,
                        "model": row.model,
                        "title": row.title,
                        "started_at": row.started_at,
                        "ended_at": row.ended_at,
                        "last_active": last_active,
                        "is_active": (
                            row.ended_at is None and (now - (last_active or 0)) < 300),
                        "message_count": row.message_count or 0,
                        "tool_call_count": row.tool_call_count or 0,
                        "input_tokens": row.input_tokens or 0,
                        "output_tokens": row.output_tokens or 0,
                        "preview": entry.preview or None,
                        "parent_session_id": row.parent_session_id,
                        "profile": _serving_profile(profile),
                        "archived": row.archived})
                else:
                    payload["id"] = sid
                seen[sid] = payload

            def hit_payload(snippet: str, role, source, model, session_started, last_active=None) -> dict:
                # `last_active` rides only on id-match rows (sessions table); FTS
                # hits have no row recency and leave it null so the desktop can
                # fall back to session_started instead of inventing one.
                return {
                    "snippet": snippet, "role": role, "source": source,
                    "model": model, "session_started": session_started,
                    "last_active": last_active}

            # Direct ID matches first (pasted ids never appear in message text).
            for entry in store.sessions.search_by_id(
                q, limit=safe_limit, include_archived=True, sources=include_sources,
                exclude_sources=exclude_list):
                row = entry.session
                sid = row.session_id
                preview = entry.preview.strip()
                snippet = preview or f"Session ID: {sid}"
                add_lineage_result(sid, hit_payload(
                    snippet, None, row.source, row.model, row.started_at, entry.last_active))

            # Prefix wildcards so partial words match ("nimb" -> "nimb*");
            # quoted phrases and existing wildcards are kept as-is. The star would hide a closing full stop or backtick.
            prefix_query = " ".join(
                tok if tok.startswith('"') or tok.endswith("*") else tok + "*"
                for tok in re.findall(r'"[^"]*"|\S+', q.replace("`", " ").strip().rstrip(". ")))
            # Over-fetch so lineage dedup can still surface `limit` distinct
            # conversations when several hits collapse onto one root.
            matches = store.search.search_messages(
                prefix_query, source_filter=include_sources,
                exclude_sources=exclude_list or None, limit=max(safe_limit * 5, 50),
                fields=("session_id", "role", "snippet", "source", "model", "session_started"))
            for m in matches:
                if len(seen) >= safe_limit:
                    break
                add_lineage_result(
                    m.session_id,
                    hit_payload(m.snippet, m.role, m.source, m.model, m.session_started))

            # Title matches fill any remaining slots (#66242): the FTS index
            # only covers message content, so a term that lives solely in a
            # manually-set sessions.title would otherwise return nothing. The
            # DB layer already knows how to LIKE-match titles across the whole
            # compression chain (the listing's ``search_text``, the same
            # helper the sidebar listing uses), so reuse it rather than adding
            # a second title query path here. Best-effort: an old/odd store
            # that rejects the call just skips the lane.
            if len(seen) < safe_limit:
                try:
                    title_rows = store.sessions.list_sessions(
                        SessionQuery(search_text=q.strip(), include_archived=True, order=SessionOrder.LAST_ACTIVE,
                                     sources=tuple(include_sources) if include_sources else None,
                                     exclude_sources=tuple(exclude_list)),
                        SessionWindow(limit=safe_limit))
                except Exception:  # health: allow BLE001 -- best-effort supplement lane: an old/odd store that rejects the search_query read must not fail the id+content results already collected
                    _log.debug("Title-match supplement skipped for %r", q[: 200])
                    title_rows = []
                for entry in title_rows:
                    if len(seen) >= safe_limit:
                        break
                    row = entry.session
                    sid = row.session_id
                    if not sid:
                        continue
                    preview = entry.preview.strip()
                    add_lineage_result(
                        sid, hit_payload(preview or f"Session title matched: {q.strip()}",
                                         None, row.source, row.model, row.started_at, entry.last_active))
            return {"results": list(seen.values())}

        # FTS over a large state.db is the slowest read here; keep it (and the uninitialized-store
        # stat fallback) off the event loop (#60747). A profile whose gateway has never run yet has
        # no state.db at all — treat that as zero matches rather than failing search with a 503.
        def _run_search():
            try:
                return _with_db(profile, _search, read_only=True)
            except HTTPException as exc:
                if exc.status_code == 503:
                    try:
                        db_path = _session_db_path_for_profile(profile)
                        empty = db_path is not None and db_path.stat().st_size == 0
                    except FileNotFoundError:
                        empty = True
                    except (OSError, HTTPException):
                        empty = False
                    if empty:
                        return {"results": []}
                raise

        return await asyncio.to_thread(_run_search)


@manage_router.post("/api/sessions/bulk-delete")
async def bulk_delete_sessions_endpoint(body: BulkDeleteSessions):
    """Delete every session in ``body.ids`` in one transaction (POST: many
    clients refuse a DELETE body).

    Per ``SessionRepository.delete_many``: unknown ids are skipped (``deleted``
    reports what really happened), children are orphaned, active/archived rows
    ARE deleted (hand-picked), on-disk cleanup is left to the next prune.

    Compression chains are deleted whole: the sessions list shows one row per
    logical conversation carrying the chain *tip's* id, so deleting only that
    row would leave the root to resurface as the previous chain link on the
    next reload (#57543). ``deleted`` still counts the selected rows, not the
    expanded chain links.
    """
    # Hard cap so a runaway selection can't lock the writer for long.
    if len(body.ids) > 500:
        raise HTTPException(status_code=400, detail="ids must contain at most 500 entries")
    profile = destructive_profile(body.profile, "POST /api/sessions/bulk-delete")

    def _delete(store):
        from session_retention import after_sessions_removed

        unique_ids = list({sid for sid in body.ids or () if isinstance(sid, str) and sid})
        if not unique_ids:
            return 0, []
        outcome = store.sessions.delete_many(
            body.ids, skip_guarded=True, include_compression_chain=True, media_root=_media_root())
        after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason="delete",
                               primary=unique_ids[0] if len(unique_ids) == 1 else None)
        return outcome.deleted, list(outcome.skipped_guarded)

    # skipped: rows a live turn/compression still owns; the UI must keep them listed
    ids = [sid for sid in body.ids or () if isinstance(sid, str) and sid]
    via_owner, result = await _write_or_hand_to_owner(profile, _delete, {"ids": ids})
    deleted, skipped = (result["deleted"], result.get("skipped_ids") or []) if via_owner else result
    return {"ok": True, "deleted": deleted, "skipped_active": skipped}


@manage_router.post("/api/sessions/import")
async def import_sessions_endpoint(request: Request):
    """Import sessions exported from the dashboard or CLI (session rows only —
    ``/api/ops/import`` restores a whole backup archive)."""
    try:
        raw_body = await _read_session_import_body(request)
        body = SessionImport.model_validate_json(raw_body)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid session import payload") from exc

    from hermes_cli.web_server_sessions import _mutate_session_request
    anchor = body.sessions[0].get('id', '') if body.sessions else ''
    return await _mutate_session_request(request, body.profile, anchor,
        request_id=body.request_id, expected_revision=body.expected_revision,
        operation='import', payload={'sessions': body.sessions})


_SESSION_SUMMARY_CACHE_LOCK = threading.Lock()
_SESSION_SUMMARY_CACHE_TTL_S = 3.0
_SESSION_SUMMARY_CACHE_MAX = 16
_SESSION_EMPTY_COUNT_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}
_SESSION_STATS_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}


def _session_db_sig(db_path: str) -> tuple[Any, ...]:
    def _st(p: str):
        try:
            st = os.stat(p)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None
    return (db_path, _st(db_path), _st(db_path + "-wal"), id(_open_session_db_for_profile._resolve()))


@manage_router.get("/api/sessions/empty/count")
async def count_empty_sessions_endpoint(profile: Optional[str] = None, request: Request = None):
    """Count of empty, ended, non-archived sessions (the "Delete empty (N)" button)."""
    db_path = ""
    if request is not None:
        try:
            db_path = str(_session_db_path_for_profile(profile) or "")
        except (OSError, RuntimeError, ValueError, TypeError):
            db_path = ""
        if db_path:
            fp = _session_db_sig(db_path)
            cache_key = (db_path, (profile or "").strip())
            now = time.monotonic()
            with _SESSION_SUMMARY_CACHE_LOCK:
                cached = _SESSION_EMPTY_COUNT_CACHE.get(cache_key)
            if cached is not None and (now - cached[1]) < _SESSION_SUMMARY_CACHE_TTL_S and cached[0] == fp:
                return _conditional_response_from_encoded(request, cached[2], cached[3])

    count = await asyncio.to_thread(
        _with_db, profile, lambda store: store.sessions.count_empty(), read_only=True)
    payload = {"count": count}
    if request is None:
        return payload
    body, etag = _encode_conditional_list(payload)
    if db_path:
        with _SESSION_SUMMARY_CACHE_LOCK:
            if len(_SESSION_EMPTY_COUNT_CACHE) >= _SESSION_SUMMARY_CACHE_MAX:
                _SESSION_EMPTY_COUNT_CACHE.clear()
            _SESSION_EMPTY_COUNT_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


@manage_router.delete("/api/sessions/empty")
async def delete_empty_sessions_endpoint(profile: Optional[str] = None):
    """Delete every empty, ended, non-archived session in one transaction.

    "Empty" means NO ``messages`` rows at all — a rewound/compacted chat reads
    ``message_count == 0`` while its soft-archived rows are the only transcript
    copy (see ``SessionRepository.delete_empty``).

    * Active sessions are skipped (``ended_at IS NULL``) so a live agent isn't yanked mid-handshake. *
    Archived sessions are skipped — the user explicitly chose to keep those rows. * Children of deleted
    parents are orphaned, not cascade-deleted. See #95868.
    """
    profile = destructive_profile(profile, "DELETE /api/sessions/empty")

    def _delete_empty(store):
        from session_retention import after_sessions_removed

        removed = store.sessions.delete_empty(media_root=_media_root())
        after_sessions_removed(store, store.scope.profile_dir, removed, reason="empty_sweep",
                               sessions_dir=_session_files_dir(profile))
        return len(removed)

    via_owner, deleted = await _write_or_hand_to_owner(profile, _delete_empty, {"empty": True})
    with _SESSION_SUMMARY_CACHE_LOCK:
        _SESSION_EMPTY_COUNT_CACHE.clear()
        _SESSION_STATS_CACHE.clear()
    return {"ok": True, "deleted": deleted["deleted"] if via_owner else deleted}


@manage_router.get("/api/sessions/stats")
async def get_session_stats(profile: Optional[str] = None, request: Request = None):
    """Session-store statistics (mirrors `hermes sessions stats`)."""
    db_path = ""
    if request is not None:
        try:
            db_path = str(_session_db_path_for_profile(profile) or "")
        except (OSError, RuntimeError, ValueError, TypeError):
            db_path = ""
        if db_path:
            fp = _session_db_sig(db_path)
            cache_key = (db_path, (profile or "").strip())
            now = time.monotonic()
            with _SESSION_SUMMARY_CACHE_LOCK:
                cached = _SESSION_STATS_CACHE.get(cache_key)
            if cached is not None and (now - cached[1]) < _SESSION_SUMMARY_CACHE_TTL_S and cached[0] == fp:
                return _conditional_response_from_encoded(request, cached[2], cached[3])

    def _stats(store):
        count = store.sessions.count_sessions
        out = {
            # exclude_children=True: the dashboard Sessions page pairs these counts with
            # listing rows, which collapse compression chains to one row carrying
            # the tip's id — the raw row count is inflated by the hidden chain links (#54298).
            "total": count(SessionCountQuery(include_archived=True, exclude_children=True)),
            "active_store": count(SessionCountQuery(include_archived=False, exclude_children=True)),
            "archived": count(SessionCountQuery(archived_only=True, exclude_children=True)),
            "messages": store.messages.count_all(),
            "by_source": {}}
        try:
            out["by_source"] = dict(store.sessions.count_by_source(
                include_archived=True, exclude_children=True))
        except Exception:
            pass
        return out

    payload = await asyncio.to_thread(_with_db, profile, _stats, read_only=True)
    if request is None:
        return payload
    body, etag = _encode_conditional_list(payload)
    if db_path:
        with _SESSION_SUMMARY_CACHE_LOCK:
            if len(_SESSION_STATS_CACHE) >= _SESSION_SUMMARY_CACHE_MAX:
                _SESSION_STATS_CACHE.clear()
            _SESSION_STATS_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


@manage_router.get("/api/sessions/{session_id}")
async def get_session_detail(session_id: str, profile: Optional[str] = None, request: Request = None):  # type: ignore[assignment]  # None when awaited in-process
    def _detail(store):
        sid = _resolve_session_id(store, session_id)
        entry = store.sessions.summary(sid) if sid and hasattr(store.sessions, "summary") else None
        if entry is not None:
            session = entry.as_list_row()
            # Unprojected, so say here what the listing says: this parent is the segment the chat was
            # compacted from. Desktop otherwise reads it as a branch.
            if store.lineage.is_compression_child(entry.session):
                session["continuation_kind"] = "compression"
            session["is_active"] = _is_active(session, time.time())
            drop_dead_turn_clock(session)
        else:
            record = store.sessions.get(sid) if sid else None
            if record is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND)
            session = record.as_session_row()
        # Always stamp the owner: unowned default-profile rows made multi-profile
        # clients resolve them to whichever gateway happened to be active.
        session["profile"] = _serving_profile(profile)
        session["is_default_profile"] = session["profile"] == "default"
        # Single-row delta refreshes need the same live-turn signal as projects.tree
        # so mid-turn deltas keep a separate-process turn in Working and end-of-turn
        # deltas clear it immediately instead of falling back to the 300s is_active window.
        from tui_gateway.project_tree_paging import session_is_running_for_home

        session["is_running"] = session_is_running_for_home(
            session, str(_history_profile_home(profile)), persistence=store
        )
        # A cron run's liveness is scheduler ownership, not the 300s activity
        # window (#88443): a run inside a long tool call is still owned. A
        # unified-runtime run's local id names no job, so stamp its identity first.
        from hermes_cli.web_routers.cron import cron_run_scheduler_owned

        if session.get("source") == "cron" and (identity := store.sessions.cron_run_identity(sid)) is not None:
            session.update(cron_job_id=identity.cron_job_id, cron_execution_id=identity.cron_execution_id)
        owned = cron_run_scheduler_owned(session, profile)
        if owned is not None:
            session["scheduler_owned"] = owned
        return session

    def _detail_with_repo_root():
        session = _with_db(profile, _detail, read_only=True)
        if str(session.get("source") or "").strip().lower() == "subagent":
            from hermes_cli.session_listing import show_subagent_sessions

            session["show_subagents"] = bool(show_subagent_sessions(_history_profile_home(profile)))
        cwd = (session.get("cwd") or "").strip()
        if cwd and "\x00" not in cwd and os.path.isabs(cwd):
            # Mirror `tui_gateway/project_tree.py:_session_repo_root` outside the
            # SQLite connection so single-row S5 delta reads on linked worktrees
            # carry the common repo root even when SQLite `git_repo_root` is NULL.
            info = git_probe.resolve(cwd)
            if info and info.get("repo_root"):
                session["git_repo_root"] = info["repo_root"]
        return session

    detail = await asyncio.to_thread(_detail_with_repo_root)
    return detail if request is None else await asyncio.to_thread(_conditional_list_response, request, detail)


@manage_router.get("/api/sessions/{session_id}/mutation-snapshot")
async def get_session_mutation_snapshot(session_id: str, request: Request, profile: Optional[str] = None):
    from hermes_cli.web_server_sessions import _session_mutation_context
    authority, _actor = _session_mutation_context(request, profile)
    if authority is None:  # standalone serve: the counters the offline receipt checks
        record = await asyncio.to_thread(
            _with_db, profile, lambda store: store.sessions.get(session_id), read_only=True)
    else:
        from gateway.session_persistence import authority_persistence
        record = authority_persistence(authority).sessions.get(session_id)
    row = None if record is None else {
        'runtime_revision': record.runtime_revision, 'runtime_generation': record.runtime_generation,
        'project_id': record.project_id}
    # An absent import anchor has revision zero by the owner's storage contract,
    # not by a client guessing after a failed or stale detail request.
    return {'session_id': session_id, 'exists': row is not None,
            'runtime_revision': row['runtime_revision'] if row else 0,
            'runtime_generation': row['runtime_generation'] if row else None,
            'project_id': row['project_id'] if row else None}


@manage_router.get("/api/sessions/{session_id}/latest-descendant")
async def get_session_latest_descendant(session_id: str, profile: Optional[str] = None):
    latest, path = await asyncio.to_thread(
        _with_db, profile, lambda store: _session_latest_descendant(session_id, store), read_only=True)
    if not latest:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {
        "requested_session_id": path[0] if path else session_id, "session_id": latest, "path": path,
        "changed": bool(path and latest != path[0])}


def _stored_tool_call_labels(message: dict, *, _tool_labels_for_call=None, _bridge_tool_names=None) -> dict:
    tool_calls = message.get("tool_calls")
    if not tool_calls:
        return {}
    if _tool_labels_for_call is None:
        from agent.display import tool_labels_for_call as _tool_labels_for_call
    if _bridge_tool_names is None:
        from tools.tool_labels import BRIDGE_TOOL_NAMES as _bridge_tool_names

    out = {}
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        call_id, name = str(call.get("id") or ""), str(fn.get("name") or "")
        if not call_id or name not in _bridge_tool_names:
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        labels = [label.as_payload() for label in _tool_labels_for_call(name, args if isinstance(args, dict) else {})]
        if labels:
            out[call_id] = labels
    return out


def _with_tool_call_labels(message: dict, *, _tool_labels_for_call=None, _bridge_tool_names=None) -> dict:
    if not message.get("tool_calls"):
        return message
    labels = _stored_tool_call_labels(
        message,
        _tool_labels_for_call=_tool_labels_for_call,
        _bridge_tool_names=_bridge_tool_names,
    )
    return {**message, "tool_call_labels": labels} if labels else message


def _history_profile_home(profile):
    if profile:
        return _cron_profile_home(profile)[1]
    # An omitted profile reads this process's DB (including custom HERMES_HOME),
    # not necessarily the registered default profile used by cron routes.
    from hermes_cli.config import get_hermes_home

    return get_hermes_home()


def _session_files_dir(profile) -> Path:
    """Transcript dir of the profile whose store a delete targets: a delete only unlinks the
    session's on-disk artifacts when handed this, and a row-only delete leaves the
    (secret-bearing) ``session_<id>.json`` snapshots and ``request_dump_<id>_*.json`` readable after
    the user removed the session (#55088, #60207)."""
    return _history_profile_home(profile) / "sessions"


def _is_untyped_scaffold_notice(message) -> bool:
    """A ``[System: …]`` role=user row persisted without a ``display_kind``.

    ``[System:`` is a reserved gateway-notice namespace — it must never render as a user
    bubble (the gateway's own history projection drops these rows outright) — but recovery
    scaffolding written before typing existed carries no kind. Rows WITH a kind
    (``model_switch``, …) are timeline entries and keep flowing.
    """
    if not isinstance(message, dict) or message.get("role") != "user" or message.get("display_kind"):
        return False
    content = message.get("content")
    return isinstance(content, str) and content.lstrip().startswith("[System:")


def _project_for_display(messages: list, *, home=None, inline_images: bool = True) -> list:
    """Replace compaction summaries with their display-only projection and hide untyped
    gateway-scaffold notices.

    Recovery scaffolding (e.g. the stream-timeout nudge appended when a tool call's stream
    is cut) persists as a ``[System: …]`` ``role=user`` row with no ``display_kind``. This
    projection feeds the Desktop's transcript prefetch, which addresses VISIBLE user rows by
    durable row id — and the gateway truncation resolver refuses scaffold rows fail-closed,
    so a shipped scaffold row can never resolve as a rewind/regenerate target and dead-ends
    every retry (``refusing truncation without fallback``). Hide them the same way the
    Desktop collapses other display-only rows; typed notices stay for the timeline.
    """
    from agent.compaction.ui.display import project_compaction_message_for_display
    from cron.bot_chat_provenance import declare_delivered_reports
    from session_rules.bot_chat_cron import cron_notice_view
    from session_rules.reply_media import auto_media_lines
    from session_rules.typed_ask import job_prompt_view, typed_ask_view
    from session_rules.turns import (
        describe_skill_invocation, is_compaction_summary_message, is_compression_continuation_marker,
        steer_display_text, withheld_prompt_text,
    )
    from agent.history_commentary import project_history_commentary
    from agent.prompt_builder import STEER_DISPLAY_KIND
    from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, untyped_failed_turn_display_kind

    # inline_images=False (#116511): render content through the gateway's ``_coerce_message_text``
    # projection so a data-URI image part becomes ``[image]`` — the same branch session.resume's
    # ``inline_images=false`` uses, kilobytes instead of re-transmitting every stored attachment.
    coerce = None
    if not inline_images:
        from tui_gateway.session_history import _coerce_message_text

        def coerce(message: dict) -> dict:
            if message.get("content") is not None:
                return {**message, "content": _coerce_message_text(message["content"], image_urls=False)}
            return message

    from session_rules.voice_transcripts import without_voice_transcript

    tool_labels_for_call = None
    bridge_tool_names = None
    if any(isinstance(m, dict) and m.get("tool_calls") for m in messages):
        from agent.display import tool_labels_for_call
        from tools.tool_labels import BRIDGE_TOOL_NAMES as bridge_tool_names

    projected_messages = []
    for message in declare_delivered_reports(messages, home):
        message = without_voice_transcript(message)  # model-only speech stays off display
        if message.get("tool_calls"):
            message = _with_tool_call_labels(
                message, _tool_labels_for_call=tool_labels_for_call, _bridge_tool_names=bridge_tool_names)
        # Unwrap compaction before cutting the image turn's injected context, while the
        # original parts are still available.
        sent = (job_prompt_view(message) or typed_ask_view(project_compaction_message_for_display(message))
                if message.get("role") == "user" else None)
        if coerce is not None:
            message = coerce(message)
            sent = None if sent is None else coerce(sent)
        # Same read-side typing as session.resume (tui_gateway/session_history.py).
        failed_turn = not message.get("display_kind") and untyped_failed_turn_display_kind(
            message.get("role"), message.get("content"))
        if failed_turn:
            message = {**message, "display_kind": failed_turn}
        if _is_untyped_scaffold_notice(message) or is_compression_continuation_marker(message):
            projected = message.copy()
            projected["display_kind"] = "hidden"
            projected_messages.append(projected)
            continue
        # A compaction re-statement, or a row a continuation marker was merged into, shows what was sent,
        # never the model-only text in front of it; the steer and withheld-prompt overrides below still win.
        if message.get("role") == "user" and not is_compaction_summary_message(message):
            projected_compaction = project_compaction_message_for_display(message)
            if projected_compaction is not None and projected_compaction["content"] != message.get("content"):
                message = {**message, "display_content": projected_compaction["content"]}
        if sent is not None:
            message = {**message, "display_content": sent["content"]}
        if (notice := cron_notice_view(message)) is not None:
            message = {**notice, "content": message["content"], "display_content": notice["content"]}
        # A /skill, /plan, /learn, /init or /blueprint turn shows the command, not its prompt (same as session.resume).
        if message.get("role") == "user" and (command := describe_skill_invocation(
                message.get("display_content", message.get("content")), separator=" ")):
            message = {**message, "display_content": command}
        # Mid-turn steer: the user's own words, not the model-facing marker (same as session.resume).
        if message.get("role") == "user" and message.get("display_kind") == STEER_DISPLAY_KIND and (
                steer_text := steer_display_text(message)):
            message = {**message, "display_content": steer_text}
        # A pre_llm_call veto stores a placeholder; the transcript shows what the user typed.
        if message.get("role") == "user" and (typed := withheld_prompt_text(message)) is not None:
            message = {**message, "display_content": typed}
        if (media := auto_media_lines(message)) and isinstance(message.get("content"), str):
            message = {**message, "display_content": message["content"] + media}
        if not is_compaction_summary_message(message):
            projected_messages.append(message)
            continue
        display_view = project_compaction_message_for_display(message)
        projected = message.copy()
        if display_view is None:
            if not projected.get("display_kind"):
                projected["display_kind"] = "hidden"
        else:
            # Keep the physical content for inspection/export compatibility;
            # Desktop consumes this display-only projection. A legacy hidden
            # wrapper must not hide a successfully recovered live ask.
            projected["display_content"] = (sent or display_view).get("content")
            # A refused ask embedded in a carrier keeps its content_refused tag so the reopened
            # transcript still renders the greyed refused block (#149708 review).
            if projected.get("display_kind") != CONTENT_REFUSED_DISPLAY_KIND:
                projected.pop("display_kind", None)
        projected_messages.append(projected)
    return project_history_commentary(projected_messages, home=home)


def _parse_before_cursor(
    before_cursor: Optional[str],
    *,
    order: Optional[str],
    offset: int,
    view: TranscriptView,
) -> Optional[TranscriptCursor]:
    if before_cursor is None:
        return None
    if order == "oldest":
        raise HTTPException(status_code=400, detail="before_cursor is incompatible with order=oldest")
    if offset > 0:
        raise HTTPException(status_code=400, detail="before_cursor is incompatible with offset")
    try:
        parsed = TranscriptCursor.decode(before_cursor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if parsed.view is not view:
        raise HTTPException(status_code=400, detail="before_cursor view does not match include_compacted")
    return parsed


def _bound_local_target(store, sid: str, owner: str) -> Optional[str]:
    """The validated physical transcript, or None if unbound.

    Reset ends the logical row, so the generic resume resolver does not follow it.
    An invalid creation receipt must never fall back to that parent's old history.
    """
    try:
        if not store.bindings.binding_marks(sid).policy:
            return None
        receipt = store.bindings.receipt(sid)
        if receipt.session_id != sid:
            raise AuthorityRefusal("storage_unavailable")
        target = store.bindings.restorable(receipt).current_target
    except (AuthorityRefusal, ValueError, KeyError, TypeError) as exc:
        _log.warning("invalid local-owner receipt for session %s: %s", sid, exc)
        raise HTTPException(status_code=503, detail="storage_unavailable") from exc
    for segment in store.lineage.resume_lineage_ids(target):
        row = store.sessions.get(segment)
        if row is None or row.profile_name not in (None, owner):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return target


def _history_session_id(store, sid: str, owner: str) -> tuple[str, str]:
    row = store.sessions.get(sid)
    if row is None or row.profile_name not in (None, owner):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    target = _bound_local_target(store, sid, owner)
    if target is not None:
        return sid, target
    sid = store.lineage.resolve_resume_target(sid)
    return sid, sid


_TRANSCRIPT_CACHE_TTL_S = 10.0
_MESSAGES_CACHE_MAX = 64
_TIMELINE_CACHE_MAX = 128
_transcript_cache_lock = threading.Lock()
_messages_response_cache: OrderedDict[tuple, tuple[float, tuple, bytes, str]] = OrderedDict()
_timeline_response_cache: OrderedDict[tuple, tuple[float, tuple, bytes, str]] = OrderedDict()


# Read contracts this route honours, named in its own reply.
_MESSAGE_READ_CAPABILITIES = ["session-history-reads-v1"]


def _transcript_cache_fingerprint(profile: Optional[str]) -> Optional[tuple]:
    from hermes_cli import web_server_sessions as _wss

    if (
        _open_session_db_for_profile is not _DEFAULT_OPEN_SESSION_DB_FOR_PROFILE
        or _wss._open_session_db_for_profile is not _DEFAULT_WSS_OPEN_DB
        or _with_db is not _DEFAULT_WITH_DB
        or _project_for_display is not _DEFAULT_PROJECT_FOR_DISPLAY
        or storage_health is not _DEFAULT_STORAGE_HEALTH
    ):
        return None
    db_path = _session_db_path_for_profile(profile)
    db_sig = _stat_sig(db_path)
    if db_sig is None:
        return None
    wal_sig = _stat_sig(Path(f"{db_path}-wal"))
    if wal_sig is not None and wal_sig[2] == 0:
        wal_sig = None
    home = db_path.parent
    health = storage_health(profile_scope(home=home))
    return (str(db_path), _serving_profile(profile), db_sig, wal_sig,
            _stat_sig(home / "config.yaml"), health.storage_state().value)


_DEFAULT_WITH_DB = _with_db
_DEFAULT_PROJECT_FOR_DISPLAY = _project_for_display


@manage_router.get("/api/sessions/{session_id}/messages")
async def get_session_messages(
    session_id: str, profile: Optional[str] = None, limit: Optional[int] = Query(None, ge=0),
    offset: int = Query(0, ge=0), order: Optional[str] = Query(None),
    include_compacted: bool = Query(False), inline_images: bool = Query(True),
    tool_preview_chars: _ToolPreviewChars = None,
    before_cursor: Optional[str] = None, omit_tool_outputs: bool = False,
    request: Request = None):  # type: ignore[assignment]  # None when awaited in-process
    if order not in (None, "oldest", "latest"):
        raise HTTPException(status_code=400, detail="order must be one of: oldest, latest")
    view = TranscriptView.DISPLAY if include_compacted else TranscriptView.ACTIVE
    parsed_cursor = _parse_before_cursor(before_cursor, order=order, offset=offset, view=view)

    fp = _transcript_cache_fingerprint(profile) if request is not None else None
    cache_key = (
        session_id,
        profile,
        limit,
        offset,
        order,
        bool(include_compacted),
        bool(inline_images),
        tool_preview_chars,
        before_cursor,
    )
    if fp is not None:
        now = time.monotonic()
        with _transcript_cache_lock:
            entry = _messages_response_cache.get(cache_key)
            if entry is not None and entry[1] == fp and (now - entry[0]) < _TRANSCRIPT_CACHE_TTL_S:
                _messages_response_cache.move_to_end(cache_key)
                return _conditional_response_from_encoded(request, entry[2], entry[3])

    def _read(store):
        sid = _resolve_session_id(store, session_id)
        if not sid:
            return None
        # Keep the logical owner in responses while reading its current transcript.
        sid, read_sid = _history_session_id(store, sid, _serving_profile(profile))
        # This read scans an unindexed segment; once it is backfilled the next pages the index.
        heal = read_sid if include_compacted and not store.messages.display_index_complete(read_sid) else None
        # Always page (an omitted limit used to load whole transcripts). Explicit
        # pagination anchors at the start; the default view is the latest page.
        default_page = limit is None and parsed_cursor is None
        latest_page = order == "latest" or parsed_cursor is not None or (order is None and default_page)
        # Without tool outputs a row is small; a very long chat then needs a few pages, not dozens.
        _limit = 500 if limit is None else min(limit, 5000 if omit_tool_outputs else 500)
        # Include compression-ancestor messages so the REST transcript
        # matches the gateway's session.resume (which uses
        # include_ancestors=True). Without this, the desktop's REST
        # prefetch only shows the child continuation's messages after a
        # compression rotation, hiding the pre-compaction transcript
        # (#51058).
        page = store.messages.read_transcript_page(read_sid, TranscriptRead(
            view=view, limit=_limit, offset=offset, latest=latest_page,
            before_cursor=parsed_cursor, include_lineage=True,
            tool_preview_chars=tool_preview_chars, omit_tool_outputs=omit_tool_outputs))
        rows = [row.as_wire_row() for row in page.rows]
        return sid, _limit, latest_page, rows, page.has_more, page.next_cursor, heal and (store.scope.profile_dir, heal)

    try:
        result = await _on_transcript_pool(_with_db, profile, _read, read_only=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if result is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    sid, _limit, latest_page, messages, has_more, next_cursor, heal = result
    if heal:
        _queue_display_index_heal(request, profile, *heal)
    projected_messages = await _on_transcript_pool(
        _project_for_display, messages, home=_history_profile_home(profile),
        inline_images=inline_images)
    pagination = {
        "limit": _limit,
        "offset": offset,
        "order": order or ("latest" if latest_page else "oldest"),
        "returned": len(projected_messages),
    }
    if latest_page:
        pagination["has_more"] = has_more
        pagination["next_cursor"] = next_cursor.encode() if next_cursor is not None else None
    payload = {
        "session_id": sid,
        # The same stamp list rows carry, so the Desktop keys a page under the
        # owner it already routes the session by.
        "profile": _serving_profile(profile),
        "messages": projected_messages,
        "pagination": pagination,
        "capabilities": _MESSAGE_READ_CAPABILITIES,
    }
    if request is None:
        return payload
    body, etag = _encode_conditional_list(payload)
    if fp is not None:
        with _transcript_cache_lock:
            _messages_response_cache[cache_key] = (time.monotonic(), fp, body, etag)
            _messages_response_cache.move_to_end(cache_key)
            while len(_messages_response_cache) > _MESSAGES_CACHE_MAX:
                _messages_response_cache.popitem(last=False)
    return _conditional_response_from_encoded(request, body, etag)


def _timeline_session_id(store, session_id: str, owner: str) -> tuple[str, str]:
    """Return the IDs to report and read, respectively."""
    # Durable jump addresses are exact ids, never title/prefix guesses. A NULL
    # legacy owner belongs to this profile's store, just like /messages pages.
    def owned(sid):
        row = store.sessions.get(sid)
        return row is not None and row.profile_name in (None, owner)

    if not owned(session_id):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    target = _bound_local_target(store, session_id, owner)
    if target is not None:
        if not owned(target):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return session_id, target
    sid = store.lineage.resolve_resume_target(session_id)
    if not owned(sid):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return sid, sid


@manage_router.get("/api/sessions/{session_id}/timeline")
async def get_session_timeline(
    session_id: str, profile: Optional[str] = None,
    limit: int = Query(500, ge=1, le=500), after_row_id: int = Query(0, ge=0),
    request: Request = None,
):
    """Prompt metadata only, including compacted display history (never rewind rows).

    ``next_cursor`` is a stable logical first-row id; pass it as ``after_row_id``.
    Entry ``row_id`` addresses the current representative for /messages/around.
    """
    fp = _transcript_cache_fingerprint(profile) if request is not None else None
    cache_key = (session_id, profile, limit, after_row_id)
    if fp is not None:
        now = time.monotonic()
        with _transcript_cache_lock:
            entry = _timeline_response_cache.get(cache_key)
            if entry is not None and entry[1] == fp and (now - entry[0]) < _TRANSCRIPT_CACHE_TTL_S:
                _timeline_response_cache.move_to_end(cache_key)
                return _conditional_response_from_encoded(request, entry[2], entry[3])

    owner = _serving_profile(profile)

    def _read(store):
        sid, read_sid = _timeline_session_id(store, session_id, owner)
        timeline = store.messages.read_session_timeline(read_sid, limit=limit, after_row_id=after_row_id)
        return {"session_id": sid, "profile": owner,
                "entries": [{"row_id": e.row_id, "preview": e.preview, "timestamp": e.timestamp}
                            for e in timeline.entries],
                "pagination": {"limit": timeline.limit, "after_row_id": timeline.after_row_id,
                               "returned": timeline.returned, "total": timeline.total,
                               "has_more": timeline.has_more, "next_cursor": timeline.next_cursor}}

    payload = await _on_transcript_pool(_with_db, profile, _read, read_only=True)
    if request is None:
        return payload
    body, etag = _encode_conditional_list(payload)
    if fp is not None:
        with _transcript_cache_lock:
            _timeline_response_cache[cache_key] = (time.monotonic(), fp, body, etag)
            _timeline_response_cache.move_to_end(cache_key)
            while len(_timeline_response_cache) > _TIMELINE_CACHE_MAX:
                _timeline_response_cache.popitem(last=False)
    return _conditional_response_from_encoded(request, body, etag)


@manage_router.get("/api/sessions/{session_id}/messages/around")
async def get_session_messages_around(
    session_id: str, row_id: int = Query(..., ge=1), profile: Optional[str] = None,
    limit: int = Query(120, ge=1, le=120),
    tool_preview_chars: _ToolPreviewChars = None,
):
    """Bounded display page starting at a timeline prompt; no intervening payloads."""
    owner = _serving_profile(profile)

    def _read(store):
        sid, read_sid = _timeline_session_id(store, session_id, owner)
        page = store.messages.read_prompt_page(
            read_sid, row_id, limit=limit, tool_preview_chars=tool_preview_chars)
        if page is None:
            raise HTTPException(status_code=404, detail="Prompt not found")
        return {"session_id": sid, "profile": owner,
                "messages": [row.as_wire_row() for row in page.messages],
                "pagination": {"row_id": page.row_id, "limit": page.limit, "returned": page.returned,
                               "order": "oldest", "offset": page.offset, "total": page.total,
                               "has_older": page.has_older, "has_newer": page.has_newer}}

    result = await _on_transcript_pool(_with_db, profile, _read, read_only=True)
    result["messages"] = await _on_transcript_pool(
        _project_for_display, result["messages"], home=_history_profile_home(profile))
    return result


@manage_router.get("/api/sessions/{session_id}/messages/{message_id}")
async def get_session_message(
    session_id: str,
    message_id: int,
    profile: Optional[str] = None,
    inline_images: bool = Query(True),
):
    """Fetch one display-visible message row with its full, untruncated content (Show all)."""
    if message_id < 1:
        raise HTTPException(status_code=404, detail="Message not found")

    def _read(store):
        sid = _resolve_session_id(store, session_id)
        if not sid:
            return None
        sid, read_sid = _history_session_id(store, sid, _serving_profile(profile))
        row = store.messages.read_display_message(read_sid, message_id, include_lineage=True)
        if row is None:
            return None
        return sid, row.as_wire_row()

    result = await _on_transcript_pool(_with_db, profile, _read, read_only=True)
    if result is None:
        raise HTTPException(status_code=404, detail="Message not found")
    sid, wire_row = result
    projected = await _on_transcript_pool(
        _project_for_display, [wire_row], home=_history_profile_home(profile),
        inline_images=inline_images)
    if not projected:
        raise HTTPException(status_code=404, detail="Message not found")
    return {
        "session_id": sid,
        "profile": _serving_profile(profile),
        "message": projected[0],
    }


@manage_router.delete("/api/sessions/{session_id}")
async def delete_session_endpoint(session_id: str, request: Request, profile: Optional[str] = None,
                                  request_id: Optional[str] = None, expected_revision: Optional[int] = None,
                                  expected_generation: Optional[int] = None, keep_pinned: bool = False):
    """``keep_pinned``: a bulk clean-up's delete, refused (409 ``session_pinned``) when any row it would remove is pinned."""
    from hermes_cli.web_server_sessions import _mutate_session_request
    from session_retention import remove_session_files
    try:
        result = await _mutate_session_request(request, profile, session_id,
            request_id=request_id, expected_revision=expected_revision,
            expected_generation=expected_generation, operation='delete',
            payload={'keep_pinned': True} if keep_pinned else {})
    except HTTPException as exc:
        # Already-absent is an idempotent success: the desktop optimistically removes the row
        # and RESTORES it on any error, so a 404 resurrected ghost rows (a row deleted by
        # another client between the sidebar snapshot and this DELETE). An exact retry of the
        # caller's own committed request never reaches here: mutate_session checks the receipt
        # before resolving the id, so it replays that receipt (or 409s on a changed digest).
        # The authority also answers ``not_found`` for an EXISTING cold row it cannot restore
        # (e.g. an API-server row without its binding); that row was not deleted, so only a
        # genuinely absent id is the idempotent success.
        if exc.status_code == 404 and exc.detail == 'not_found' and await asyncio.to_thread(
                _with_db, profile, lambda store: store.sessions.get(session_id) is None, read_only=True):
            return {"ok": True, "already_absent": True}
        raise
    # The canonical delete retires rows only: scrub each deleted session's on-disk artifacts
    # (secret-bearing ``session_<id>.json`` snapshots, ``request_dump_<id>_*.json``) as the CLI
    # delete path does (#60207), and the Library items kept for it, which no later refresh may resurrect.
    # Idempotent, so an exact retry of the receipt repeats it safely.
    from hermes_cli.library_items_cache import remove_entries
    sessions_dir = _session_files_dir(profile)
    deleted = [str(sid) for sid in result.get('deleted_ids') or ()]

    def _forget_session_artifacts() -> None:
        remove_session_files(sessions_dir, deleted)
        if deleted:
            remove_entries(sessions_dir.parent, deleted)

    await asyncio.to_thread(_forget_session_artifacts)
    return result


def _owner_store_for(request: Request, profile: Optional[str]):
    """The live owner's own storage handle for *profile* when a composed gateway serves it, else None."""
    runner = getattr(request.app.state, "gateway_runner", None)
    if runner is None:
        return None
    from gateway.session_authorities import authority_for_home
    from gateway.session_persistence import authority_persistence
    home = Path(_cron_profile_home(profile)[1]) if profile else profile_scope().profile_dir
    authority = authority_for_home(runner, home)
    return None if authority is None else authority_persistence(authority)


@manage_router.post("/api/sessions/owner-backfill")
async def backfill_session_owner_profiles(body: SessionOwnerBackfill, request: Request):
    """Stamp legacy ``profile_name = NULL`` rows with the serving-profile identity.

    A multi-connection Desktop fails closed on unowned rows.  Each ``state.db``
    belongs to exactly one profile, so this is a single-match, idempotent
    backfill (non-NULL owners are never overwritten).

    That was fine while one backend served everything, but a Desktop with registry topology (≥2 registered
    connections) fails closed on unowned rows by design — leaving every pre-campaign session unresumable
    with no migration path. Each profile's ``state.db`` belongs to exactly one profile, so stamping that
    store's own name is a single-match backfill, never a guess; the value written is the SAME
    serving-profile identity the list endpoints already stamp onto outgoing rows (``row_profile`` in
    ``get_sessions``). See #95407.
    """
    stamp = _serving_profile(body.profile)

    with http_failure(
        "POST /api/sessions/owner-backfill failed", 500, detail="Internal server error"):
        owner_store = _owner_store_for(request, body.profile)
        if owner_store is not None:
            # A live gateway owns this store: it is the only writer (the offline maintenance lock
            # would 409 every Desktop boot), so the idempotent stamp runs on its own connection.
            stamped = await asyncio.to_thread(owner_store.sessions.backfill_session_owners, stamp=stamp)
        else:
            stamped = await asyncio.to_thread(
                _with_db, body.profile, lambda store: store.sessions.backfill_session_owners(stamp=stamp),
                read_only=False)

    if stamped:
        _log.info(
            "owner-backfill: stamped %d legacy NULL-profile session row(s) with profile %r",
            stamped, stamp)
    return {"ok": True, "stamped": stamped, "profile": stamp}


@manage_router.patch("/api/sessions/{session_id}")
async def rename_session_endpoint(session_id: str, body: SessionRename, request: Request):
    """Title and sidebar flags share one authoritative revision and receipt."""
    from hermes_cli.web_server_sessions import _mutate_session_request
    payload = {key: getattr(body, key) for key in ('title', 'archived', 'hidden', 'pinned', 'unread')
               if getattr(body, key) is not None}
    if 'project_membership' in body.model_fields_set:
        if body.project_membership is None:
            raise HTTPException(status_code=400, detail='invalid_params')
        payload['project_membership'] = body.project_membership.model_dump(exclude_none=True)
    return await _mutate_session_request(request, body.profile, session_id,
        request_id=body.request_id, expected_revision=body.expected_revision,
        expected_generation=body.expected_generation, operation='sidebar', payload=payload)


def _compact_json(obj) -> str:
    return json.dumps(jsonable_encoder(obj), ensure_ascii=False, separators=(",", ":"))


@manage_router.get("/api/sessions/{session_id}/export")
async def export_session_endpoint(session_id: str, profile: Optional[str] = None):
    """Stream a single session (metadata + messages) as JSON."""
    def _prepare_export(store):
        sid = _resolve_session_id(store, session_id)
        record = store.sessions.get(sid) if sid else None
        if record is None:
            return None
        session = record.as_session_row()
        if session["turn_started_at"] is not None and not _is_active(
                {"ended_at": session["ended_at"], "last_active": store.sessions.last_active(sid)}, time.time()):
            session["turn_started_at"] = None  # its process was killed mid-turn
        return sid, session

    prepared = await asyncio.to_thread(_with_db, profile, _prepare_export, read_only=True)
    if prepared is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)

    sid, session = prepared

    def _stream_export():
        with _profile_store(profile, read_only=True) as store:
            yield _compact_json(session)[:-1] + ',"messages":['
            # Keyset pagination (id > last_seen): O(n) total over the
            # transcript, vs OFFSET's O(n²) on huge sessions. Every row with its
            # active/compacted flags, so re-importing restores compacted history as archived.
            last_id, first = 0, True
            while True:
                messages = [row.as_wire_row() for row in store.messages.read_transcript(
                    sid, TranscriptRead(view=TranscriptView.ALL, limit=500, after_id=last_id))]
                for message in messages:
                    yield ("" if first else ",") + _compact_json(message)
                    first = False
                last_id = messages[-1].get("id") if len(messages) == 500 else None
                if last_id is None:  # short page, or cannot keyset without row ids
                    break
            yield "]}"

    return StreamingResponse(_stream_export(), media_type="application/json")


@manage_router.post("/api/sessions/prune")
async def prune_sessions_endpoint(body: SessionPrune):
    """Delete ended sessions matching filters without blocking the event loop."""
    if body.dry_run:
        return await asyncio.to_thread(_prune_sessions, body)
    # Same destructive rule as the rest of the family; a dry run deletes nothing, so it
    # keeps working unnamed (it is the preview the confirm dialog reads).
    body = body.model_copy(update={
        "profile": destructive_profile(body.profile, "POST /api/sessions/prune")})
    older_than, source, fields = _prune_plan(body)  # a bad cutoff is a 400 before any lock or forward
    # older_than_days stays even when None: an attribute-only prune has no age bound, and the owner's
    # prune_sessions would otherwise put its 90-day default back.
    filters = {"older_than_days": older_than,
               **{key: value for key, value in (("source", source), *fields.items()) if value is not None}}
    from hermes_cli.web_server_sessions import _maintain_via_gateway_owner
    via_owner, result = await _maintain_via_gateway_owner(body.profile, {"filters": filters}, _prune_sessions, body)
    if not via_owner:
        return result

    def _open_matches():  # what the owner's prune left: open sessions are never pruned
        with _profile_store(body.profile, read_only=True) as store:
            return store.maintenance.count_open_prune_matches(older_than, source, criteria=PruneCriteria(**fields))
    return {"ok": True, "removed": result["deleted"], "skipped_open": await asyncio.to_thread(_open_matches)}
