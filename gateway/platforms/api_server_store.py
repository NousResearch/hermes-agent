"""Runtime-bound API storage selection; borrowed stores are never adapter-owned. Without a runtime the adapter caches
one storage interface handle per profile home and closes it. An authority's handle for the API and webhook doors:
:func:`authority_store`."""
import contextlib
import time

from session_rules.activity import session_is_active


def turn_clock(session, last_active):
    """``turn_started_at`` for a client: when the turn now running on ``session`` started, null while none runs.
    The store keeps it for every turn of the profile, whoever runs it. A process killed mid-turn leaves it behind,
    so a session that is no longer active reports none."""
    return {"turn_started_at": session.turn_started_at if session_is_active(session.ended_at, last_active, time.time()) else None}


async def read_turn_clock(store, session):
    """:func:`turn_clock` for a single record, whose recency is a second read: made only while a clock is set."""
    timed = session.turn_started_at is not None
    return turn_clock(session, await store.aio.sessions.last_active(session.session_id) if timed else None)


def selected_session_db(adapter, home):
    from gateway.session_authorities import authority_for_home
    # Only a home this runtime reserved has a store here; a multiplex route alone is not proof.
    authority = authority_for_home(adapter.gateway_runner, home)
    if authority is None:
        return None
    with adapter._session_db_cache_lock:
        if adapter._session_db_cache_closed:
            return None
    return authority.persistence


def forked_messages(rows):
    """The live *rows* as a fork writes them. The fork has no archived originals to show in place of a
    model-only join of replies, so it shows the join."""
    from persistence.conversation.messages import NewMessage
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY
    messages = [row.as_wire_row() for row in rows]
    for message in messages:
        if message.get("role") == "assistant" and isinstance(metadata := message.get("display_metadata"), dict):
            message["display_metadata"] = {
                key: value for key, value in metadata.items() if key != MODEL_ONLY_DISPLAY_METADATA_KEY} or None
    return [NewMessage.from_live(message) for message in messages]


def adapter_persistence(adapter, home=None):
    """The storage interface handle for the store ``_ensure_store`` answers for ``home`` (the active profile home
    when None): the reserving authority's under a runtime, else the adapter's cached handle, or its explicit
    ``_session_db`` override when that is a handle; :func:`close_cached_stores` closes the adapter's. None without a
    store or beside an override that is not a handle."""
    if home is None:
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
    if adapter.gateway_runner is not None:
        from gateway.session_authorities import authority_for_home
        authority = authority_for_home(adapter.gateway_runner, home)
        with adapter._session_db_cache_lock:
            if adapter._session_db_cache_closed:
                return None
        return getattr(authority, "persistence", None)
    override = adapter._session_db
    if override is None:
        with adapter._session_db_cache_lock:
            return None if adapter._session_db_cache_closed else adapter._home_stores.get(str(home))
    from persistence_assembly import Persistence
    with adapter._session_db_cache_lock:
        if adapter._session_db_cache_closed:
            return None
    return override if isinstance(override, Persistence) else None


def authority_store(authority):
    """*authority*'s storage interface handle (``authority_persistence``); without one, the store failure
    (``StoreUnavailable``) its callers already answer for an unreadable store."""
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    if store is None:
        from persistence import StoreUnavailable
        raise StoreUnavailable("the authority has no storage interface handle")
    return store


def delete_session(store, session_id, sessions_dir) -> bool:
    """Hard-delete *session_id* with its local lineage and delegate children (``SessionWriteGuarded`` while a target
    holds a live lease), then run the post-delete work: hook, retired media, transcript files under *sessions_dir*.
    True when a row was removed."""
    from gateway.session_ingress_media import native_inputs_root
    from session_retention import after_sessions_removed
    removed = store.sessions.delete(session_id, refuse_guarded=True, media_root=str(native_inputs_root()))
    after_sessions_removed(store, store.scope.profile_dir, removed, reason="delete", primary=session_id,
                           sessions_dir=sessions_dir)
    return bool(removed)


async def set_session_archived(adapter, store, session_id, archived) -> None:
    """Archive or restore *session_id*'s lineage. An archive parks the viewers attached to the live
    conversation (``park_viewers``; a restore unparks them), then runs the ``on_session_delete`` hook
    over the rows it hid."""
    from gateway.platforms.api_server_drain import drain_gate
    from gateway.session_authorities import authority_for_home
    from gateway.session_viewer_close import park_viewers, unpark_viewers
    from session_retention import emit_session_deleted
    gate = drain_gate(adapter)
    authority = authority_for_home(adapter.gateway_runner, store.scope.profile_dir)
    owner = None if authority is None else await gate.to_thread(store.bindings.lineage_owner, session_id)
    change = await store.aio.sessions.set_archived(session_id, archived)
    if authority is not None and archived:
        park_viewers(authority, owner, announce=True)
    elif authority is not None:
        unpark_viewers(authority, owner)
    await gate.to_thread(emit_session_deleted, store.scope.profile_dir, change.archived_ids, reason="archive",
                         primary=session_id)


def close_cached_stores(adapter) -> None:
    """Close the storage interface handles ``adapter``'s profile cache holds."""
    with adapter._session_db_cache_lock:
        adapter._session_db_cache_closed = True
        handles = list(adapter._home_stores.values())
        adapter._home_stores.clear()
    for handle in handles:
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()


def _parse_api_before_cursor(raw_cursor, *, order, offset, view, error_response):
    from persistence.conversation.messages import TranscriptCursor

    if raw_cursor is None:
        return None, None
    if order == "oldest":
        return None, error_response("before_cursor is incompatible with order=oldest", 400, code="invalid_pagination")
    if offset > 0:
        return None, error_response("before_cursor is incompatible with offset", 400, code="invalid_pagination")
    try:
        parsed = TranscriptCursor.decode(raw_cursor)
    except ValueError as exc:
        return None, error_response(str(exc), 400, code="invalid_pagination")
    if parsed.view is not view:
        return None, error_response("before_cursor view does not match include_compacted", 400, code="invalid_pagination")
    return parsed, None


async def read_session_messages_response(adapter, request, *, coerce_bool, error_response, json_response):
    """Handle ``GET /api/sessions/{session_id}/messages`` including opt-in ``tool_preview_chars`` and ``before_cursor``."""
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    session_id = request.match_info["session_id"]
    _, err = await adapter._get_existing_session_or_404(session_id)
    if err:
        return err
    store = adapter._store_beside(await adapter._ensure_store_async())
    resolved_id = await store.aio.lineage.resolve_resume_target(session_id)
    raw_limit, raw_offset = request.query.get("limit"), request.query.get("offset", "0")
    order = request.query.get("order")
    if order not in (None, "oldest", "latest"):
        return error_response("order must be one of: oldest, latest", 400, code="invalid_pagination")
    try:
        offset = int(raw_offset)
        requested_limit = None if raw_limit is None else int(raw_limit)
    except (TypeError, ValueError):
        offset = requested_limit = -1
    if offset < 0 or (requested_limit is not None and requested_limit < 0):
        return error_response("limit and offset must be non-negative integers", 400, code="invalid_pagination")
    raw_preview = request.query.get("tool_preview_chars")
    tool_preview_chars = None
    if raw_preview is not None and raw_preview != "":
        try:
            tool_preview_chars = int(raw_preview)
        except (TypeError, ValueError):
            tool_preview_chars = -1
        if tool_preview_chars < 1 or tool_preview_chars > 65536:
            return error_response("tool_preview_chars must be an integer between 1 and 65536", 400, code="invalid_pagination")
    include_compacted = coerce_bool(request.query.get("include_compacted"), default=False)
    view = TranscriptView.DISPLAY if include_compacted else TranscriptView.ACTIVE
    parsed_cursor, cursor_err = _parse_api_before_cursor(
        request.query.get("before_cursor"), order=order, offset=offset, view=view, error_response=error_response,
    )
    if cursor_err is not None:
        return cursor_err
    default_page = requested_limit is None and parsed_cursor is None
    latest_page = order == "latest" or parsed_cursor is not None or (order is None and default_page)
    limit = 500 if requested_limit is None else min(requested_limit, 500)
    try:
        page = await store.aio.messages.read_transcript_page(resolved_id, TranscriptRead(
            view=view, limit=limit, offset=offset, latest=latest_page,
            before_cursor=parsed_cursor, include_lineage=True,
            tool_preview_chars=tool_preview_chars))
    except ValueError as exc:
        return error_response(str(exc), 400, code="invalid_pagination")
    pagination = {
        "limit": limit, "offset": offset,
        "order": order or ("latest" if latest_page else "oldest"),
        "returned": len(page.rows),
    }
    if latest_page:
        pagination["has_more"] = page.has_more
        pagination["next_cursor"] = page.next_cursor.encode() if page.next_cursor is not None else None
    return json_response({
        "object": "list", "session_id": resolved_id,
        "data": [adapter._message_response(m.as_wire_row()) for m in page.rows],
        "pagination": pagination,
    })


async def read_session_single_message_response(adapter, request, *, error_response, json_response):
    """Handle ``GET /api/sessions/{session_id}/messages/{message_id}`` for preview expansion."""
    session_id = request.match_info["session_id"]
    try:
        message_id = int(request.match_info["message_id"])
    except (TypeError, ValueError):
        return error_response("Message not found", 404, code="message_not_found")
    if message_id < 1:
        return error_response("Message not found", 404, code="message_not_found")
    _, err = await adapter._get_existing_session_or_404(session_id)
    if err:
        return err
    store = adapter._store_beside(await adapter._ensure_store_async())
    resolved_id = await store.aio.lineage.resolve_resume_target(session_id)
    row = await store.aio.messages.read_display_message(resolved_id, message_id, include_lineage=True)
    if row is None:
        return error_response("Message not found", 404, code="message_not_found")
    return json_response({
        "object": "hermes.message",
        "session_id": resolved_id,
        "data": adapter._message_response(row.as_wire_row()),
    })

