"""Append and manage session transcripts through the authenticated API edge."""
import asyncio
from pathlib import Path

from aiohttp import web


async def delete_session_response(adapter, request):
    from gateway.platforms import api_server_drain as _api_drain
    from gateway.platforms.api_server import _error_response, logger
    from gateway.platforms.api_server_store import delete_session
    from persistence import SessionWriteGuarded

    session_id = request.match_info["session_id"]
    _session, err = await adapter._get_existing_session_or_404(session_id)
    if err:
        return err
    store = adapter._store_beside(await adapter._ensure_store_async())
    if store is None:
        return adapter._session_db_unavailable()
    # Same profile home the DB was resolved from (the profile middleware scopes
    # get_hermes_home() for this request) — without it the transcript/dump scrub is skipped.
    sessions_dir = None
    try:
        from hermes_constants import get_hermes_home
        sessions_dir = Path(get_hermes_home()) / "sessions"
    except Exception:  # health: allow BLE001 -- best-effort scrub path lookup
        logger.debug("sessions dir unavailable for delete of %s", session_id, exc_info=True)
    try:
        deleted = await _api_drain.drain_gate(adapter).to_thread(delete_session, store, session_id, sessions_dir)
    except SessionWriteGuarded as exc:
        return _error_response(str(exc), 409, code="session_active_turn")
    if deleted:
        # A hard delete must also drop the gateway's durable channel→session routing entries
        # for the id, or the next inbound message resolves the SAME id and run_agent's
        # INSERT OR IGNORE resurrects the deleted row (#42422).
        runner = adapter.gateway_runner or request.app.get("gateway_runner")
        session_store = getattr(runner, "session_store", None)
        if session_store is not None:
            await asyncio.to_thread(session_store.remove_by_session_id, session_id)
        # Retirement erased the chat's image references; bytes nothing else holds go too. Off the
        # loop like every other media release: its holder check and unlink are one write txn.
        from gateway.session_ingress_media import collect_unheld_api_images
        await _api_drain.drain_gate(adapter).to_thread(collect_unheld_api_images, store)
    return web.json_response({"object": "hermes.session.deleted", "id": session_id, "deleted": bool(deleted)})


async def append_messages(adapter, request):
    from gateway.platforms.api_server import _error_response, _openai_error
    from gateway.platforms.api_server_authority_runs import _authority, store_error_response
    from gateway.session_api import bind_api_steps, run_steps_off_loop
    from gateway.session_append import append_messages as record_messages
    from gateway.session_contract import SessionActor, SessionRef
    from persistence.authority.external_messages import validate_messages
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import AuthorityRefusal, STORE_FAILURES
    body, error = await adapter._read_json_body(request)
    if error is not None:
        return error
    session_id = request.match_info['session_id']
    authority = _authority(adapter)
    if authority is None:
        return _error_response('Session authority unavailable', 503, code='runtime_unavailable')
    try:
        if set(body) != {'messages'}:
            raise AuthorityRefusal('invalid_params')
        messages = validate_messages(body['messages'])
        if await authority_persistence(authority).aio.sessions.get(session_id) is None:
            return _error_response('Session not found', 404, code='not_found')
        # Only the authenticated API edge may bind a newly created API session.
        # Binding never creates a model turn; it retains the same API ownership
        # checks as /v1/runs and refuses a local or foreign conversation.
        await run_steps_off_loop(authority, bind_api_steps(authority, session_id))
        actor = SessionActor('api', authority.profile_id, frozenset({'session:submit'}), 'api-append')
        result = await record_messages(authority, actor, SessionRef(authority.profile_id, session_id), messages)
        return web.json_response({'object': 'hermes.session.messages', **result})
    except (AuthorityRefusal, *STORE_FAILURES, OSError) as exc:
        return store_error_response(_openai_error, exc)
