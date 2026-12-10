"""Session-owned ``delegate_task`` children over HTTP: list and cooperative stop.

``GET /api/sessions/{session_id}/subagents`` lists the live children this API session's conversation
owns, as the Desktop ``subagent.list`` roster does (same ownership rule and row projection, from
``gateway.session_ancillary``). ``POST .../subagents/{subagent_id}/stop`` asks one of them to stop:
202 when accepted (a retry does not interrupt it again), 409 once it has finished, 404 for an unknown
child or one another conversation or profile owns. Both refuse a listener without an API key: a
keyless listener cannot tell its clients apart.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable

from aiohttp import web

_API_SESSION_SOURCE = "api_server"


def _http_routes(adapter, *, error_response: Callable[..., web.Response]) -> list[tuple[str, str, Any]]:
    async def list_children(request: web.Request) -> web.Response:
        owned = await _owned_session(adapter, request, error_response)
        if isinstance(owned, web.Response):
            return owned
        rows = await asyncio.to_thread(list_owned_subagents, *owned)
        return web.json_response({"object": "list", "session_id": request.match_info["session_id"], "data": rows})

    async def stop_child(request: web.Request) -> web.Response:
        owned = await _owned_session(adapter, request, error_response)
        if isinstance(owned, web.Response):
            return owned
        subagent_id = request.match_info["subagent_id"]
        outcome = await asyncio.to_thread(stop_owned_subagent, *owned, subagent_id)
        if outcome is None:
            return error_response("Subagent not found", 404, code="subagent_not_found")
        if outcome != "stopping":
            return error_response("Subagent is no longer running", 409, code="subagent_not_active")
        return web.json_response({"status": "stopping", "subagent_id": subagent_id}, status=202)

    return [("GET", "/api/sessions/{session_id}/subagents", list_children),
            ("POST", "/api/sessions/{session_id}/subagents/{subagent_id}/stop", stop_child)]


async def _owned_session(adapter, request: web.Request, error_response) -> web.Response | tuple[str, Any]:
    """``(session_id, store)`` for an authenticated ``api_server`` session, else the error response."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err
    if not adapter._expected_api_key():
        return error_response("Subagent control requires API key authentication", 403,
                              code="subagent_auth_required")
    session_id = request.match_info["session_id"]
    session, error = await adapter._get_existing_session_or_404(session_id)
    if error is not None:
        return error
    if session.get("source") != _API_SESSION_SOURCE:
        return error_response(f"Session not found: {session_id}", 404, code="session_not_found")
    # The raw profile store (lineage and profile identity); resolved on the loop, where the
    # request's /p/<profile>/ scope is visible.
    from gateway.platforms import api_server_store
    store = api_server_store.adapter_persistence(adapter)
    if store is None:
        return adapter._session_db_unavailable()
    return session_id, store


def _lineage(session_id: str, store: Any) -> frozenset[str]:
    """The conversation's stored ids: the live tip of its compression chain and the ids it continues."""
    from gateway.session_ancillary import _compression_lineage
    try:
        tip = store.lineage.tip(session_id) or session_id
    except Exception:
        tip = session_id
    return _compression_lineage(store, tip) | {session_id}


def list_owned_subagents(session_id: str, store: Any, lineage: frozenset[str] | None = None) -> list[dict[str, Any]]:
    """Roster rows (``subagent.list`` projection) of the live children this conversation owns in this profile."""
    from gateway.session_ancillary import subagent_records, subagent_row
    lineage = _lineage(session_id, store) if lineage is None else lineage
    return [subagent_row(record) for record in
            subagent_records(None, session_id, session_db=store, target_sids=lineage)]


def stop_owned_subagent(session_id: str, store: Any, subagent_id: str) -> str | None:
    """``"stopping"``, ``"finished"``, or None when this conversation does not own *subagent_id*."""
    from agent.subagents import registry
    from persistence_assembly import store_home_key
    lineage = _lineage(session_id, store)
    if any(row["subagent_id"] == subagent_id for row in list_owned_subagents(session_id, store, lineage)):
        return "stopping" if registry.interrupt_subagent(subagent_id, via="session API", once=True) else "finished"
    finished = registry.finished_subagent_owners(subagent_id)
    if finished is not None and finished[1] is not None and finished[1] == store_home_key(store) \
            and finished[0] & lineage:
        return "finished"
    return None
