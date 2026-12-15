"""Scoped RoomLink run observations and recipient-local follow-up input."""

from __future__ import annotations

import asyncio
import sqlite3

from persistence import STORE_FAILURES, AuthorityRefusal


def _room_run(adapter, run_id):
    """Find one canonical admission of an exact room member turn on this profile."""
    from gateway.platforms.api_server_authority_runs import run_admission
    owned = run_admission(adapter, run_id)
    if owned is None:
        return None
    authority, row = owned
    dispatch = row["payload"].get("api_turn_v1", {}).get("settings", {}).get("room_dispatch") or {}
    if row["principal_id"] != "api" or not dispatch.get("thread_id") or not dispatch.get("turn_id"):
        return None
    return authority.persistence, row, dispatch


def _completed(row):
    return row["status"] == "terminal" and row["outcome"] == "completed"


def _cohort(store, row):
    from gateway.room_delegations import describe
    if _completed(row):
        return describe(store, session_id=row["target_session_id"], admission_id=row["admission_id"])
    return None


def _terminal_cohort(adapter, run_id):
    parent = _room_run(adapter, run_id)
    return None if parent is None else _cohort(parent[0], parent[1])


async def with_room_followup_status(adapter, request, status):
    """The terminal reply advertises a cohort on the ordinary authenticated status poll."""
    if (adapter._room_grant_token(request) and status.get("status") == "completed"
            and request.headers.get("X-Hermes-Room-Followup-Status") == "1"):
        cohort = await asyncio.to_thread(_terminal_cohort, adapter, request.match_info["run_id"])
        if cohort is not None:
            return {**status, "room_followup": cohort}
    return status


def _observe_room_run(adapter, run_id, attempt, field):
    from gateway.room_delegations import child_activity
    parent = _room_run(adapter, run_id)
    if parent is None:
        return None
    store, row, dispatch = parent
    if (dispatch.get("task_id"), dispatch["thread_id"], dispatch["turn_id"],
            str(dispatch.get("execution_generation"))) != attempt:
        return None
    if field == "children":
        return child_activity(store, session_id=row["target_session_id"], admission_id=row["admission_id"])
    return _cohort(store, row)


async def observe_room_run(adapter, request, field, *, _openai_error):
    """Project one exact attempt without hydrating run state or extending retention."""
    from aiohttp import web
    from gateway.platforms.api_server_authority_runs import store_error_response
    from gateway.platforms.api_server_runs import _run_not_found
    run_id = request.match_info["run_id"]
    if not adapter._room_grant_token(request):
        return _run_not_found(_openai_error, run_id)
    error = adapter._check_run_auth(request, permission="status")
    if error is not None:
        return error
    if not adapter._request_owns_run(request, run_id):
        return _run_not_found(_openai_error, run_id)
    attempt = tuple(request.headers.get("X-Hermes-Room-" + key)
                    for key in ("Task", "Thread", "Turn", "Generation"))
    try:
        value = await asyncio.to_thread(_observe_room_run, adapter, run_id, attempt, field)
    except (AuthorityRefusal, sqlite3.Error, OSError, *STORE_FAILURES) as exc:
        return store_error_response(_openai_error, exc)
    if value is None:
        return _run_not_found(_openai_error, run_id)
    return web.json_response({"run_id": run_id, field: value})


async def handle_room_children(adapter, request):
    from gateway.platforms.api_server import _openai_error
    return await observe_room_run(adapter, request, "children", _openai_error=_openai_error)


def followup_context(adapter, request, dispatch, *, session_id):
    """Resolve the private result at the original lender, after exact-retry lookup.

    The caller must present the room dispatch grant for this exact parent run and
    member/thread. The result is attached to the member input only, never to GET status.
    """
    from gateway.room_delegations import completion_context
    run_id = request.headers.get("X-Hermes-Room-Parent-Run")
    if not run_id or not adapter._request_owns_run(request, run_id):
        raise AuthorityRefusal("permission_denied")
    parent = _room_run(adapter, run_id)
    if parent is None or not _completed(parent[1]):
        raise AuthorityRefusal("not_found")
    store, row, original = parent
    ref = dispatch["room_followup"]
    scope = ("room_id", "member_id", "thread_id", "authority_gateway_id", "authority_epoch",
             "home_install_id", "target_install_id", "target_profile")
    if (any(original.get(key) != dispatch.get(key) for key in scope)
            or original.get("task_id") != ref["task_id"]
            or original["thread_id"] != ref["thread_id"]
            or original["turn_id"] != ref["turn_id"]
            or original.get("execution_generation") != ref["execution_generation"]):
        raise AuthorityRefusal("permission_denied")
    # A member keeps its room session through compression. Explicit deletion starts a
    # new generation with a separate lineage and cannot revive the old private result.
    source_session = row["target_session_id"]
    if source_session != session_id and store.lineage.tip(source_session) != store.lineage.tip(session_id):
        raise AuthorityRefusal("permission_denied")
    return completion_context(store, session_id=row["target_session_id"], admission_id=row["admission_id"],
                              delegation_ids=ref["delegation_ids"])


async def prepare_run_input(adapter, request, user_message, *, session_id, room_dispatch, _openai_error):
    """Expand on the lender after replay so retiring a result cannot break an accepted POST retry."""
    if room_dispatch and room_dispatch.get("room_followup"):
        from gateway.platforms.api_server_authority_runs import store_error_response
        try:
            context = await asyncio.to_thread(followup_context, adapter, request, room_dispatch,
                                              session_id=session_id)
        except (AuthorityRefusal, sqlite3.Error, OSError, *STORE_FAILURES) as exc:
            return user_message, store_error_response(_openai_error, exc)
        user_message += "\n\n" + context
    return user_message, adapter._concurrency_limited_response()
