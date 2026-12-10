"""RoomLink dispatch validation and hidden member-session ownership."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from typing import Any

try:
    from aiohttp import web
except ImportError:
    web = None  # type: ignore[assignment]

from gateway.platforms.api_server_room_grants import _json_error

_ROOM_ONLY_FIELDS = frozenset({"hosted_room_dispatch", "_room_execution_policy"})


async def _ensure_hosted_member_session(self, dispatch: Any) -> str:
    """Create or verify the target's canonical hidden group session. The ``Group: <room_id>``
    namespace is reused on purpose (Desktop-assisted -> hosted keeps one transcript); a
    conflicting title under another session id fails closed rather than merging."""
    db = await self._ensure_store_async()
    if db is None:
        raise RuntimeError("session database unavailable")
    title = f"Group: {dispatch.room_id}"
    seed = (
        f"{dispatch.home_install_id}\0{dispatch.room_id}\0"
        f"{dispatch.member_id}\0{dispatch.target_profile}")
    session_id = f"room_{hashlib.sha256(seed.encode()).hexdigest()[:32]}"
    from gateway.session_authorities import active_authority
    authority = active_authority(self.gateway_runner)
    if authority is not None:
        from gateway.session_api import bind_api_steps, hosted_member_session, run_steps_off_loop
        if db is not authority.persistence:
            raise RuntimeError('profile_mismatch')
        # A member session the user deleted stays deleted: the room moves to its next generation.
        identity = [dispatch.home_install_id, dispatch.room_id, dispatch.member_id, dispatch.target_profile]
        session_id = (await asyncio.to_thread(hosted_member_session, authority.persistence, identity))[1]
        # The binding transaction runs off the owner loop, in admission order (as API admission does).
        return (await run_steps_off_loop(authority, bind_api_steps(
            authority, session_id, hosted_dispatch=dispatch.as_mapping()))).session_id

    return await self._store_beside(db).aio.hosted_rooms.ensure_room_member_session(session_id=session_id, title=title)


def _room_dispatch_error(exc: Exception, *, _openai_error) -> web.Response:
    message, code = str(exc), "invalid_room_dispatch"
    lowered = message.lower()
    if "execution policy" in lowered or "remote room execution requires" in lowered:
        message = "Room execution policy changed; reauthorization is required."
        code = "room_execution_policy_changed"
    elif "capability catalog changed" in lowered:
        message = "Room capability catalog changed; reauthorization is required."
        code = "room_capability_catalog_changed"
    return _json_error(_openai_error, message, code=code, status=403)


async def _normalize_room_dispatch(
    self, request: web.Request, body: Any, *, _api_server) -> tuple[Any, web.Response | None]:
    """Validate and normalize a scoped RoomLink dispatch request."""
    _openai_error, room_token = _api_server._openai_error, self._room_grant_token(request)
    if not room_token:
        # Room fields are server-built from a verified grant; a caller-supplied copy would let an
        # API key choose its own toolsets, approval mode and turn limit.
        if isinstance(body, dict) and _ROOM_ONLY_FIELDS & set(body):
            return body, _json_error(
                _openai_error, "hosted_room_dispatch and _room_execution_policy require a room grant.",
                code="room_grant_required", status=403)
        return body, None
    if not isinstance(body, dict) or set(body) - {"input", "hosted_room_dispatch"}:
        return body, _json_error(
            _openai_error, "Room dispatch accepts only input and hosted_room_dispatch.",
            code="invalid_room_dispatch", status=400)
    try:
        from gateway import hosted_rooms
        from gateway.hosted_room_peer import GatewayRoomCatalog, HostedMemberDispatch, verify_room_grant
        from gateway.hosted_room_execution_policy import RoomExecutionPolicy
        from gateway.platforms.api_server_room_grants import _local_room_catalog, request_target_profile
        wire = body.get("hosted_room_dispatch")
        if not isinstance(wire, dict) or "thread_id" in wire:
            raise ValueError("invalid hosted room dispatch")
        thread = request.headers.get("X-Hermes-Room-Thread")
        dispatch = HostedMemberDispatch.from_mapping({**wire, **({"thread_id": thread} if thread else {})})
        if dispatch.room_followup and not dispatch.thread_id:
            raise ValueError("room follow-up requires its original thread")
        verify_room_grant(self._room_grant_secret(), room_token, dispatch, permission="dispatch")
        active_profile = request_target_profile(_api_server._api_request_profile)
        local_install = hosted_rooms.local_authority_gateway_id()
        if dispatch.target_profile != active_profile or dispatch.target_install_id != local_install:
            raise ValueError("room dispatch target does not match this profile")
        _, catalog_map = _local_room_catalog(self, active_profile, local_install)
        catalog = GatewayRoomCatalog.from_mapping(catalog_map)
        policy = RoomExecutionPolicy.from_mapping(catalog.execution_policy.as_mapping())
        if not hmac.compare_digest(policy.policy_digest, dispatch.execution_policy_digest):
            raise ValueError("room execution policy changed")
        if not hmac.compare_digest(catalog.catalog_digest, dispatch.capability_digest):
            raise ValueError("room capability catalog changed")
        if body.get("input") not in {None, dispatch.prompt}:
            raise ValueError("room dispatch input does not match its prompt")
        expected_key = f"room:{dispatch.task_id}:{dispatch.execution_generation}"
        if request.headers.get("Idempotency-Key", "").strip() != expected_key:
            raise ValueError("room dispatch idempotency key is invalid")
        session_id = await self._ensure_hosted_member_session(dispatch)
        return {
            "input": dispatch.prompt,
            "session_id": session_id,
            "hosted_room_dispatch": dispatch.as_mapping(),
            "_room_execution_policy": policy.as_mapping(),
        }, None
    except Exception as exc:
        return body, _room_dispatch_error(exc, _openai_error=_openai_error)


def run_children(adapter, run_id, headers):
    from gateway.platforms.api_server_authority_runs import run_admission
    from gateway.room_delegations import child_activity
    owned = run_admission(adapter, run_id)
    if owned is None:
        return None
    authority,row = owned
    dispatch = row["payload"].get("api_turn_v1",{}).get("settings",{}).get("room_dispatch") or {}
    thread, task, generation = (headers.get("X-Hermes-Room-" + field) for field in ("Thread","Task","Generation"))
    if (not thread or not task or not generation or dispatch.get("thread_id") != thread or dispatch.get("task_id") != task
            or str(dispatch.get("execution_generation")) != generation or row.get("principal_id") != "api"):
        return None
    return child_activity(authority.persistence,session_id=row["target_session_id"],admission_id=row["admission_id"])


def _parent_run(adapter, run_id):
    """Find the durable API admission of a completed original room turn on this profile."""
    from gateway.platforms.api_server_authority_runs import run_admission
    owned = run_admission(adapter, run_id)
    if owned is None:
        return None
    authority, row = owned
    dispatch = row["payload"].get("api_turn_v1", {}).get("settings", {}).get("room_dispatch") or {}
    if row["status"] != "terminal" or row["outcome"] != "completed" or not dispatch.get(
            "thread_id"):
        return None
    return authority.persistence, row, dispatch


def parent_delegations(adapter, run_id):
    from gateway.room_delegations import describe
    parent = _parent_run(adapter, run_id)
    if parent is None:
        return None
    store, row, _dispatch = parent
    return describe(store, session_id=row["target_session_id"], admission_id=row["admission_id"])


def followup_context(adapter, request, dispatch, *, session_id):
    """Resolve the private result at the original lender, after exact-retry lookup.

    The caller must present the room dispatch grant for this exact parent run and
    member/thread. The result is attached to the member input only, never to GET status.
    """
    from gateway.room_delegations import completion_context
    from persistence import AuthorityRefusal
    run_id = request.headers.get("X-Hermes-Room-Parent-Run")
    if not run_id or not adapter._request_owns_run(request, run_id):
        raise AuthorityRefusal("permission_denied")
    parent = _parent_run(adapter, run_id)
    if parent is None:
        raise AuthorityRefusal("not_found")
    store, row, original = parent
    ref = dispatch["room_followup"]
    scope = ("room_id", "member_id", "thread_id", "authority_gateway_id", "authority_epoch",
             "home_install_id", "target_install_id", "target_profile")
    if (any(original.get(key) != dispatch.get(key) for key in scope)
            or original.get("task_id") != ref["task_id"]
            or original.get("execution_generation") != ref["execution_generation"]):
        raise AuthorityRefusal("permission_denied")
    # A member keeps its room session through compression. Explicit deletion starts a
    # new generation with a separate lineage and cannot revive the old private result.
    source_session = row["target_session_id"]
    if source_session != session_id and store.lineage.tip(source_session) != store.lineage.tip(session_id):
        raise AuthorityRefusal("permission_denied")
    return completion_context(store, session_id=row["target_session_id"], admission_id=row["admission_id"],
                              delegation_ids=ref["delegation_ids"])
