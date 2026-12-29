"""Hosted-room JSON-RPC contract: durable room identity, replay, and the process-owned
same-gateway Discussion driver; ``groups.capabilities`` keeps that boundary machine-readable.

Handlers are rebound onto server.py's globals at install (method_ctx.py); module-private
helpers reach them through keyword defaults. ``_room_method`` is the shared envelope."""

from .method_ctx import HandlerRegistry

import contextlib
import importlib
import os
import threading
import uuid

# Imported, so never rebound: it reads the bound server from this module, not server.py's globals.
from .methods_groups_forward import forward_bound as _forward_to_owner

_registry = HandlerRegistry()
method = _registry.method

#: Wire order of ``groups.capabilities.methods``; every one runs on the RPC pool.
_METHODS = (
    "groups.capabilities", "groups.list", "groups.list_all", "groups.create", "groups.state", "groups.send",
    "groups.rename", "groups.members.update", "groups.context", "groups.log", "groups.disband", "groups.replicate", "groups.replica_state",
    "groups.promote", "groups.demote", "groups.stop", "groups.continue", "groups.retry", "groups.approve",
    "groups.peer.invite", "groups.peer.revoke", "groups.peer.register", "groups.attachment.upload",
    "groups.attachment.download")
#: Forwarded to an owning gateway only, so local capabilities never list them.
LONG_HANDLERS = frozenset(_METHODS) | {"groups.discard", "groups.peer.seat", "groups.peer.reachable", "groups.workspace.set"}

_service_lock = threading.Lock()
_store_lock = threading.Lock()
_run_store_lock = threading.Lock()
_bound_server = None
_service = None
_store = None
_store_db = None

_WORKER_UNAVAILABLE = "Group Chat worker is unavailable. Restart the Hermes gateway and try again."
_DRIVER_UNAVAILABLE = "hosted room driver is unavailable"


def bind_server(server) -> None:
    """Bind the fully initialized server module without starting a worker."""
    global _bound_server
    _bound_server = server
    server._profile_execution_policy = _profile_execution_policy


def _active_store():
    """The store handle on the active home, reopened when the active home names another room database."""
    global _store, _store_db
    from gateway.hosted_rooms import default_db_path
    from persistence_assembly import open_persistence, profile_scope
    db_path = default_db_path()
    with _store_lock:
        if _store is None or _store_db != db_path:
            if _store is not None:
                _store.close()
            _store, _store_db = open_persistence(profile_scope()), db_path
        return _store


def start_hosted_room_service():
    """Start one process-owned hosted room service idempotently."""
    global _service
    if _bound_server is None:
        return None
    from gateway.hosted_rooms import default_db_path
    from tui_gateway.hosted_room_service import HostedRoomService
    db_path = default_db_path()
    with _service_lock:
        if _service is not None and _service.db_path != db_path:
            _service.stop(timeout=1.0)
            _service = None
        if _service is None:
            _service = HostedRoomService(_bound_server, store=_active_store(), placement="shared")
        _service.start()
        return _service


def stop_hosted_room_service(*, timeout: float = 5.0) -> bool:
    """Stop the process-owned worker without interrupting accepted turns."""
    global _service
    with _service_lock:
        service = _service
        if service is None:
            return True
        stopped = service.stop(timeout=timeout)
        if stopped and _service is service:
            _service = None
        return stopped


def get_hosted_room_service():
    """Return the active service, if its lifecycle owner started it."""
    service = _service
    if service is None:
        return None
    try:
        status = service.runtime.status()
    except Exception:
        return None
    return service if status.get("running") and not status.get("stopping") else None


def _profile_name() -> str:
    return (os.getenv("HERMES_PROFILE") or "default").strip() or "default"


def _current_profile() -> str:
    return str(_bound_server._current_profile_name() or "").strip()


def _foreign_profile_home(profile: str):
    """Home of a routed profile other than the process's own, or ``ValueError``."""
    home = _bound_server._profile_home(profile)
    if home is None:
        raise ValueError(f"profile '{profile}' is unavailable")
    return home


def _requested_profile(params: dict) -> str:
    requested = str(params.get("profile") or "").strip()
    if not requested:
        return _profile_name()
    if _bound_server is None:
        raise ValueError("profile routing is unavailable")
    if requested == _current_profile():
        return requested
    _foreign_profile_home(requested)
    return str(_bound_server._response_profile_name(requested) or requested)


def _api_server_key(profile: str | None = None) -> str:
    # Published onto the server by methods_bot_relay.register (an explicit routed profile is
    # authoritative: never borrow the process profile's key on a multiplexed gateway).
    if profile and _bound_server is not None and profile != _current_profile():
        from agent.secret_scope import build_profile_secret_scope
        home = _bound_server._profile_home(profile)
        if home is None:
            return ""
        return str(build_profile_secret_scope(home).get("API_SERVER_KEY") or "").strip()
    scoped = ""
    with contextlib.suppress(Exception):
        from agent.secret_scope import get_secret
        scoped = (get_secret("API_SERVER_KEY", "") or "").strip()
    return scoped or (os.getenv("API_SERVER_KEY") or "").strip()


def _profile_execution_policy(profile: str) -> dict:
    """Resolve execution policy under the exact multiplexed profile's FULL runtime scope: the policy
    reads provider credentials (``_xai_credentials_present`` -> ``get_env_value``), which under a
    home-only override resolved from the launch process env (or raised once hosting fails closed)."""
    from gateway.hosted_room_execution_policy import execution_policy_mapping
    if _bound_server is None:
        return execution_policy_mapping(target_profile=profile)
    home = None if profile in {_current_profile(), _profile_name()} else _foreign_profile_home(profile)
    with _bound_server._session_profile_runtime_scope({"profile_home": str(home) if home else None}):
        return execution_policy_mapping(target_profile=profile)


def _room_link_run_storage_durable() -> bool:
    """Return whether peer-run replay survives this gateway process."""
    if _bound_server is None:
        # Embedded callers without a bound server expose no peer-run transport.
        return True
    store = getattr(_bound_server, "_run_idempotency_store", None)
    if store is None:
        # This process does not construct the API adapter that owns the store; open the
        # same shared SQLite store lazily so negotiation reflects the real replay boundary.
        from gateway.platforms.api_server_run_idempotency import RunIdempotencyStore
        with _run_store_lock:
            store = getattr(_bound_server, "_run_idempotency_store", None)
            if store is None:
                store = _bound_server._run_idempotency_store = RunIdempotencyStore()
    return bool(getattr(store, "durable", False))


def _local_catalog(installation_id: str, profile: str, execution_policy: dict) -> dict:
    """Advertise this gateway's direct-only, text-only RoomLink catalog."""
    from gateway.hosted_room_peer import PROTOCOL_VERSION, local_catalog_mapping
    return local_catalog_mapping(
        installation_id=installation_id, protocol_versions=(PROTOCOL_VERSION,),
        link_modes=("direct",), text=True, attachments=False, target_profile=profile,
        execution_policy=execution_policy)


def _grant_expiry(claims: dict) -> float:
    return float(claims.get("status_expires_at", claims["expires_at"]))


def _include_disbanded(params: dict) -> bool:
    return params.get("include_disbanded") is True


def _room_error_class(replica_only: bool) -> type:
    from persistence.gateway.hosted_rooms import HostedRoomError, ReplicaError
    return ReplicaError if replica_only else HostedRoomError


def _room_method(
    name: str, *, code: int, room_code: int | None = None, replica_only: bool = False,
    with_reason: bool = True, service_code: int | None = None,
    service_message: str = _DRIVER_UNAVAILABLE, store: bool = False, admits: bool = False):
    """Register ``fn`` under ``name`` with the shared hosted-room error envelope.
    ``service_code``: the live service is required (else that error) and passed as a third
    argument; ``store``: the active home's store handle follows. ``room_code`` maps ``HostedRoomError``
    (only ``ReplicaError`` when ``replica_only``) to a client error with ``{"reason"}`` data
    when ``with_reason``; anything else maps to ``code``. A refusal that admitted nothing of
    the request (``admits``: no service to take it; or an error marked ``admitted = False``)
    adds ``{"admitted": false}``."""
    error_class = _room_error_class  # closure cell: handlers run under server.py globals
    owner_call = _forward_to_owner

    def dec(fn):
        def handler(rid, params: dict, _active_store=_active_store) -> dict:
            if (forwarded := owner_call(rid, name, params)) is not None:
                return forwarded
            args = (rid, params)
            if service_code is not None:
                service = get_hosted_room_service()
                if service is None:
                    return _err(rid, service_code, service_message, {"admitted": False} if admits else None)
                args += (service,)
            if store:
                args += (_active_store(),)
            try:
                return fn(*args)
            except Exception as exc:
                data = {"admitted": False} if getattr(exc, "admitted", None) is False else {}
                if room_code is not None and isinstance(exc, error_class(replica_only)):
                    reason = getattr(exc, "reason", None) if with_reason else None
                    if reason:
                        data = {"reason": reason, **data}
                    return _err(rid, room_code, str(exc), data or None)
                return _err(rid, code, str(exc), data or None)
        handler.__doc__ = fn.__doc__
        return method(name)(handler)
    return dec


@method("groups.capabilities")
def _(rid, params: dict, _catalog=_local_catalog, _methods=_METHODS, _owner=_forward_to_owner) -> dict:
    """Describe the hosted-room protocol implemented by this gateway."""
    if (forwarded := _owner(rid, "groups.capabilities", params)) is not None:
        return forwarded
    from gateway.hosted_rooms import MAX_LOG_LIMIT, PROTOCOL_VERSION, local_authority_gateway_id
    service = get_hosted_room_service()
    driver_ready = bool(service and service.runtime.status()["running"])
    # The first missing piece, named as gateway/session_group_peers.py::room_link names it: an
    # approvals-off profile is a policy refusal, not a missing room key.
    reason = "gateway_roomlink_secret_unavailable"
    try:
        from gateway.hosted_room_peer import gateway_room_grant_secret
        profile = _requested_profile(params)
        reason = "durable_run_storage_required"
        if not _room_link_run_storage_durable():
            raise ValueError("durable run idempotency storage is required")
        reason = "gateway_roomlink_secret_unavailable"
        gateway_room_grant_secret()
        reason = "execution_policy_unsupported"
        policy = _profile_execution_policy(profile)
        catalog = _catalog(local_authority_gateway_id(), profile, policy)
        room_link = {
            "enabled": True, "profile": profile, "catalog": catalog,
            "endpoint": catalog["endpoint"]}
    except Exception:
        room_link = {"enabled": False, "reason": reason}
    return _ok(rid, {
        "protocol_version": PROTOCOL_VERSION, "driver": driver_ready,
        "persistent_process": bool(room_link.get("catalog", {}).get("persistent_process", False)),
        "authority_gateway_id": local_authority_gateway_id(), "room_link": room_link,
        "features": [
            "authority_epoch", "coordinator_fencing", "room_identity", "monotonic_log",
            "idempotent_send", "replayable_disband", "typed_events", "actor_identity",
            "log_replication", "authority_takeover"],
        "methods": list(_methods), "max_log_limit": MAX_LOG_LIMIT,
        "seatable_profiles": list(service.local_profiles()) if driver_ready else []})


@_room_method("groups.peer.invite", code=4120, store=True)
def _(rid, params: dict, store, _catalog=_local_catalog, _expiry=_grant_expiry) -> dict:
    """Mint one target-issued room/profile grant for a prospective home."""
    from gateway.hosted_room_peer import (
        decode_room_grant, gateway_room_grant_secret, issue_room_grant)
    from gateway.hosted_rooms import local_authority_gateway_id, reserve_peer_room
    if not _room_link_run_storage_durable():
        raise ValueError("durable run idempotency storage is required")
    installation_id = local_authority_gateway_id()
    profile = _requested_profile(params)
    ttl = float(params.get("ttl_seconds", 3600))
    if not 60 <= ttl <= 24 * 60 * 60:
        raise ValueError("ttl_seconds must be between 60 and 86400")
    grant_secret = gateway_room_grant_secret()
    execution_policy = _profile_execution_policy(profile)
    token = issue_room_grant(
        grant_secret, grant_id=str(params.get("grant_id") or f"grant-{os.urandom(16).hex()}"),
        room_id=str(params.get("room_id") or ""),
        home_install_id=str(params.get("home_install_id") or ""),
        authority_gateway_id=str(params.get("authority_gateway_id") or ""),
        authority_epoch=int(params.get("authority_epoch") or 0),
        member_id=str(params.get("member_id") or ""), target_install_id=installation_id,
        target_profile=profile, execution_policy_digest=execution_policy["policy_digest"],
        ttl_seconds=ttl)
    claims = decode_room_grant(grant_secret, token, permission="status")
    reserve_peer_room(store, placement="shared", claims=claims, expires_at=_expiry(claims))
    catalog = _catalog(installation_id, profile, execution_policy)
    return _ok(rid, {
        "grant": token, "target_profile": profile, "catalog": catalog,
        "endpoint": catalog["endpoint"]})


@_room_method("groups.peer.revoke", code=4122, store=True)
def _(rid, params: dict, store, _expiry=_grant_expiry) -> dict:
    """Revoke one target-issued grant using its exact profile scope."""
    from gateway.hosted_room_peer import decode_room_grant, gateway_room_grant_secret
    from gateway.hosted_rooms import local_authority_gateway_id, revoke_room_grant_scope
    profile = _requested_profile(params)
    claims = decode_room_grant(
        gateway_room_grant_secret(), str(params.get("grant") or ""), permission="status")
    if (claims["target_profile"] != profile
            or claims["target_install_id"] != local_authority_gateway_id()):
        raise ValueError("room grant target does not match this profile")
    revoke_room_grant_scope(store, placement="shared", claims=claims, expires_at=_expiry(claims))
    return _ok(rid, {"revoked": True})


@_room_method("groups.peer.register", code=5120, service_code=4121)
def _(rid, params: dict, service) -> dict:
    """Register and probe one scoped target route on the room home."""
    from gateway.hosted_room_peer import (
        GatewayRoomCatalog, PROTOCOL_VERSION as ROOM_LINK_PROTOCOL_VERSION,
        room_grant_matches_scope, validate_room_link_url)
    from gateway.hosted_rooms import local_authority_gateway_id, room_state
    from persistence.gateway.hosted_rooms import AuthorityConflictError, OwedRevokesFullError, RoomNotFoundError
    from tui_gateway.hosted_room_peer_http import PeerRunsHTTPClient
    from tui_gateway.hosted_room_peer_transport import PeerMemberRoute, route_identity
    target_url, transport_security = validate_room_link_url(params.get("target_url"))
    catalog = GatewayRoomCatalog.from_mapping(params.get("catalog"))
    if ROOM_LINK_PROTOCOL_VERSION not in catalog.protocol_versions:
        raise ValueError(f"target does not support RoomLink protocol v{ROOM_LINK_PROTOCOL_VERSION}")
    if "direct" not in catalog.link_modes:
        raise ValueError("target does not support a direct RoomLink")
    target_profile = str(params.get("target_profile") or "")
    grant = str(params.get("grant") or "")
    room_id = str(params.get("room_id") or "")
    member_id = str(params.get("member_id") or "")

    def owe() -> None:
        # Owed at the URL this handler probes (``hermes serve`` takes the caller's URL, as it always
        # has), so a grant it was handed is never forgotten while it could still pass.
        service.owe_grant_revoke(room_id=room_id, member_id=member_id, target_url=target_url, grant=grant)
    from tui_gateway.hosted_room_service import route_publication_lock

    def check_grant_scope(room) -> None:
        if not room_grant_matches_scope(
                grant, room_id=room_id, member_id=member_id, home_install_id=local_authority_gateway_id(),
                authority_gateway_id=room["authority_gateway_id"], authority_epoch=room["authority_epoch"]):
            raise ValueError("group chat grant scope does not match this route")

    @contextlib.contextmanager
    def publication():
        from persistence.core.errors import AuthorityRefusal
        try:
            with route_publication_lock(service):
                yield
        except AuthorityRefusal as exc:
            if exc.reason == "room_disbanding_retry":
                check_grant_scope(room_state(service.store, placement=service.placement, room_id=room_id, include_disbanded=True))
                # After releasing the lock: an ended room at capacity revokes at the member now.
                service.hold_grant_revoke(room_id=room_id, member_id=member_id, target_url=target_url, grant=grant)
            raise

    def authorize_publication():
        check = getattr(service, "route_authority", None)
        if check is not None:
            check(room_id)

    try:
        with publication():
            authorize_publication()
            home_room = room_state(service.store, placement=service.placement, room_id=room_id)
    except RoomNotFoundError:
        ended = getattr(service, "ended_room", None)
        if ended is not None and (room := ended(room_id)) is not None:  # disbanded first: owed, never probed
            check_grant_scope(room)
            owe()
        raise
    client = PeerRunsHTTPClient(
        base_url=target_url, api_key="", receipt_store=service.store, receipt_placement=service.placement)
    probe = client.probe(grant=grant)
    # Frozen dataclass equality: an equal live catalog already passed the checks above.
    if GatewayRoomCatalog.from_mapping(probe.get("catalog")) != catalog:
        raise ValueError("target capability catalog changed during setup")
    home_install_id = local_authority_gateway_id()
    expected_scope = {
        "room_id": room_id, "home_install_id": home_install_id,
        "authority_gateway_id": home_room.get("authority_gateway_id"),
        "member_id": member_id, "target_profile": target_profile}
    if (any(probe.get(k) != v for k, v in expected_scope.items())
            or int(probe.get("authority_epoch") or 0)
            != int(home_room.get("authority_epoch") or 0)):
        raise ValueError("group chat grant scope does not match this route")
    # A caller may still choose the identity; otherwise the route keeps one across re-registration.
    cancellation_scope_id, trace_id = route_identity(
        store=service.store, placement=service.placement, home_install_id=home_install_id, room_id=room_id, member_id=member_id)
    route = PeerMemberRoute(
        home_install_id=home_install_id, member_id=member_id,
        target_install_id=catalog.installation_id, target_profile=target_profile,
        capability_digest=catalog.catalog_digest,
        execution_policy_digest=catalog.execution_policy.policy_digest,
        cancellation_scope_id=str(params.get("cancellation_scope_id") or cancellation_scope_id),
        trace_id=str(params.get("trace_id") or trace_id), grant=grant)
    refused = None
    with publication():
        # The probe took time: publish only while the room is still the one it was checked against.
        try:
            authorize_publication()
            live = room_state(service.store, placement=service.placement, room_id=room_id)
        except (RoomNotFoundError, AuthorityConflictError):
            live = None
        if live is not None and (live["authority_gateway_id"], live["authority_epoch"]) == (
                home_room["authority_gateway_id"], home_room["authority_epoch"]):
            try:
                service.register_peer_route(
                    room_id=room_id, member_id=member_id, route=route, client=client, target_url=target_url,
                    catalog=catalog, repin_member=True)
            except OwedRevokesFullError as exc:  # the replaced grant's revoke found no room
                refused = exc
        else:  # ended or moved after the probe, which showed the member this grant
            refused = RoomNotFoundError("hosted room ended or moved during registration")
    if refused is not None:
        owe()  # outside the lock: with no room left to record it, the grant is revoked now
        raise refused
    return _ok(rid, {
        "registered": True, "mode": "direct", "transport_security": transport_security,
        "target_install_id": catalog.installation_id, "target_profile": target_profile})


def _shared_room_page(params: dict, store) -> dict:
    from gateway.hosted_rooms import MAX_ROOM_LIST_LIMIT, list_rooms
    from tui_gateway.methods_groups_forward import local_rooms
    limit = params.get("limit", MAX_ROOM_LIST_LIMIT)
    offset = params.get("offset", 0)
    rooms = list_rooms(
        store, placement="shared", include_disbanded=params.get("include_disbanded") is True, limit=limit,
        offset=offset)
    return {"rooms": local_rooms(rooms), "next_offset": offset + limit if len(rooms) == limit else None}


@_room_method("groups.list", code=5110, store=True)
def _(rid, params: dict, store, _page=_shared_room_page) -> dict:
    """List rooms hosted by this gateway."""
    return _ok(rid, _page(params, store))


@_room_method("groups.list_all", code=5110, store=True)
def _(rid, params: dict, store, _page=_shared_room_page, _profile=_requested_profile) -> dict:
    """``groups.list`` for every profile at once. This backend keeps one shared room store, so the
    rows are the same and each names the asking profile; an owning gateway answers per profile."""
    page = _page(params, store)
    profile = _profile(params)
    rooms = [{**room, "profile": profile} for room in page["rooms"]]
    return _ok(rid, {**page, "rooms": rooms})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@_room_method(
    "groups.create", code=5111, room_code=4110, service_code=4123,
    service_message=_WORKER_UNAVAILABLE)
def _(rid, params: dict, service) -> dict:
    """Create a hosted room idempotently; authority is this gateway's stable install identity."""
    room = service.create_room(
        room_id=params.get("room_id"), name=params.get("name"), members=params.get("members"))
    return _ok(rid, {"room": room})


@_room_method("groups.members.update", code=5127, room_code=4129, service_code=4123)
def _(rid, params: dict, service) -> dict:
    """Edit an idle hosted room's roster without replacing it."""
    edited = service.replace_members(room_id=params.get("room_id"), event_id=params.get("event_id"),
                                     expected_revision=params.get("expected_revision"), members=params.get("members"))
    return _ok(rid, {"room": edited})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@_room_method("groups.state", code=5115, room_code=4114, store=True)
def _(rid, params: dict, store) -> dict:
    """Return one hosted room's replay cursor and fenced authority state."""
    from gateway.hosted_rooms import room_state
    room = room_state(
        store, placement="shared", room_id=params.get("room_id"),
        include_disbanded=params.get("include_disbanded") is True)
    from gateway.hosted_room_context import groups_state_result
    return _ok(rid, groups_state_result(store, room, get_hosted_room_service(), placement="shared"))


@_room_method(
    "groups.send", code=5112, room_code=4111, service_code=4123,
    service_message=_WORKER_UNAVAILABLE, admits=True)
def _(rid, params: dict, service) -> dict:
    """Append one typed event idempotently (inert ``message.user`` only; actor is server-owned)."""
    from gateway.hosted_rooms import user_event_id
    client_event_id = params.get("event_id")
    event = service.send(
        room_id=params.get("room_id"), event_id=user_event_id(client_event_id),
        payload=params.get("payload"))
    return _ok(rid, {
        "event": event, "client_event_id": client_event_id, "accepted": True,
        "driver_started": True})


@_room_method(
    "groups.attachment.upload", code=5121, room_code=4125, service_code=4123,
    service_message=_WORKER_UNAVAILABLE)
def _(rid, params: dict, service) -> dict:
    """Retain one composer file for a later ``groups.send`` manifest (same store as the gateway route)."""
    from gateway.session_hosted_attachments import store_upload
    room_id = params.get("room_id")
    service._owned_authority(room_id)
    service._room(room_id)
    return _ok(rid, store_upload(service, room_id, params))


@_room_method("groups.attachment.download", code=5123, room_code=4126, service_code=4115)
def _(rid, params: dict, service) -> dict:
    """Read one committed room file for a viewer of this gateway's room."""
    from gateway.session_hosted_attachments import read_download
    room_id = params.get("room_id")
    service._room(room_id)
    return _ok(rid, read_download(service, room_id, params))


@_room_method(
    "groups.disband", code=5114, room_code=4113, service_code=4123,
    service_message=_WORKER_UNAVAILABLE)
def _(rid, params: dict, service) -> dict:
    """Permanently tombstone a hosted room id."""
    from gateway.hosted_rooms import _room_id, disband_room, local_authority_gateway_id, room_state
    from persistence.gateway.hosted_rooms import (
        AuthorityConflictError, RoomHeldGrantsPendingError, RoomHistoryExpiredError)
    room_id = _room_id(params.get("room_id"))

    def disband_with_state(state: dict | None = None) -> dict:
        local_gateway_id = local_authority_gateway_id()
        if state is not None and str(state["authority_gateway_id"]) != local_gateway_id:
            raise AuthorityConflictError("This Group Chat is managed by another gateway.")
        tombstone = disband_room(
            service.store, placement=service.placement, room_id=room_id,
            expected_gateway_id=str(local_gateway_id),
            expected_epoch=int(state["authority_epoch"] if state is not None else 1))
        return _ok(rid, {"tombstone": tombstone})
    try:
        existing = room_state(
            service.store, placement=service.placement, room_id=room_id, include_disbanded=True)
    except RoomHistoryExpiredError:
        return disband_with_state()
    if existing.get("disbanded_at") is not None:
        return disband_with_state(existing)
    from tui_gateway.hosted_room_service import disband_fence, route_publication_lock
    with disband_fence(service, room_id):
        service.stop_room(
            room_id, cancel_id=str(params.get("cancel_id") or "room-disbanded"),
            require_acknowledged=True)
        from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError
        from tui_gateway.hosted_room_service import RoomDisbandRefusedError
        for attempt in range(3):
            try:
                service.revoke_room_routes(room_id)
            except PeerRunsHTTPError as exc:
                raise RoomDisbandRefusedError(
                    "peer_unreachable", "The member could not be reached; retry Disband when it is available.") from exc
            try:
                with route_publication_lock(service):
                    existing = room_state(service.store, placement=service.placement, room_id=room_id, include_disbanded=True)
                    return disband_with_state(existing)
            except RoomHeldGrantsPendingError:
                if attempt == 2:
                    raise


@_room_method("groups.stop", code=5116, service_code=4115)
def _(rid, params: dict, service) -> dict:
    """Durably cancel queued or running work for one hosted room."""
    count = service.stop_room(
        str(params.get("room_id") or ""), cancel_id=str(params.get("cancel_id") or uuid.uuid4().hex))
    return _ok(rid, {"cancelled": count})


@_room_method("groups.continue", code=5126, room_code=4128, service_code=4115)
def _(rid, params: dict, service) -> dict:
    """Grant a discussion paused at its cap one more budget of rounds and messages."""
    event = service.continue_room(
        str(params.get("room_id") or ""), discussion_event_id=str(params.get("discussion_event_id") or ""))
    return _ok(rid, {"continued": True, "event": event})


@_room_method("groups.approve", code=5119, service_code=4115)
def _(rid, params: dict, service) -> dict:
    """Resolve one exact approval requested by a local or peer room member."""
    result = service.approve_room_task(
        str(params.get("room_id") or ""), member_id=str(params.get("member_id") or ""),
        task_id=str(params.get("task_id") or ""),
        execution_generation=int(params.get("execution_generation") or 0),
        choice=str(params.get("choice") or ""), request_id=str(params.get("request_id") or ""))
    return _ok(rid, {"approved": True, "result": result})


@_room_method("groups.retry", code=5118, service_code=4115)
def _(rid, params: dict, service) -> dict:
    """Retry one indeterminate room task after explicit user confirmation."""
    task = service.retry_room_task(
        str(params.get("room_id") or ""), task_id=str(params.get("task_id") or ""),
        member_id=params.get("member_id"), execution_generation=params.get("execution_generation"))
    if not isinstance(task, dict):
        task = {}
    identity = task.get("identity")
    receipt = {
        **{f: str(getattr(identity, f, "") or "")
           for f in ("room_id", "task_id", "thread_id", "turn_id")},
        "status": str(task.get("status") or ""),
        "execution_generation": int(task.get("execution_generation") or 0),
        "cancel_generation": int(task.get("cancel_generation") or 0)}
    return _ok(rid, {"retried": True, "task": receipt})


@_room_method("groups.workspace.set", code=5128)
def _(rid, params: dict) -> dict:
    """Only the owning gateway can change the working directory for its members."""
    return _err(rid, 4127, "Only the owning gateway can set this Group Chat's working directory.")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@_room_method("groups.discard", code=5125)
def _(rid, params: dict) -> dict:
    """Discard one indeterminate room task: forwarded to the gateway that owns the room, the only
    runtime that offers Discard; a room this backend drives itself never shows the action."""
    return _err(rid, 4127, "Only the Hermes gateway that owns this Group Chat can discard its work.")


@_room_method("groups.peer.seat", code=5126)
def _(rid, params: dict) -> dict:
    """Seat a member from a saved machine: forwarded to the gateway that owns the room."""
    return _err(rid, 4128, "Start the Hermes gateway to add a Bot from another machine.")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@_room_method("groups.peer.reachable", code=5126)
def _(rid, params: dict) -> dict:
    """Which saved machines can lend a Bot: forwarded to the gateway that would own the room."""
    return _err(rid, 4128, "Start the Hermes gateway to add a Bot from another machine.")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


def _passthrough(
    name: str, module: str, fn_name: str, doc: str, *, code: int, room_code: int,
    params: tuple, replica_only: bool = False, wrap: str | None = None) -> None:
    """Register a method whose result is ``module.fn(store, placement="shared", **params)`` verbatim (or
    under key ``wrap``). ``params`` items are ``key`` (-> ``params.get(key)``) or ``(key, extractor)``."""
    @_room_method(
        name, code=code, room_code=room_code, replica_only=replica_only,
        with_reason=not replica_only, store=True)
    def handler(rid, params_in: dict, target, _import=importlib.import_module) -> dict:
        kwargs = {
            (spec if isinstance(spec, str) else spec[0]):
            (params_in.get(spec) if isinstance(spec, str) else spec[1](params_in))
            for spec in params}
        result = getattr(_import(module), fn_name)(target, placement="shared", **kwargs)
        return _ok(rid, {wrap: result} if wrap else result)
    handler.__doc__ = doc


_passthrough(
    "groups.rename", "gateway.hosted_rooms", "rename_room",
    """Rename one hosted room atomically with its replay event.""",
    code=5117, room_code=4117, params=("room_id", "event_id", "name"), wrap="room")
_passthrough(
    "groups.context", "gateway.hosted_room_context", "set_room_context",
    """Set one hosted room's purpose, shared notes and routing (``everyone`` or ``lead``).""",
    code=5121, room_code=4125, params=("room_id", "event_id", "purpose", "notes", "routing", "lead_member_id"))
_passthrough(
    "groups.log", "gateway.hosted_rooms", "read_events",
    """Return a monotonic room-log delta after ``since_seq``.""",
    code=5113, room_code=4112,
    params=(
        "room_id", ("since_seq", lambda p: p.get("since_seq", 0)),
        ("limit", lambda p: p.get("limit", 100)), ("include_disbanded", _include_disbanded)))
_passthrough(
    "groups.replicate", "gateway.hosted_room_replicas", "ingest_page",
    """Persist one authority-stamped replay page (a verbatim ``groups.log`` result) into
    the local replica store; idempotent, refuses sequence gaps and epoch regressions.""",
    code=5116, room_code=4116, params=("room_id", "room_name", "members", "page"),
    replica_only=True)
_passthrough(
    "groups.replica_state", "gateway.hosted_room_replicas", "replica_state",
    """Report the local replica's coverage and authority lineage.""",
    code=5117, room_code=4117, params=("room_id",), replica_only=True)


@_room_method("groups.promote", code=5118, room_code=4118, with_reason=False, store=True)
def _(rid, params: dict, store) -> dict:
    """Continue a replicated room on THIS gateway at ``epoch + 1``. Requires ``confirm:
    true`` — the caller asserts the previous authority can no longer commit."""
    from gateway.hosted_room_replicas import promote_replica
    if params.get("confirm") is not True:
        return _err(rid, 4118, "promotion requires confirm=true acknowledging the previous "
                    "authority can no longer commit")
    reason = params.get("reason", "authority-unreachable")
    return _ok(rid, promote_replica(store, placement="shared", room_id=params.get("room_id"), reason=reason))


_passthrough(
    "groups.demote", "gateway.hosted_room_replicas", "demote_room",
    """Fence this gateway's stale room authority against a proven newer epoch.""",
    code=5119, room_code=4119, params=("room_id", "observed_gateway_id", "observed_epoch"),
    replica_only=True)


def register(server) -> None:
    _registry.install(server)
