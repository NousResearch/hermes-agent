"""RoomLink room-member grants and capability HTTP handlers."""

from __future__ import annotations

import sqlite3
import time
import uuid
from typing import Any, Optional

from persistence import STORE_FAILURES

try:
    from aiohttp import web
except ImportError:
    web = None  # type: ignore[assignment]


class RoomGrantReauthorizationRequired(ValueError):
    """A validly signed room grant was revoked or superseded."""


def _json_error(_openai_error, message: str, *, status: int, **error_kwargs) -> web.Response:
    """JSON error response built with the injected ``_openai_error`` envelope builder."""
    return web.json_response(_openai_error(message, **error_kwargs), status=status)


def _require_unchanged_execution_policy(claims: dict[str, Any], execution_policy: dict[str, Any]) -> None:
    """Keep renewal from silently granting a changed execution policy."""
    if str(execution_policy.get("policy_digest") or "") != str(claims.get("execution_policy_digest") or ""):
        raise RoomGrantReauthorizationRequired("room execution policy changed")


def _room_grant_error_response(exc: Optional[Exception] = None, *, _openai_error) -> web.Response:
    """401 invalid grant, or 403 reauthorization-required for a revoked/superseded grant."""
    if isinstance(exc, RoomGrantReauthorizationRequired):
        message, code, status = "Room authorization needs to be renewed.", "room_reauthorization_required", 403
    else:
        message, code, status = "Room authorization is invalid or expired.", "invalid_room_grant", 401
    return _json_error(_openai_error, message, err_type="gateway_auth_error", code=code, status=status)


def _hard_expiry(claims: dict[str, Any]) -> float:
    return float(claims.get("status_expires_at", claims["expires_at"]))


_ROOM_IDENTITY_FIELDS = ("room_id", "home_install_id", "authority_gateway_id", "authority_epoch", "member_id")


def _room_identity(source: dict[str, Any], *, coerce: bool = False) -> dict[str, Any]:
    """Room-authority kwargs for ``issue_room_grant``; *coerce* applies ``str``/``int`` to raw body values."""
    text = str if coerce else (lambda v: v)
    return {k: int(source[k]) if k == "authority_epoch" else text(source[k]) for k in _ROOM_IDENTITY_FIELDS}


def request_target_profile(_api_request_profile) -> str:
    """The served profile this request runs as: its ``/p/<profile>/`` prefix, else the listener's
    own profile (``default`` on a multiplexed host, the launch profile of a single-profile one)."""
    from gateway.session_authorities import served_profile_name
    from hermes_constants import get_hermes_home
    return _api_request_profile.get() or served_profile_name(get_hermes_home())


def _local_target(claims: dict[str, Any] | None, _api_request_profile) -> tuple[str, str]:
    """Return ``(profile, installation_id)`` for this gateway; *claims* must target it."""
    from gateway import hosted_rooms
    profile = request_target_profile(_api_request_profile)
    installation_id = hosted_rooms.local_authority_gateway_id()
    if claims is not None and (claims["target_profile"], claims["target_install_id"]) != (profile, installation_id):
        raise ValueError("room grant target does not match this profile")
    return profile, installation_id


def _local_room_catalog(self, profile: str, installation_id: str) -> tuple[dict, dict]:
    """Return ``(execution_policy, catalog)`` for this gateway's *profile*."""
    from gateway.hosted_room_peer import PROTOCOL_VERSION, catalog_mapping, served_room_link_endpoint
    from gateway.hosted_room_execution_policy import execution_policy_mapping
    with self._profile_scope(profile):
        execution_policy = execution_policy_mapping(target_profile=profile)
    endpoint = served_room_link_endpoint(profile)
    # The digest rooms pinned covers link_modes: with an address it stays "direct" as it always was, or
    # every room joined before saved-machine links would need its bots added again after an update.
    # groups.capabilities' ``saved_machine_link`` feature says relay works too.
    catalog = catalog_mapping(
        installation_id=installation_id, protocol_versions=(PROTOCOL_VERSION,), endpoint=endpoint,
        link_modes=("direct",) if endpoint["available"] else ("relay",),
        persistent_process=True, text=True, attachments=False, target_profile=profile,
        execution_policy=execution_policy)
    return execution_policy, catalog


def _http_routes(self) -> list[tuple[str, str, Any]]:
    return [
        ("POST", "/v1/room-members/invitations", self._handle_room_member_invitation),
        ("GET", "/v1/room-members/capabilities", self._handle_room_member_capabilities),
        ("POST", "/v1/room-members/grants/refresh", self._handle_room_member_grant_refresh),
        ("POST", "/v1/room-members/grants/revoke", self._handle_room_member_grant_revoke),
        ("POST", "/v1/room-members/runs/close", _run_close_route(self))]


def _run_close_route(self):
    async def handler(request):
        return await _handle_room_member_run_close(self, request)  # looked up per call: test seam
    return handler


def _room_grant_token(request: web.Request) -> str:
    scheme, separator, token = str(request.headers.get("Authorization") or "").partition(" ")
    return token.strip() if separator and scheme.lower() == "hermesroom" else ""


def _room_grant_secret(self) -> bytes:
    from gateway.hosted_room_peer import gateway_room_grant_secret
    return gateway_room_grant_secret()


def _decode_request_grant(self, request: web.Request, *, permission: str) -> dict[str, Any]:
    """Signature/scope/horizon check only (no revocation lookup)."""
    from gateway.hosted_room_peer import decode_room_grant
    token = self._room_grant_token(request)
    if not token:
        raise ValueError("room grant is missing")
    return decode_room_grant(self._room_grant_secret(), token, permission=permission)


def _room_store():
    """A handle on the active home's store; its ``'shared'`` placement is the install's hosted-room file."""
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope())


def _room_grant_claims(self, request: web.Request, *, permission: str) -> dict[str, Any]:
    claims = _decode_request_grant(self, request, permission=permission)
    from gateway import hosted_rooms
    with _room_store() as store:
        if hosted_rooms.room_grant_is_revoked(store, placement="shared", claims=claims):
            raise RoomGrantReauthorizationRequired("room grant is revoked")
        if not hosted_rooms.peer_room_grant_is_current(store, placement="shared", claims=claims):
            raise RoomGrantReauthorizationRequired("room grant is no longer current")
    return claims


def room_run_claims(self, request: web.Request, *, permission: str) -> dict[str, Any]:
    """Claims of a grant presented to a run route: it answers only on its own profile's route
    (``/p/<target_profile>/``), so the runs, stops and approvals it reaches are that profile's."""
    from gateway.platforms.api_server import _api_request_profile
    claims = self._room_grant_claims(request, permission=permission)
    _local_target(claims, _api_request_profile)
    return claims


async def _handle_room_member_invitation(
    self, request: web.Request, *, _openai_error, _api_request_profile) -> web.Response:
    """Mint a short-lived room/profile grant for a trusted home gateway."""
    auth_err = self._check_auth(request)
    if auth_err:
        return auth_err
    body, error = await self._read_json_body(request)
    if error:
        return error
    required = set(_ROOM_IDENTITY_FIELDS)
    allowed = required | {"grant_id", "ttl_seconds", "status_ttl_seconds"}
    if set(body) - allowed or not required <= set(body):
        return _json_error(
            _openai_error, "Invitation is missing required room authority fields.",
            code="invalid_room_invitation", status=400)
    try:
        profile, _ = _local_target(None, _api_request_profile)
        invitation = _issue_invitation(self, body, profile)
    except (OSError, RuntimeError, sqlite3.Error, *STORE_FAILURES, TypeError, ValueError) as exc:
        return _json_error(_openai_error, str(exc), code="invalid_room_invitation", status=400)
    return web.json_response({"object": "hermes.room_member.invitation", **invitation}, status=201)


def _issue_invitation(self, body: dict[str, Any], profile: str) -> dict[str, Any]:
    """Mint and reserve one room grant for *profile*: the API-key route and ``groups.peer.invite``."""
    from gateway import hosted_rooms
    from gateway.hosted_room_peer import decode_room_grant, issue_room_grant
    target_install_id = hosted_rooms.local_authority_gateway_id()
    ttl = float(body.get("ttl_seconds", 3600))
    if not 60 <= ttl <= 24 * 60 * 60:
        raise ValueError("ttl_seconds must be between 60 and 86400")
    status_ttl = float(body.get("status_ttl_seconds", ttl))
    if not ttl <= status_ttl <= 30 * 24 * 60 * 60:
        raise ValueError("status_ttl_seconds must be at least ttl_seconds and no more than 2592000")
    execution_policy, catalog = _local_room_catalog(self, profile, target_install_id)
    token = issue_room_grant(
        self._room_grant_secret(),
        grant_id=str(body.get("grant_id") or f"grant-{uuid.uuid4().hex}"),
        **_room_identity(body, coerce=True),
        target_install_id=target_install_id, target_profile=profile,
        execution_policy_digest=execution_policy["policy_digest"], issued_at=time.time(),
        ttl_seconds=ttl, status_ttl_seconds=status_ttl)
    claims = decode_room_grant(self._room_grant_secret(), token, permission="status")
    with _room_store() as store:
        hosted_rooms.reserve_peer_room(store, placement="shared", claims=claims, expires_at=_hard_expiry(claims))
    return {"grant": token, "target_profile": profile, "catalog": catalog,
            "expires_at": float(claims["expires_at"]), "status_expires_at": float(claims["status_expires_at"])}


async def _handle_room_member_capabilities(
    self, request: web.Request, *, _openai_error, _api_request_profile) -> web.Response:
    """Verify a scoped grant and return this target's live room catalog."""
    try:
        claims = self._room_grant_claims(request, permission="status")
        profile, installation_id = _local_target(claims, _api_request_profile)
        _, catalog = _local_room_catalog(self, profile, installation_id)
    except Exception as exc:
        return _room_grant_error_response(exc, _openai_error=_openai_error)
    return web.json_response({
        "object": "hermes.room_member.capabilities", **{k: claims[k] for k in _ROOM_IDENTITY_FIELDS},
        "target_profile": profile, "catalog": catalog})


async def _handle_room_member_grant_refresh(
    self, request: web.Request, *, _openai_error, _api_request_profile) -> web.Response:
    """Refresh dispatch access without a Desktop or broad gateway key."""
    try:
        # A status-only bearer must never mint dispatch authority: renewal needs live "dispatch".
        # The grant is verified before the body is read, as on every sibling route.
        claims = self._room_grant_claims(request, permission="dispatch")
    except Exception as exc:  # health: allow BLE001 -- any grant failure is answered as the grant's error, as the capabilities route does
        return _room_grant_error_response(exc, _openai_error=_openai_error)
    body, error = await self._read_json_body(request)
    if error:
        return error
    if set(body) - {"ttl_seconds"}:
        return _json_error(
            _openai_error, "Grant refresh accepts only ttl_seconds.",
            code="invalid_room_grant_refresh", status=400)
    try:
        from gateway.hosted_room_peer import MAX_DISPATCH_GRANT_TTL_SECONDS, issue_room_grant
        from gateway.hosted_room_execution_policy import execution_policy_mapping
        profile, installation_id = _local_target(claims, _api_request_profile)
        now = time.time()
        hard_expiry = _hard_expiry(claims)
        remaining = hard_expiry - now
        requested = float(body.get("ttl_seconds", MAX_DISPATCH_GRANT_TTL_SECONDS))
        if remaining <= 0 or requested <= 0:
            raise ValueError("room grant renewal horizon expired")
        dispatch_ttl = min(requested, MAX_DISPATCH_GRANT_TTL_SECONDS, remaining)
        with self._profile_scope(profile):
            execution_policy = execution_policy_mapping(target_profile=profile)
        _require_unchanged_execution_policy(claims, execution_policy)
        token = issue_room_grant(
            self._room_grant_secret(), grant_id=f"grant-refresh-{uuid.uuid4().hex}",
            **_room_identity(claims), target_install_id=installation_id, target_profile=profile,
            execution_policy_digest=execution_policy["policy_digest"],
            permissions=claims["permissions"], issued_at=now, ttl_seconds=dispatch_ttl,
            status_expires_at=hard_expiry)
    except Exception as exc:
        return _room_grant_error_response(exc, _openai_error=_openai_error)
    return web.json_response({
        "object": "hermes.room_member.grant", "grant": token, "expires_at": now + dispatch_ttl,
        "status_expires_at": hard_expiry, "execution_policy": execution_policy})


async def _handle_room_member_grant_revoke(
    self, request: web.Request, *, _openai_error, _api_request_profile) -> web.Response:
    """Revoke exactly the scoped grant authenticating this request."""
    from gateway import hosted_rooms
    try:
        # Idempotent: a response-lost retry authenticates with the grant just denylisted, so
        # verify signature/scope/horizon directly (not _room_grant_claims) and upsert the id.
        # The grant is verified before the body is read, as on every sibling route.
        claims = _decode_request_grant(self, request, permission="status")
        _local_target(claims, _api_request_profile)
    except (sqlite3.Error, OSError, *STORE_FAILURES):
        return _json_error(
            _openai_error, "Room grant store is unavailable.", err_type="server_error",
            code="room_grant_store_unavailable", status=503)
    except (ValueError, KeyError, TypeError):  # this grant cannot pass here: unsigned, expired, not ours
        return _room_grant_error_response(_openai_error=_openai_error)
    body, error = await self._read_json_body(request)
    if error:
        return error
    if body:
        return _json_error(
            _openai_error, "Grant revoke accepts no fields.",
            code="invalid_room_grant_revoke", status=400)
    try:
        with _room_store() as store:
            hosted_rooms.revoke_room_grant_scope(
                store, placement="shared", claims=claims, expires_at=_hard_expiry(claims))
    except (sqlite3.Error, OSError, *STORE_FAILURES):
        # This gateway's own store or secret failed: nothing was revoked and nothing is known about
        # the grant. "Invalid" here would tell a home it owes nothing, so answer a retryable fault.
        return _json_error(
            _openai_error, "Room grant store is unavailable.", err_type="server_error",
            code="room_grant_store_unavailable", status=503)
    except (ValueError, KeyError, TypeError):  # this grant cannot pass here: unsigned, expired, not ours
        return _room_grant_error_response(_openai_error=_openai_error)
    return web.json_response({"object": "hermes.room_member.grant.revocation", "revoked": True})


async def _handle_room_member_run_close(self, request: web.Request) -> web.Response:
    """Find the run one room turn's admission key started, or close that key so it never starts.

    Discard of a turn whose home lost its receipt asks this instead of replaying the admission,
    which would start the turn on a member that never had it. A closed key answers any later
    POST /v1/runs under it with ``idempotency_key_conflict``. Rides the grant's ``stop``
    permission and its own run namespace, as POST /v1/runs/{id}/stop does."""
    from gateway.platforms.api_server import _api_request_profile, _openai_error
    from gateway.platforms.api_server_runs import room_run_scope
    try:
        claims = self._room_grant_claims(request, permission="stop")
        _local_target(claims, _api_request_profile)
    except Exception as exc:  # health: allow BLE001 -- any grant failure is answered as the grant's error, as the capabilities route does
        return _room_grant_error_response(exc, _openai_error=_openai_error)
    body, error = await self._read_json_body(request)
    if error:
        return error
    task_id, generation = body.get("task_id"), body.get("execution_generation")
    if (set(body) != {"task_id", "execution_generation"} or not isinstance(task_id, str) or not task_id
            or type(generation) is not int or generation < 1):
        return _json_error(_openai_error, "Run close takes task_id and execution_generation.",
                           code="invalid_room_run_close", status=400)
    from gateway.platforms.api_server_drain import drain_gate
    try:
        outcome, record = await drain_gate(self).to_thread(
            self._run_idempotency_store.find_or_close, room_run_scope(claims), f"room:{task_id}:{generation}")
    except (sqlite3.Error, OSError):
        return _json_error(
            _openai_error, "Run store is unavailable.", err_type="server_error",
            code="run_store_unavailable", status=503)
    if outcome == "closed":
        return web.json_response({"object": "hermes.room_member.run_close", "closed": True})
    return web.json_response({"object": "hermes.room_member.run_close", "closed": False,
                              "run_id": record["run_id"]})
