"""Cross-gateway members of gateway-owned Group Chats: text-only targets on any served profile.

The target gateway's operator mints a room-scoped grant (``groups.peer.invite``) or revokes that
scope (``groups.peer.revoke``). The room's home binds the grant to the room's pinned peer member
(``groups.peer.register``), or does all of it itself over a machine it has saved (``groups.peer.seat``). Dispatch, Stop, recovery and Disband then run on the canonical hosted
service like any other member (``CanonicalHostedRoomService`` inherits the peer transport).
"""
import sqlite3
from dataclasses import replace
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

TARGET_METHODS = frozenset({'groups.peer.invite', 'groups.peer.revoke'})
_GRANT_ERRORS = frozenset({'invalid_room_grant', 'room_reauthorization_required'})


def _api_server(authority):
    from gateway.room_link_listener import api_adapters
    return next(iter(api_adapters(getattr(authority, 'runner', None))), None)


def room_link(authority):
    """Whether this gateway can host a member of another gateway's room; else the first missing piece."""
    from gateway import hosted_rooms
    from gateway.hosted_room_peer import gateway_room_grant_secret_available
    from gateway.platforms.api_server_room_grants import _local_room_catalog
    from gateway.session_authorities import served_profile_name
    # One listener (the api_server, or the gateway's internal one) serves every profile; a named profile is lent through its /p/<name> mirror.
    profile = served_profile_name(Path(authority.profile_id))
    adapter = _api_server(authority)
    if adapter is None:
        return {'enabled': False, 'reason': 'api_server_required'}
    if not getattr(getattr(adapter, '_run_idempotency_store', None), 'durable', False):
        return {'enabled': False, 'reason': 'durable_run_storage_required'}
    if not gateway_room_grant_secret_available():
        return {'enabled': False, 'reason': 'gateway_roomlink_secret_unavailable'}
    try:
        _, catalog = _local_room_catalog(adapter, profile, hosted_rooms.local_authority_gateway_id())
    except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError):
        # For example HERMES_YOLO_MODE: a remote turn must never run without approval prompts.
        return {'enabled': False, 'reason': 'execution_policy_unsupported'}
    return {'enabled': True, 'profile': profile, 'catalog': catalog, 'endpoint': catalog['endpoint']}


def dispatch_target(authority, method, params):
    """Operator-only target controls; ``room_id`` names the home's room, not a local one."""
    return (_invite if method == 'groups.peer.invite' else _revoke)(authority, params)


def _invite(authority, params):
    from gateway.platforms.api_server_room_grants import _issue_invitation
    identity = ('room_id', 'home_install_id', 'authority_gateway_id', 'member_id')
    # ``status_ttl_seconds`` is the renewal horizon (``_issue_invitation`` bounds it to ``ttl_seconds``
    # .. 30 days): the home renews the route at dispatch up to it, and never past it.
    if (not all(isinstance(params.get(k), str) and params[k] for k in identity)
            or type(params.get('authority_epoch')) is not int or not 1 <= params['authority_epoch'] < 2**63
            or any(type(params.get(k, 3600)) not in (int, float) for k in ('ttl_seconds', 'status_ttl_seconds'))):
        raise AuthorityRefusal('invalid_params')
    if not (link := room_link(authority))['enabled']:
        raise AuthorityRefusal('room_link_unavailable')
    invitation = _issue_invitation(_api_server(authority), params, link['profile'])
    return {'grant': invitation['grant'], 'target_profile': invitation['target_profile'],
            'catalog': invitation['catalog'], 'endpoint': invitation['catalog']['endpoint']}


def _revoke(authority, params):
    from gateway import hosted_rooms
    from gateway.hosted_room_peer import HostedRoomPeerError, decode_room_grant, gateway_room_grant_secret
    from gateway.session_authorities import served_profile_name
    if not isinstance(params.get('grant'), str) or not params['grant']:
        raise AuthorityRefusal('invalid_params')
    try:
        claims = decode_room_grant(gateway_room_grant_secret(), params['grant'], permission='status')
    except HostedRoomPeerError as exc:
        raise AuthorityRefusal('invalid_room_grant') from exc
    if (claims['target_profile'], claims['target_install_id']) != (
            served_profile_name(Path(authority.profile_id)), hosted_rooms.local_authority_gateway_id()):
        raise AuthorityRefusal('permission_denied')
    from gateway.session_persistence import authority_persistence
    hosted_rooms.revoke_room_grant_scope(
        authority_persistence(authority), placement='shared', claims=claims,
        expires_at=float(claims.get('status_expires_at', claims['expires_at'])))
    return {'revoked': True}


def probe_grant(client, grant, catalog, scope):
    """Check a grant on the member's gateway: reachable, the same catalog, the same room scope."""
    from gateway.hosted_room_peer import GatewayRoomCatalog, HostedRoomPeerError
    from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError
    try:
        probe = client.probe(grant=grant)
        live = GatewayRoomCatalog.from_mapping(probe.get('catalog'))
    except PeerRunsHTTPError as exc:
        raise AuthorityRefusal(exc.error_code if exc.error_code in _GRANT_ERRORS else 'peer_unreachable') from exc
    except HostedRoomPeerError as exc:
        raise AuthorityRefusal('peer_target_mismatch') from exc
    if live != catalog or any(probe.get(k) != v for k, v in scope.items()):
        raise AuthorityRefusal('peer_target_mismatch')


def register(service, params):
    """Bind a target grant to the room's pinned peer member, after a live scoped probe."""
    from gateway.hosted_room_peer import (
        GatewayRoomCatalog, HostedRoomPeerError, PROTOCOL_VERSION,
        room_grant_matches_scope, saved_machine_url, validate_room_link_url)
    from gateway.hosted_rooms import room_state
    from gateway.hosted_room_links import load_room_links, save_room_link
    from persistence.gateway.hosted_rooms import RoomNotFoundError
    from tui_gateway.hosted_room_peer_http import PeerRunsHTTPClient
    room_id, member_id, profile, grant = (params.get(k) for k in ('room_id', 'member_id', 'target_profile', 'grant'))
    if not all(isinstance(v, str) and v for v in (room_id, member_id, profile, grant)):
        raise AuthorityRefusal('invalid_params')
    connection_id = params.get('connection_id')  # a machine in this home's saved list, instead of an address
    if connection_id is not None and (not isinstance(connection_id, str) or not connection_id
                                      or params.get('target_url') is not None):
        raise AuthorityRefusal('invalid_params')
    try:
        target_url, security = ((saved_machine_url(connection_id, profile), 'saved_machine') if connection_id
                                else validate_room_link_url(params.get('target_url')))
        catalog = GatewayRoomCatalog.from_mapping(params.get('catalog'))
    except (HostedRoomPeerError, TypeError, KeyError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    disbanding = None
    try:
        with service.peer_route_lock:
            gateway_id, epoch = service.route_authority(room_id)
        room, ended = service._room(room_id), None
    except RoomNotFoundError as exc:
        room, ended = service.ended_room(room_id), exc
        if room is None:
            raise
    except AuthorityRefusal as exc:
        if exc.reason != 'room_disbanding_retry':
            raise
        room = room_state(service.store, placement=service.placement, room_id=room_id, include_disbanded=True)
        ended, disbanding = None, exc
    member = next((m for m in room['members'] if m['member_id'] == member_id), {})
    target = member.get('target') or {}
    # A member whose capabilities changed keeps its seat: same machine, same profile, same
    # endpoint, only the digest moved. Repin that seat here rather than refusing, or the new
    # digest can never be adopted: repin_member below only runs after this gate passes, so a
    # stale pin would otherwise keep the seat refusing forever.
    stale_digest_only = (
        target.get('kind') == 'peer' and target.get('installation_id') == catalog.installation_id
        and target.get('profile') == profile == catalog.execution_policy.target_profile
        and target.get('capability_digest') != catalog.catalog_digest
        and (connection_id or target_url == catalog.endpoint_url))
    if stale_digest_only:
        stored = next((link for link in load_room_links(service.store, placement=service.placement)
                       if link.room_id == room_id and link.member_id == member_id), None)
        if stored is not None:
            save_room_link(service.store, replace(stored, catalog=catalog),
                           placement=service.placement, repin_member=True)
        room = service._room(room_id)
        member = next((m for m in room['members'] if m['member_id'] == member_id), {})
        target = member.get('target') or {}
    if (target.get('kind') != 'peer' or target.get('installation_id') != catalog.installation_id
            or target.get('capability_digest') != catalog.catalog_digest
            or target.get('profile') != profile or profile != catalog.execution_policy.target_profile
            # The pinned digest covers the endpoint the member's gateway advertises: the grant goes
            # there and nowhere else, so another host can neither read it nor answer for that gateway.
            # A saved machine is the operator's own choice of host; the probe below checks who answers.
            or not connection_id and target_url != catalog.endpoint_url):
        raise AuthorityRefusal('peer_target_mismatch')
    if (disbanding is not None or ended is not None) and not room_grant_matches_scope(
            grant, room_id=room_id, member_id=member_id, home_install_id=room["authority_gateway_id"],
            authority_gateway_id=room["authority_gateway_id"], authority_epoch=room["authority_epoch"]):
        raise AuthorityRefusal('peer_target_mismatch')
    if disbanding is not None:
        service.hold_grant_revoke(room_id=room_id, member_id=member_id, target_url=target_url, grant=grant)
        raise disbanding
    if ended is not None:
        # The room ended first (an invitation still in flight when Disband returned): its gateway
        # minted this grant for it, so this home owes its revoke at the pinned endpoint, unprobed.
        service.owe_grant_revoke(room_id=room_id, member_id=member_id, target_url=target_url, grant=grant)
        raise ended
    if (not catalog.text or catalog.attachments
            or PROTOCOL_VERSION not in catalog.protocol_versions
            or not connection_id and 'direct' not in catalog.link_modes):
        raise AuthorityRefusal('peer_target_unsupported')
    client = PeerRunsHTTPClient(
        base_url=target_url, api_key='', receipt_store=service.store, receipt_placement=service.placement)
    # The network probe holds no lock, so Stop and Disband are never held behind a slow peer.
    probe_grant(client, grant, catalog, {
        'room_id': room_id, 'home_install_id': gateway_id, 'authority_gateway_id': gateway_id,
        'authority_epoch': epoch, 'member_id': member_id, 'target_profile': profile})
    publish_route(service, (gateway_id, epoch), room_id=room_id, member_id=member_id, profile=profile, grant=grant,
                  client=client, catalog=catalog, repin_member=True)
    return {'registered': True, 'mode': 'relay' if connection_id else 'direct', 'transport_security': security,
            'target_install_id': catalog.installation_id, 'target_profile': profile}


def publish_route(service, authority, *, room_id, member_id, profile, grant, client, catalog, repin_member=False):
    """Store and publish a probed grant as the member's route while the room is still the one it was probed
    for; otherwise this home owes the member's gateway its revoke. Returns the route."""
    from persistence.gateway.hosted_rooms import HostedRoomError, OwedRevokesFullError, RoomNotFoundError
    from tui_gateway.hosted_room_peer_transport import PeerMemberRoute, route_identity
    (gateway_id, epoch), target_url = authority, client.base_url
    # The home derives the route's identity (a caller cannot choose it), so a re-registered grant
    # replays an accepted dispatch byte for byte instead of conflicting with it.
    cancellation_scope_id, trace_id = route_identity(
        store=service.store, placement=service.placement, home_install_id=gateway_id, room_id=room_id, member_id=member_id)
    route = PeerMemberRoute(
        home_install_id=gateway_id, member_id=member_id, target_install_id=catalog.installation_id,
        target_profile=profile, capability_digest=catalog.catalog_digest,
        execution_policy_digest=catalog.execution_policy.policy_digest,
        cancellation_scope_id=cancellation_scope_id, trace_id=trace_id, grant=grant)
    with service.peer_route_lock:
        # The probe took time: publish only while the room is still the one it was checked against.
        try:
            refused = (None if service.route_authority(room_id) == (gateway_id, epoch)
                       else AuthorityRefusal('peer_target_mismatch'))
        except HostedRoomError as exc:  # disbanded meanwhile
            refused = exc
        except AuthorityRefusal as exc:
            if exc.reason != 'room_disbanding_retry':
                raise
            refused = exc
        if refused is None:
            try:
                service.register_peer_route(room_id=room_id, member_id=member_id, route=route, client=client,
                                            target_url=target_url, catalog=catalog,
                                            **({'repin_member': True} if repin_member else {}))
            except (OwedRevokesFullError, RoomNotFoundError) as exc:  # the replaced grant's revoke found no room
                refused = exc
    if refused is not None:
        if isinstance(refused, AuthorityRefusal) and refused.reason == 'room_disbanding_retry':
            service.hold_grant_revoke(room_id=room_id, member_id=member_id, target_url=target_url, grant=grant)
            raise refused
        # The member's gateway has seen this grant for a room that ended or moved, or one it could
        # not store: this home owes its revoke, paid by the worker cycle (or now, when no room is
        # left to record it), so Disband leaves no grant it was handed.
        service.owe_grant_revoke(room_id=room_id, member_id=member_id, target_url=target_url, grant=grant,
                                 client=client)
        raise refused
    return route
