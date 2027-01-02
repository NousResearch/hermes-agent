"""Participant YOLO belongs to its canonical owner's existing session route."""
from dataclasses import replace
from functools import partial

from persistence.core.errors import AuthorityRefusal


def member_yolo(service, *, room_id, member_id, enabled=None):
    from gateway.hosted_rooms import HostedRoomError
    from tui_gateway.hosted_room_driver import HostedRoomBinding

    if not isinstance(member_id, str) or not member_id or (enabled is not None and type(enabled) is not bool):
        raise AuthorityRefusal('invalid_params')
    gateway, epoch = service._owned_authority(room_id)
    room = service._room(room_id)
    member = next((m for m in room['members'] if m['member_id'] == member_id), None)
    if member is None:
        raise AuthorityRefusal('not_found', field='member_id', detail='select a current room member')
    if (member.get('target') or {}).get('kind', 'local') != 'local':
        raise HostedRoomError('participant YOLO is available only for local room members')
    # The same member/profile binding as the producer; never find a session by its display title.
    rpc = service._resolve_member_transport(HostedRoomBinding(room_id, gateway, epoch), {
        'payload': {'target_profile': member['profile'], 'target_member_id': member_id}})
    result = rpc._call('yolo', enabled=enabled)
    return {'room_id': room_id, 'member_id': member_id, **result}


async def session_yolo(rpc, params):
    from gateway.session_policy import policy_for_source
    from gateway.session_runtime_workers import tracked_write

    if set(params) - {'enabled'} or (params.get('enabled') is not None and type(params['enabled']) is not bool):
        raise AuthorityRefusal('invalid_params')
    authority, ref, enabled = rpc.authority, rpc.ref, params.get('enabled')
    # Cold restore loads routing metadata and frozen policy, never an agent or a queued turn.
    authority.authorize(rpc.principal, ref, 'session:control' if enabled is not None else 'session:read')
    live = authority.sessions[ref.session_id]
    policy = policy_for_source(authority.runner, live.source)
    if policy is None or policy.source != 'bot_room':
        raise AuthorityRefusal('permission_denied')
    return await tracked_write(authority, partial(_state, rpc, live.route, enabled, policy.yolo), ordered=True)


def _state(rpc, route, enabled, launch):
    from approval.gate import is_approval_bypass_active_for_session, is_session_yolo_enabled
    from approval.yolo import toggle_session_yolo

    store = rpc.authority.runner.session_store
    store._ensure_loaded()
    with store._lock:
        original = store._entries.get(route)
        if original is None:
            raise AuthorityRefusal('not_found')
        session_id = original.session_id
        current_yolo = original.yolo

    if enabled is not None:
        def prepare(entry):
            if entry is not original or entry.session_id != session_id:
                return 'abort', None, None
            return 'write', replace(entry, yolo=enabled).to_dict(), enabled

        def publish(entry, value):
            if entry.session_id != session_id:
                return False
            entry.yolo = value
            toggle_session_yolo(route, value)
            return True

        try:
            if not store._persist_entry_candidate(route, prepare, publish):
                raise AuthorityRefusal('not_found')
        except OSError as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
        current_yolo = enabled
    active = is_session_yolo_enabled(route) or current_yolo is True or (current_yolo is None and launch)
    return {'session_key': session_id, 'enabled': active,
            'effective_enabled': active or is_approval_bypass_active_for_session(route)}
