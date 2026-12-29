"""Room participant controls reach the canonical owner without starting a turn."""
import asyncio
import json
from pathlib import Path

import pytest

from gateway.session_controls import AuthorityConnection
from gateway.session_hosted_service import CanonicalHostedRoomService
from tui_gateway.hosted_room_driver import HostedRoomBinding


@pytest.fixture
def room_owner(hosted_owner, monkeypatch):
    authority, loop, _, _ = hosted_owner
    authority.profile_id = str(authority.runner.session_store.persistence.scope.profile_dir)
    monkeypatch.setattr(authority.runner, '_adapter_for_source',
                        lambda source: authority.runner.adapters.get(source.platform), raising=False)
    service = CanonicalHostedRoomService(authority, loop)
    authority.hosted_room_service = service
    home = Path(authority.profile_id)
    monkeypatch.setattr(service, 'profile_homes', lambda: {'default': home, 'other': home / 'profiles' / 'other'})
    monkeypatch.setattr(service.runtime, 'status', lambda: {'running': True})
    service.create_room(room_id='room', name='Room', owner='alice', members=[
        {'member_id': 'one', 'profile': 'default', 'handle': 'one'},
        {'member_id': 'two', 'profile': 'other', 'handle': 'two'},
    ])
    room = service._room('room')
    producer = service._resolve_member_transport(
        HostedRoomBinding('room', room['authority_gateway_id'], room['authority_epoch']),
        {'payload': {'target_profile': 'default', 'target_member_id': 'one'}})

    def call(*, actor='alice', capabilities=None, **params):
        identity = {'provider': 'local', 'user_id': actor, 'profile_id': authority.profile_id,
                    'instance_id': authority.instance_id,
                    'capabilities': capabilities if capabilities is not None else ['session:read', 'session:control']}
        connection = AuthorityConnection(authority, object(), identity)
        request = {'id': 1, 'method': 'groups.member.yolo',
                   'params': {'room_id': 'room', 'member_id': 'one', **params}}
        return asyncio.run_coroutine_threadsafe(connection.dispatch(request), loop).result(10)

    yield authority, producer, call
    from approval.gate import clear_session
    for live in authority.sessions.values():
        clear_session(live.route)


def test_member_yolo_persists_explicit_retries_without_admission(room_owner, monkeypatch):
    from approval import gate as approval
    from gateway.session_persistence import authority_persistence

    authority, producer, call = room_owner
    missing = call(enabled=True)
    assert missing['error']['message'] == 'not_found', missing
    assert authority.sessions == {}
    sid = producer.create(profile='default', source='bot_room', title='Group: room')['session_id']
    live = authority.sessions[sid]
    entry = authority.runner.session_store.lookup_by_session_key(live.route)
    assert call()['result']['enabled'] is False
    for enabled in (True, True, False, False):
        result = call(enabled=enabled)['result']
        assert result == {'room_id': 'room', 'member_id': 'one', 'session_key': entry.session_id,
                          'enabled': enabled, 'effective_enabled': enabled}
        assert approval.is_session_yolo_enabled(live.route) is enabled
        store = authority.runner.session_store
        saved = json.loads(store.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())[live.route])
        assert saved['yolo_toggle'] is enabled
    # Profile/process bypass is distinct from this participant's explicit override.
    monkeypatch.setattr(approval, '_YOLO_MODE_FROZEN', True)
    result = call()['result']
    assert result['enabled'] is False and result['effective_enabled'] is True
    assert list(authority_persistence(authority).admissions.list(session_id=sid, pending_only=False)) == []


def test_member_yolo_authorization_and_failed_write_leave_bypass_off(room_owner, monkeypatch):
    from approval.gate import is_session_yolo_enabled

    authority, producer, call = room_owner
    sid = producer.create(profile='default', source='bot_room', title='Group: room')['session_id']
    route = authority.sessions[sid].route
    for params in ({'actor': 'bob'}, {'capabilities': ['session:read']},
                   {'member_id': 'missing'}, {'enabled': 'true'}, {'profile': 'foreign'}):
        result = call(**{'enabled': True, **params})
        assert 'error' in result, result
        assert not is_session_yolo_enabled(route)
    assert call(capabilities=['session:read'])['result']['enabled'] is False

    def fail(*args, **kwargs):
        raise OSError('read-only test store')

    with monkeypatch.context() as scoped:
        scoped.setattr(authority.runner.session_store, '_save_entry', fail)
        result = call(enabled=True)
        assert result['error']['message'] == 'storage_unavailable', result
    assert not is_session_yolo_enabled(route)
    assert call()['result']['enabled'] is False
    assert call(enabled=True)['result']['enabled'] is True


def test_member_yolo_retries_superseded_save_before_publishing(room_owner, monkeypatch):
    from approval.gate import is_session_yolo_enabled

    authority, producer, call = room_owner
    sid = producer.create(profile='default', source='bot_room', title='Group: room')['session_id']
    route = authority.sessions[sid].route
    store = authority.runner.session_store
    entry = store.lookup_by_session_key(route)
    save = store._save_entry
    attempts = []

    def supersede_once(key, **kwargs):
        attempts.append(key)
        assert not entry.yolo
        assert not is_session_yolo_enabled(route)
        if len(attempts) == 1:
            return False
        return save(key, **kwargs)

    monkeypatch.setattr(store, '_save_entry', supersede_once)
    assert call(enabled=True)['result']['enabled'] is True
    assert attempts == [route, route]
    assert is_session_yolo_enabled(route)
    saved = store.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
    assert json.loads(saved[route])['yolo_toggle'] is True


def test_member_yolo_does_not_follow_replaced_session(room_owner, monkeypatch):
    from dataclasses import replace
    from approval.gate import is_session_yolo_enabled

    authority, producer, call = room_owner
    sid = producer.create(profile='default', source='bot_room', title='Group: room')['session_id']
    route = authority.sessions[sid].route
    store = authority.runner.session_store
    original = store.lookup_by_session_key(route)

    def rotate_session(key, **kwargs):
        store.publish_external_route(replace(original, session_id='replacement'))
        return False

    monkeypatch.setattr(store, '_save_entry', rotate_session)
    assert call(enabled=True)['error']['message'] == 'not_found'
    assert not original.yolo
    assert not store.lookup_by_session_key(route).yolo
    assert not is_session_yolo_enabled(route)


def test_member_yolo_reconciles_rotation_after_candidate_commit(room_owner, monkeypatch):
    from approval.gate import is_session_yolo_enabled

    authority, producer, call = room_owner
    sid = producer.create(profile='default', source='bot_room', title='Group: room')['session_id']
    route = authority.sessions[sid].route
    store = authority.runner.session_store
    entry = store.lookup_by_session_key(route)
    save = store._save_entry

    def rotate_after_commit(key, **kwargs):
        saved = save(key, **kwargs)
        if saved and kwargs['entry_data'].get('yolo_toggle') is True:
            # The same entry now points at another session before the candidate is published.
            with store._lock:
                entry.session_id = 'rotated'
        return saved

    monkeypatch.setattr(store, '_save_entry', rotate_after_commit)
    assert call(enabled=True)['error']['message'] == 'not_found'
    assert not entry.yolo
    assert not is_session_yolo_enabled(route)
    saved = store.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
    row = json.loads(saved[route])
    assert row['session_id'] == 'rotated'
    assert not row.get('yolo_toggle')
