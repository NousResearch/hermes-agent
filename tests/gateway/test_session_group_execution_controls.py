"""Native room controls retain the service protocol and authenticated ownership."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_controls import AuthorityConnection
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope, store_location
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


class RoomService:
    def __init__(self, path, owner, store):
        self.db_path, self.store, self.placement = path, store, 'profile'
        self.owner = owner
        self.calls = []
        self.runtime = SimpleNamespace(status=lambda: {'running': True, 'stopping': False})

    def authorize_room(self, actor_subject, room_id):
        if actor_subject != self.owner or room_id != 'owned':
            raise AuthorityRefusal('permission_denied')

    def create_room(self, *, room_id, name, members, owner=None):
        from gateway.hosted_rooms import create_room, local_authority_gateway_id
        self.calls.append(('create', room_id))
        if owner is not None:
            self.authorize_room(owner, room_id)
        return create_room(self.store, placement='profile', room_id=room_id, name=name, members=members,
                           authority_gateway_id=local_authority_gateway_id())

    def status(self, room_id):
        return {'running': True, 'working': False, 'blocked': True, 'counts': {}, 'peer_routes': [],
                'pending_actions': [{'kind': 'retry', 'task_id': 'task'}]}

    def revoke_room_routes(self, room_id):
        self.calls.append(('revoke', room_id))

    def send(self, *, room_id, event_id, payload):
        from gateway.hosted_rooms import append_event, room_state
        self.calls.append(('send', room_id, event_id, payload))
        room = room_state(self.store, placement='profile', room_id=room_id)
        return append_event(self.store, placement='profile', room_id=room_id, event_id=event_id, kind='message.user',
                            actor={'kind': 'user', 'id': 'desktop'}, payload=payload,
                            authority_gateway_id=room['authority_gateway_id'], authority_epoch=room['authority_epoch'])

    def stop_room(self, room_id, *, cancel_id, require_acknowledged=False):
        self.calls.append(('stop', room_id, cancel_id, require_acknowledged))
        return 1

    def retry_room_task(self, room_id, *, task_id, member_id, execution_generation):
        self.calls.append(('retry', room_id, task_id, member_id, execution_generation))
        return {'identity': SimpleNamespace(room_id=room_id, task_id=task_id,
                                           thread_id='thread', turn_id='turn'),
                'status': 'queued', 'execution_generation': 3, 'cancel_generation': 2}

    def discard_room_task(self, **params):
        return self.retry_room_task(**params)

    def approve_room_task(self, room_id, *, member_id, task_id, execution_generation,
                          choice, request_id=None):
        self.calls.append(('approve', room_id, member_id, task_id, execution_generation,
                           choice, request_id))
        return {'resolved': request_id}


def test_execution_controls_preserve_native_wire_and_exact_task_identity(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    # The control boundary validates the roster before any service sees it: helper is a destination.
    helper = (tmp_path / 'profiles' / 'helper').resolve()
    (tmp_path / 'config.yaml').write_text(json.dumps({'hosted_rooms': {'profiles': {'helper': str(helper)}}}))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        authority = SimpleNamespace(profile_id=str(tmp_path), instance_id='owner', db=db, events={}, persistence=storage_handle(tmp_path))
        connection = AuthorityConnection(authority, object(), {'user_id': 'alice'})
        service = authority.hosted_room_service = RoomService(store_location(db.scope), connection.actor.subject, authority.persistence)

        async def probe():
            async def call(method, **params):
                return await connection.dispatch({'id': 1, 'method': method, 'params': params})
            caps = await call('groups.capabilities')
            assert caps['result']['driver'] is True
            created = await call('groups.create', room_id='owned', name='Room', members=[
                {'member_id': 'one', 'profile': 'default', 'handle': 'one'},
                {'member_id': 'two', 'profile': 'helper', 'handle': 'two'}])
            assert 'result' in created, created
            assert service.calls[-1] == ('create', 'owned')
            state = await call('groups.state', room_id='owned')
            assert state['result']['driver_status'] == service.status('owned')
            other = AuthorityConnection(authority, object(), {'user_id': 'bob'})
            listed = await other.dispatch({'id': 1, 'method': 'groups.list', 'params': {}})
            assert listed['result']['rooms'] == []

            payload = {'text': '@one hello', 'mentions': ['one']}
            sent = await call('groups.send', room_id='owned', event_id='input', payload=payload)
            assert sent['result']['accepted'] and sent['result']['driver_started']
            assert sent['result']['client_event_id'] == 'input'
            from gateway.hosted_rooms import user_event_id
            assert service.calls[-1] == ('send', 'owned', user_event_id('input'), payload)
            stopped = await call('groups.stop', room_id='owned', cancel_id='cancel-exact')
            assert stopped['result'] == {'cancelled': 1}
            retried = await call('groups.retry', room_id='owned', task_id='task-exact', member_id='one', execution_generation=2)
            assert retried['result']['task'] == {
                'room_id': 'owned', 'task_id': 'task-exact', 'thread_id': 'thread',
                'turn_id': 'turn', 'status': 'queued', 'execution_generation': 3,
                'cancel_generation': 2}
            assert service.calls[-1] == ('retry', 'owned', 'task-exact', 'one', 2)
            discarded = await call('groups.discard', room_id='owned', task_id='task-exact', member_id='one', execution_generation=2)
            assert discarded['result']['discarded'] is True
            approved = await call('groups.approve', room_id='owned', member_id='one',
                                  task_id='task-exact', execution_generation=3,
                                  choice='once', request_id='approval-exact')
            assert approved['result'] == {'approved': True, 'result': {'resolved': 'approval-exact'}}
            assert service.calls[-1] == ('approve', 'owned', 'one', 'task-exact', 3,
                                        'once', 'approval-exact')
            disbanded = await call('groups.disband', room_id='owned', cancel_id='disband-exact')
            assert 'result' in disbanded, disbanded
            assert service.calls[-2:] == [('stop', 'owned', 'disband-exact', True), ('revoke', 'owned')]
        asyncio.run(probe())


def test_execution_controls_reject_foreign_actor_profile_room_and_unready_service(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        authority = SimpleNamespace(profile_id=str(tmp_path), instance_id='owner', db=db, events={}, persistence=storage_handle(tmp_path))
        owner = AuthorityConnection(authority, object(), {'user_id': 'alice'})
        service = authority.hosted_room_service = RoomService(store_location(db.scope), owner.actor.subject, authority.persistence)

        async def probe():
            requests = {
                'groups.state': {},
                'groups.log': {},
                'groups.rename': {'event_id': 'rename', 'name': 'No'},
                'groups.disband': {},
                'groups.send': {'event_id': 'input', 'payload': {'text': 'hello'}},
                'groups.stop': {'cancel_id': 'cancel'},
                'groups.retry': {'task_id': 'task'},
                'groups.discard': {'task_id': 'task', 'member_id': 'one', 'execution_generation': 1},
                'groups.approve': {'member_id': 'one', 'task_id': 'task',
                                   'execution_generation': 1, 'request_id': 'approval', 'choice': 'once'},
            }
            for method, params in requests.items():
                for identity, extra, reason in [
                    ({'user_id': 'bob'}, {}, 'permission_denied'),
                    ({'user_id': 'alice', 'capabilities': []}, {}, 'permission_denied'),
                    ({'user_id': 'alice', 'profile_id': 'foreign'}, {}, 'profile_mismatch'),
                    ({'user_id': 'alice'}, {'room_id': 'foreign'}, 'permission_denied'),
                    ({'user_id': 'alice'}, {'actor': 'bob'}, 'invalid_params'),
                ]:
                    peer = AuthorityConnection(authority, object(), identity)
                    result = await peer.dispatch({'id': 1, 'method': method,
                                                  'params': {'room_id': 'owned', **params, **extra}})
                    assert result['error']['message'] == reason, result
            assert service.calls == []
            service.runtime = SimpleNamespace(status=lambda: {'running': True, 'stopping': True})
            result = await owner.dispatch({'id': 1, 'method': 'groups.stop', 'params': {'room_id': 'owned'}})
            assert result['error']['message'] == 'runtime_coordination_required'
            caps = await owner.dispatch({'id': 1, 'method': 'groups.capabilities', 'params': {}})
            assert caps['result']['driver'] is False
            foreign = AuthorityConnection(authority, object(), {'user_id': 'bob'})
            result = await foreign.dispatch({'id': 1, 'method': 'groups.state', 'params': {'room_id': 'owned'}})
            assert result['error']['message'] == 'permission_denied'

            assert service.calls == []
        asyncio.run(probe())


@pytest.mark.parametrize('stored_case', ['preparation', 'conflict'])
def test_send_refusals_say_only_a_refusal_before_commit_admitted_nothing(tmp_path, monkeypatch, stored_case):
    """The real ``HostedRoomService.send`` behind the authority: ``admitted: false`` marks only a
    groups.send refused before its user event committed. A stored Send keeps its receipt even
    if preparation fails; an event-id conflict stays uncertain."""
    import threading
    from gateway import hosted_rooms
    from tui_gateway.hosted_room_service import HostedRoomService

    class OwnedRooms(HostedRoomService):
        def authorize_room(self, actor_subject, room_id, *, create=False, conn=None):
            pass

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        authority = SimpleNamespace(profile_id=str(tmp_path), instance_id='owner', db=db, events={}, persistence=db)
        connection = AuthorityConnection(authority, object(), {'user_id': 'alice'})
        server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
        service = authority.hosted_room_service = OwnedRooms(server, store=db, placement='profile')
        monkeypatch.setattr(service.runtime, 'status', lambda: {'running': True, 'stopping': False})
        monkeypatch.setattr(service, 'local_profiles', lambda: ('default', 'ops'))
        for room_id in ('owned', 'ended'):
            service.create_room(room_id=room_id, name=f'Room {room_id}', members=[
                {'member_id': 'one', 'profile': 'default', 'handle': 'one'},
                {'member_id': 'two', 'profile': 'ops', 'handle': 'two'}])
        hosted_rooms.disband_room(db, placement='profile', room_id='ended',
                                  expected_gateway_id=hosted_rooms.local_authority_gateway_id(), expected_epoch=1)
        async def send(event_id, text, room_id='owned'):
            payload = {'text': text, 'thread_id': 'thread'}
            return await connection.dispatch({'id': 1, 'method': 'groups.send',
                                              'params': {'room_id': room_id, 'event_id': event_id, 'payload': payload}})

        async def probe():
            refused = await send('too-long', 'x' * 65_537)
            assert refused['error']['data'] == {'reason': 'invalid_params', 'admitted': False}
            ended = await send('after-end', 'Ended elsewhere', room_id='ended')
            assert ended['error']['data'] == {'reason': 'invalid_params', 'admitted': False}

            def cannot_prepare(binding):
                raise hosted_rooms.HostedRoomError('Group Chat storage is full on this host.')

            monkeypatch.setattr(service, 'prepare_room', cannot_prepare)
            sent = await send('stored', 'Stored')
            assert 'error' not in sent, sent
            receipt = sent['result']
            assert receipt['accepted'] is True and receipt.get('admitted') is not False
            assert receipt['client_event_id'] == 'stored'
            events = hosted_rooms.read_events(db, placement='profile', room_id='owned', since_seq=0)['events']
            [event] = [e for e in events if e['event_id'] == receipt['event']['event_id']]  # the worker may add notices
            assert event['event_id'] == hosted_rooms.user_event_id('stored')
            assert event['payload']['text'] == 'Stored'
            if stored_case == 'conflict':
                conflict = await send('stored', 'Different')
                assert conflict['error']['data'] == {'reason': 'invalid_params'}

            monkeypatch.setattr(service.runtime, 'status', lambda: {'running': True, 'stopping': True})
            undriven = await send('no-driver', 'Later')
            assert undriven['error']['data'] == {'reason': 'runtime_coordination_required', 'admitted': False}
            stopped = await connection.dispatch({'id': 1, 'method': 'groups.stop', 'params': {'room_id': 'owned'}})
            assert stopped['error']['data'] == {'reason': 'runtime_coordination_required'}
        asyncio.run(probe())
