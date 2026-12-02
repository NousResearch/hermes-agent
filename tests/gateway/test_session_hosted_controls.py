"""Canonical room controls retain the original attempt fence."""
import time
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from persistence.gateway.hosted_rooms import HostedTaskIdentity


def test_unknown_discard_is_exact_and_never_requeues(tmp_path, monkeypatch):
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from gateway import hosted_room_driver as tasks
    from gateway.hosted_rooms import local_authority_gateway_id
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    class Service(CanonicalHostedRoomService):
        pass
    with open_persistence(profile_scope(home=tmp_path)) as db:
        authority = SimpleNamespace(db=db, persistence=storage_handle(tmp_path), profile_id=str(tmp_path), epoch=db.runtime.begin_epoch(instance_id='test'))
        service = Service(authority, None)
        gateway = local_authority_gateway_id()
        service.insert_room(room_id='room', name='Room', owner='alice', members=[
            {'member_id': 'one', 'profile': 'default', 'handle': 'one'},
            {'member_id': 'two', 'profile': 'other', 'handle': 'two'}])
        identity = HostedTaskIdentity('room', 'task', 'thread', 'turn')
        tasks.admit_task(db, identity, placement='profile', payload={'target_profile': 'default', 'target_member_id': 'one', 'source_event_seq': 1, 'prompt': 'frozen'}, clock=time.time)
        lease = tasks.acquire_lease(db, placement='profile', room_id='room', gateway_id=gateway, authority_epoch=1, process_generation='test', ttl_seconds=30, clock=time.time)
        tasks.start_task(db, identity, lease, placement='profile', expected_cancel_generation=0, clock=time.time)
        later = time.time() + 31
        monkeypatch.setattr(service.runtime, 'clock', lambda: later)
        recovered = service.runtime._ensure_lease(service.bindings()[0])
        tasks.recover_room(db, recovered, placement='profile', clock=lambda: later)
        # Only the remote canonical boundary is substituted; the room task/lease is real.
        calls = []
        rpc = SimpleNamespace(info=lambda **kw: {'status': 'unknown'},
            discard=lambda **kw: calls.append(kw) or {'discarded': True})
        monkeypatch.setattr(service, '_resolve_member_transport', lambda *args: rpc)
        monkeypatch.setattr(service.runtime, '_resume_exact', lambda actual, room_id, profile: (
            'session' if actual is rpc and room_id == 'room' and profile == 'default' else None))
        monkeypatch.setattr(service.runtime, 'publish_terminal', None)
        args = dict(room_id='room', task_id='task', member_id='one', execution_generation=1)
        with monkeypatch.context() as scoped:
            # groups.state reads only the shown (live/retryable) rows, never every retained task.
            scoped.setattr(tasks, 'list_tasks', lambda *a, **k: pytest.fail('status() decoded every task'))
            action, = service.status('room')['pending_actions']
            # A native room lists its exact attempt controls after the approval cards.
            service._set_pending_action(
                'room', 'one', {'kind': 'approval', 'task_id': 'task', 'execution_generation': 1, 'request_id': 'r2'})
            assert [a['kind'] for a in service.status('room')['pending_actions']] == ['approval', 'discard']
            service._set_pending_action('room', 'one', None)
        assert action == {'kind': 'discard', 'member_id': 'one', 'task_id': 'task', 'execution_generation': 1}
        for change in ({'member_id': 'two'}, {'execution_generation': 2}, {'execution_generation': True}):
            with pytest.raises(AuthorityRefusal):
                service.discard_room_task(**{**args, **change})
        with pytest.raises(AuthorityRefusal, match='unknown_execution'):
            service.retry_room_task(**args)
        assert not calls
        # A deferred attempt is explicit retryable work, but a canonical unknown
        # still blocks it; no generation advances on either refusal.
        tasks.defer_indeterminate_task(db, identity, recovered, placement='profile',
            expected_execution_generation=1, expected_cancel_generation=0,
            reason='test-deferred', clock=lambda: later)
        with pytest.raises(AuthorityRefusal, match='unknown_execution'):
            service.retry_room_task(**args)
        rpc.info = lambda **kw: {'status': 'idle', 'active': False}
        retried = service.retry_room_task(**args)
        assert retried['status'] == 'queued'
        assert retried['execution_generation'] == 1
        tasks.start_task(db, identity, recovered, placement='profile', expected_cancel_generation=0, clock=lambda: later)
        later += 31
        recovered = service.runtime._ensure_lease(service.bindings()[0])
        tasks.recover_room(db, recovered, placement='profile', clock=lambda: later)
        args['execution_generation'] = 2
        tasks.defer_indeterminate_task(db, identity, recovered, placement='profile',
            expected_execution_generation=2, expected_cancel_generation=0,
            reason='test-deferred', clock=lambda: later)
        rpc.info = lambda **kw: {'status': 'unknown'}
        with pytest.raises(AuthorityRefusal, match='unknown_execution'):
            service.retry_room_task(**args)
        assert [action['kind'] for action in service.status('room')['pending_actions']] == ['retry', 'discard']
        discarded = service.discard_room_task(**args)
        assert discarded['status'] == 'cancelled'
        assert calls == [{'profile': 'default', 'source': 'bot_room', 'session_id': 'session',
                          'expected_task_id': 'task', 'execution_generation': 2}]
        assert tasks.get_task(db, identity, placement='profile')['execution_generation'] == 2
        assert service.discard_room_task(**args)['status'] == 'cancelled'
        assert len(calls) == 1

        orphan = HostedTaskIdentity('room', 'orphan', 'orphan-thread', 'orphan-turn')
        tasks.admit_task(db, orphan, placement='profile', payload={
            'target_profile': 'default', 'target_member_id': 'one', 'source_event_seq': 2, 'prompt': 'orphan'},
            clock=lambda: later)
        tasks.start_task(db, orphan, recovered, placement='profile', expected_cancel_generation=0,
            clock=lambda: later)
        later += 31
        recovered = service.runtime._ensure_lease(service.bindings()[0])
        tasks.recover_room(db, recovered, placement='profile', clock=lambda: later)
        tasks.defer_indeterminate_task(db, orphan, recovered, placement='profile',
            expected_execution_generation=1, expected_cancel_generation=0,
            reason='orphaned', clock=lambda: later)
        def stale_discard(**kwargs):
            calls.append(kwargs)
            raise AuthorityRefusal('stale_generation')
        rpc.discard = stale_discard
        rpc.info = lambda **kw: {'status': 'unknown', 'task_id': 'different-task'}
        orphan_result = service.discard_room_task(
            room_id='room', task_id='orphan', member_id='one', execution_generation=1)
        assert orphan_result['status'] == 'cancelled'
        assert tasks.get_task(db, orphan, placement='profile')['status'] == 'cancelled'

        live = HostedTaskIdentity('room', 'live', 'live-thread', 'live-turn')
        tasks.admit_task(db, live, placement='profile', payload={
            'target_profile': 'default', 'target_member_id': 'one', 'source_event_seq': 3, 'prompt': 'live'},
            clock=lambda: later)
        tasks.start_task(db, live, recovered, placement='profile', expected_cancel_generation=0,
            clock=lambda: later)
        later += 31
        recovered = service.runtime._ensure_lease(service.bindings()[0])
        tasks.recover_room(db, recovered, placement='profile', clock=lambda: later)
        tasks.defer_indeterminate_task(db, live, recovered, placement='profile',
            expected_execution_generation=1, expected_cancel_generation=0,
            reason='still-live', clock=lambda: later)
        rpc.info = lambda **kw: {'status': 'unknown', 'task_id': 'live'}
        with pytest.raises(AuthorityRefusal, match='stale_generation'):
            service.discard_room_task(
                room_id='room', task_id='live', member_id='one', execution_generation=1)
        assert tasks.get_task(db, live, placement='profile')['status'] == 'deferred'
