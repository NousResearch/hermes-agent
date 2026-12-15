"""Capture at dispatch, not by guessing which turn in a room session is latest."""
import asyncio
import json
import queue
from dataclasses import asdict
from threading import Event
from types import SimpleNamespace

import pytest

from agent.completion_notices.ownership import current_owner
from agent.subagents import background
from gateway import room_delegations
from gateway.config import Platform
from gateway.session_finite import execute_finite_admission
from persistence.authority.completion_ownership import AdmissionCompletion
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from terminal_backends.process_registry import process_registry
from tests.fixtures.storage_seed import seed_session


def _authority(sid, home, platform):
    return SimpleNamespace(profile_id=home, persistence=SimpleNamespace(scope=profile_scope(home=home)),
                           sessions={sid: SimpleNamespace(source=SimpleNamespace(platform=platform))})


def _hosted_request_id(task):
    return 'hosted:' + json.dumps([{'room_id': 'room', 'task_id': task, 'thread_id': 'thread', 'turn_id': 'turn'}, 1])


@pytest.mark.parametrize('peer', [False, True])
def test_real_child_remains_with_exact_admission_and_does_not_wake_room_session(peer, monkeypatch):
    spawned, finish = Event(), Event()
    notices = queue.Queue()
    monkeypatch.setattr(process_registry, 'completion_queue', notices)
    background._reset_for_tests()
    sid = 'one-member-many-turns'

    def child():
        assert current_owner.get() is None
        spawned.set()
        assert finish.wait(10)
        return {'summary': 'only the member can see this outcome'}

    async def execute(_authority, _ref, row):
        return await asyncio.to_thread(background.dispatch_async_delegation, goal='test task', context=None,
            toolsets=None, role='leaf', model=None, session_key=sid, parent_session_id=sid, runner=child)

    monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
    try:
        scope = profile_scope()
        with open_persistence(scope) as store:
            seed_session(store, sid, 'bot_room')
            epoch = store.runtime.begin_epoch(instance_id='room-target')
            payload = ({'api_turn_v1': {'settings': {'room_dispatch': {'thread_id':'original-thread'}}}} if peer
                       else {})
            payload['text'] = 'original room parent'
            row, _ = store.admissions.admit(epoch=epoch, principal_id='api' if peer else 'room-owner',
                session_id=sid, request_id='room:original:1' if peer else _hosted_request_id('original'), payload=payload)
            row = store.admissions.claim(epoch=epoch, session_id=sid)
            authority = _authority(sid, scope.profile_dir, Platform.API_SERVER if peer else Platform.LOCAL)
            handle = asyncio.run(execute_finite_admission(authority, SimpleNamespace(session_id=sid), asdict(row)))
            assert handle['status'] == 'dispatched' and spawned.wait(5)
            ids = [handle['delegation_id']]
            origin = {'session_id':sid, 'admission_id':row.admission_id}
            assert room_delegations.describe(store, **origin) == {'ready':False,'delegation_ids':ids}
            with pytest.raises(AuthorityRefusal):
                room_delegations.completion_context(store, **origin, delegation_ids=ids)
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
            newer, _ = store.admissions.admit(epoch=epoch, principal_id='room-owner', session_id=sid,
                request_id='newer', payload={'text':'later room parent'})
            assert current_owner.get() is None
            finish.set()
            background._executor.shutdown(wait=True)
            assert notices.empty()
        with open_persistence(profile_scope()) as reopened:
            assert not reopened.coordination.claim_delivery(delegation_id=ids[0], claim_id='ordinary-chat')
            assert room_delegations.describe(reopened, **origin) == {'ready':True,'delegation_ids':ids}
            assert room_delegations.describe(reopened, session_id=sid, admission_id=newer.admission_id) is None
            assert room_delegations.describe(reopened, session_id='another-member', admission_id=row.admission_id) is None
            with pytest.raises(AuthorityRefusal):
                room_delegations.completion_context(reopened, **origin, delegation_ids=ids + ['foreign'])
            first = room_delegations.completion_context(reopened, **origin, delegation_ids=ids)
            assert 'only the member can see this outcome' in first
            assert first == room_delegations.completion_context(reopened, **origin, delegation_ids=ids)
    finally:
        finish.set()
        if background._executor is not None:
            background._executor.shutdown(wait=True)
        background._reset_for_tests()


def test_ordinary_admissions_have_no_room_completion_owner(tmp_path):
    ref = SimpleNamespace(session_id='sid')
    for principal, platform, request_id, payload in [
        ('user', Platform.LOCAL, 'ordinary', {'text':'original ordinary text'}),
        ('api', Platform.API_SERVER, 'api-request', {'api_turn_v1':{'settings':{'room_dispatch':None}}}),
        ('user', Platform.TELEGRAM, _hosted_request_id('spoof'), {'text':'a messaging event'}),
    ]:
        authority = _authority('sid', tmp_path, platform)
        row = {'principal_id':principal, 'request_id':request_id, 'payload':payload}
        with room_delegations.admission_scope(authority, ref, row):
            assert current_owner.get() is None


def test_verified_reporting_turn_binds_children_to_itself_instead_of_its_ancestor(tmp_path):
    row = {'principal_id': 'api', 'admission_id': 'report', 'generation': 7, 'payload': {
        'api_turn_v1': {'settings': {'room_dispatch': {'thread_id': 'thread', 'room_followup': {
            'task_id': 'original', 'execution_generation': 2, 'delegation_ids': ['old-child']}}}}}}
    authority = _authority('sid', tmp_path, Platform.API_SERVER)
    with room_delegations.admission_scope(authority, SimpleNamespace(session_id='sid'), row):
        assert current_owner.get().admission == AdmissionCompletion('sid', 'report', 7)


@pytest.mark.parametrize('opted_in', [False, True])
def test_room_member_creation_only_allows_resident_execution(hosted_owner, monkeypatch, opted_in):
    from gateway import run
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from gateway.session_local_recovery import local_adapter
    from gateway.session_managed_worker import policy_if_managed

    authority, loop, principal, _ = hosted_owner
    config = run._load_gateway_config()
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {
        **config, 'gateway': {'managed_workers': opted_in}, 'safe_mode': True, 'ignore_user_config': True,
    })
    member = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='member', profile='default',
                                    principal=principal, authorize=lambda *_: True)
    sid = member.create(profile='default', source='bot_room', title='Group: room')['session_id']
    policy = local_adapter(authority).policies[sid]
    if opted_in:
        with pytest.raises(AuthorityRefusal, match='unsupported_managed_policy'):
            policy_if_managed(policy)
    else:
        assert policy_if_managed(policy) is None


@pytest.mark.parametrize(('task', 'remove_parent'), [
    ({}, False), ({'kind': 'process'}, False), ({'kind': 'process'}, True),
], ids=['delegation', 'process', 'deleted-process-parent'])
def test_dead_owner_settles_unknown_once_without_replaying_a_generic_notice(monkeypatch, task, remove_parent):
    from persistence.authority.coordination import OwnerStamp
    from persistence.authority.runtime import Delete

    sid = 'member'
    with open_persistence(profile_scope()) as store:
        seed_session(store, sid, 'bot_room')
        epoch = store.runtime.begin_epoch(instance_id='target')
        store.admissions.admit(epoch=epoch, principal_id='room', session_id=sid, request_id='task', payload={'text':'original'})
        row = store.admissions.claim(epoch=epoch, session_id=sid)
        store.coordination.record_delegation_dispatch(delegation_id='dead-child', origin_session='room',
            origin_ui_session_id='', parent_session_id=sid, dispatched_at=1.0, owner=OwnerStamp(pid=1234, started_at=123.0),
            task=task, completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation))
        if remove_parent:
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation,
                                    outcome='completed')
            session = store.sessions.get(sid)
            store.runtime.mutate(epoch, principal_id='room', session_id=sid, request_id='remove-member-session',
                                 expected_revision=session.runtime_revision,
                                 expected_generation=session.runtime_generation, command=Delete(), owner=None)
    monkeypatch.setattr(background, '_owner_liveness', lambda: lambda pid, started: False)
    assert background.recover_abandoned_delegations() == 1
    assert background.recover_abandoned_delegations() == 0
    with open_persistence(profile_scope()) as reopened:
        origin = dict(session_id=sid, admission_id=row.admission_id)
        if remove_parent:
            assert room_delegations.describe(reopened, **origin) is None
        else:
            assert room_delegations.describe(reopened, **origin) == {'ready':True,'delegation_ids':['dead-child']}
            assert 'outcome unknown' in room_delegations.completion_context(reopened, **origin, delegation_ids=['dead-child'])
        assert reopened.coordination.reopen_admitted_completion(delegation_id='dead-child') is None
        assert reopened.coordination.take_replayable_completions() == ()


@pytest.mark.asyncio
async def test_full_cohort_rejects_more_children_and_releases_parent_turn():
    from persistence.authority.coordination import OwnerStamp
    from session_rules.hosted_tasks import validate_delegation_ids, DriverValidationError

    scope = profile_scope()
    with open_persistence(scope) as store:
        sid = 'full-cohort'
        seed_session(store, sid, 'bot_room')
        epoch = store.runtime.begin_epoch(instance_id='room')
        for name in ('original', 'next'):
            store.admissions.admit(epoch=epoch, principal_id='room', session_id=sid, request_id=_hosted_request_id(name),
                payload={'text':name})
        row = store.admissions.claim(epoch=epoch, session_id=sid)
        ids = []
        # The runner may only admit as many unique units as consumers can represent in one receipt.
        while True:
            key = f'child-{len(ids):04d}'
            try:
                validate_delegation_ids(ids + [key])
            except DriverValidationError:
                break
            store.coordination.record_delegation_dispatch(delegation_id=key, origin_session='room',
                origin_ui_session_id='', parent_session_id=sid, dispatched_at=1., owner=OwnerStamp(pid=1234, started_at=1.),
                task={}, completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation))
            ids.append(key)
        def never_run():
            pytest.fail('an excess child was launched')
        with room_delegations.admission_scope(_authority(sid, scope.profile_dir, Platform.LOCAL),
                                              SimpleNamespace(session_id=sid), asdict(row)):
            result = await asyncio.to_thread(background.dispatch_async_delegation, goal='excess', context=None, toolsets=None,
                role='leaf', model=None, session_key=sid, parent_session_id=sid, runner=never_run)
        assert result['status'] == 'rejected'
        assert room_delegations.describe(store, session_id=sid, admission_id=row.admission_id) == {'ready':False,'delegation_ids':ids}
        store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
        assert store.admissions.claim(epoch=epoch, session_id=sid).request_id == _hosted_request_id('next')
