"""Capture at dispatch, not by guessing which turn in a room session is latest."""
import asyncio
import queue
from dataclasses import asdict
from threading import Event
from types import SimpleNamespace

import pytest

from agent.subagents import background
from gateway import room_delegations
from gateway.session_finite import execute_finite_admission
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from terminal_backends.process_registry import process_registry
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize('peer', [False, True])
def test_real_child_remains_with_exact_admission_and_does_not_wake_room_session(peer, monkeypatch, tmp_path):
    home = tmp_path / 'member'
    home.mkdir()
    spawned, finish = Event(), Event()
    notices = queue.Queue()
    monkeypatch.setattr(process_registry, 'completion_queue', notices)
    background._reset_for_tests()
    sid = 'one-member-many-turns'

    def child():
        assert room_delegations.current_origin() is None
        spawned.set()
        assert finish.wait(10)
        return {'summary': 'only the member can see this outcome'}

    async def execute(_authority, _ref, row):
        return await asyncio.to_thread(background.dispatch_async_delegation, goal='test task', context=None,
            toolsets=None, role='leaf', model=None, session_key=sid, parent_session_id=sid, runner=child)

    monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
    try:
        with open_persistence(profile_scope()) as store:
            seed_session(store, sid, 'bot_room')
            epoch = store.runtime.begin_epoch(instance_id='room-target')
            payload = ({'api_turn_v1': {'settings': {'room_dispatch': {'thread_id':'original-thread'}}}} if peer
                       else {'room_delegation_tracking_v1': True})
            payload['text'] = 'original room parent'
            row, _ = store.admissions.admit(epoch=epoch, principal_id='api' if peer else 'room-owner',
                session_id=sid, request_id='original', payload=payload)
            row = store.admissions.claim(epoch=epoch, session_id=sid)
            handle = asyncio.run(execute_finite_admission(SimpleNamespace(profile_id=home), SimpleNamespace(session_id=sid), asdict(row)))
            assert handle['status'] == 'dispatched' and spawned.wait(5)
            ids = [handle['delegation_id']]
            origin = {'session_id':sid, 'admission_id':row.admission_id}
            assert room_delegations.describe(store, **origin) == {'ready':False,'delegation_ids':ids}
            with pytest.raises(AuthorityRefusal):
                room_delegations.completion_context(store, **origin, delegation_ids=ids)
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
            newer, _ = store.admissions.admit(epoch=epoch, principal_id='room-owner', session_id=sid,
                request_id='newer', payload={'text':'later room parent'})
            # A rollout can disable future dispatch while this child is still running.
            (home / 'config.yaml').write_text('hosted_rooms:\n  delegation_followups: false\n')
            async def check_disabled():
                async with room_delegations.admission_scope(sid, asdict(row), profile_id=home):
                    assert room_delegations.current_origin() is None
            asyncio.run(check_disabled())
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


@pytest.mark.asyncio
async def test_ordinary_or_unnegotiated_admission_has_no_room_delegation_owner(monkeypatch):
    monkeypatch.setattr(room_delegations, '_tracking_enabled', lambda _: pytest.fail('ordinary config read'))
    for principal, payload in [
        ('user', {'text':'original ordinary text'}),
        ('api', {'api_turn_v1':{'settings':{'room_dispatch':{'room_id':'older-peer'}}}}),
    ]:
        async with room_delegations.admission_scope('sid', {'principal_id':principal,'payload':payload}):
            assert room_delegations.current_origin() is None


@pytest.mark.asyncio
async def test_verified_reporting_turn_binds_children_to_itself_instead_of_its_ancestor():
    row = {'principal_id': 'api', 'admission_id': 'report', 'generation': 7, 'payload': {
        'api_turn_v1': {'settings': {'room_dispatch': {'thread_id': 'thread', 'room_followup': {
            'task_id': 'original', 'execution_generation': 2, 'delegation_ids': ['old-child']}}}}}}
    async with room_delegations.admission_scope('sid', row):
        assert room_delegations.current_origin() == ('sid', 'report', 7)


def test_dead_owner_settles_unknown_once_without_replaying_a_generic_notice(monkeypatch):
    from persistence.authority.coordination import OwnerStamp

    sid = 'member'
    with open_persistence(profile_scope()) as store:
        seed_session(store, sid, 'bot_room')
        epoch = store.runtime.begin_epoch(instance_id='target')
        store.admissions.admit(epoch=epoch, principal_id='room', session_id=sid, request_id='task', payload={'text':'original'})
        row = store.admissions.claim(epoch=epoch, session_id=sid)
        store.coordination.record_delegation_dispatch(delegation_id='dead-child', origin_session='room',
            origin_ui_session_id='', parent_session_id=sid, dispatched_at=1.0, owner=OwnerStamp(pid=1234, started_at=123.0),
            task={'room_delegation_owned':True}, room_parent=(sid, row.admission_id, row.generation))
    monkeypatch.setattr(background, '_owner_liveness', lambda: lambda pid, started: False)
    assert background.recover_abandoned_delegations() == 1
    assert background.recover_abandoned_delegations() == 0
    with open_persistence(profile_scope()) as reopened:
        origin = dict(session_id=sid, admission_id=row.admission_id)
        assert room_delegations.describe(reopened, **origin) == {'ready':True,'delegation_ids':['dead-child']}
        assert 'outcome unknown' in room_delegations.completion_context(reopened, **origin, delegation_ids=['dead-child'])
        assert reopened.coordination.take_replayable_completions() == ()


@pytest.mark.asyncio
async def test_full_cohort_rejects_more_children_and_releases_parent_turn():
    from persistence.authority.coordination import OwnerStamp
    from session_rules.hosted_tasks import validate_delegation_ids, DriverValidationError

    with open_persistence(profile_scope()) as store:
        sid = 'full-cohort'
        seed_session(store, sid, 'bot_room')
        epoch = store.runtime.begin_epoch(instance_id='room')
        for name in ('original', 'next'):
            store.admissions.admit(epoch=epoch, principal_id='room', session_id=sid, request_id=name,
                payload={'text':name,'room_delegation_tracking_v1':True})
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
                task={'room_delegation_owned':True}, room_parent=(sid, row.admission_id, row.generation))
            ids.append(key)
        def never_run():
            pytest.fail('an excess child was launched')
        async with room_delegations.admission_scope(sid, asdict(row)):
            result = await asyncio.to_thread(background.dispatch_async_delegation, goal='excess', context=None, toolsets=None,
                role='leaf', model=None, session_key=sid, parent_session_id=sid, runner=never_run)
        assert result['status'] == 'rejected'
        assert room_delegations.describe(store, session_id=sid, admission_id=row.admission_id) == {'ready':False,'delegation_ids':ids}
        store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
        assert store.admissions.claim(epoch=epoch, session_id=sid).request_id == 'next'
