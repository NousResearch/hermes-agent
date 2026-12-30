"""Capture detached subagent and terminal completions at dispatch for the exact room admission."""
import asyncio
from dataclasses import asdict
from functools import partial
import json
import queue
import shlex
from threading import Event
from types import SimpleNamespace

import pytest

from agent.completion_notices.ownership import current_owner
from agent.subagents import background
from gateway import room_delegations
from gateway.config import Platform
from gateway.session_context import clear_session_vars, scoped_current_session_id, set_session_vars
from gateway.session_finite import execute_finite_admission
from persistence.authority.completion_ownership import AdmissionCompletion
from persistence.authority.coordination import OwnerStamp
from persistence.authority.runtime import Delete
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from session_rules.hosted_tasks import DriverValidationError, validate_delegation_ids
from terminal_backends import process_registry as process_module
from tests.fixtures.storage_seed import seed_session
from tools.terminal_tool_background import spawn_background_process


def _authority(sid, home_or_store, platform):
    persistence = SimpleNamespace(scope=profile_scope(home=home_or_store)) if not hasattr(home_or_store, 'coordination') else home_or_store
    return SimpleNamespace(profile_id=getattr(persistence, 'scope', None) and persistence.scope.profile_dir or home_or_store,
                           persistence=persistence, sessions={sid: SimpleNamespace(source=SimpleNamespace(platform=platform))})


def _hosted_request_id(task, thread='thread'):
    return 'hosted:' + json.dumps([{'room_id': 'room', 'task_id': task, 'thread_id': thread, 'turn_id': 'turn'}, 1])


def _claim_turn(store, sid, *, peer=False, task='original', thread='original-thread', text='original room parent', request_id=None):
    seed_session(store, sid, 'bot_room')
    epoch = store.runtime.begin_epoch(instance_id='room-target')
    payload = {'text': text, **({'api_turn_v1': {'settings': {'room_dispatch': {'thread_id': thread}}}} if peer else {})}
    principal = 'api' if peer else 'room-owner'
    req = request_id or (f'room:{task}:1' if peer else _hosted_request_id(task, thread=thread))
    store.admissions.admit(epoch=epoch, principal_id=principal, session_id=sid, request_id=req, payload=payload)
    return epoch, store.admissions.claim(epoch=epoch, session_id=sid)


@pytest.mark.parametrize('peer', [False, True])
def test_real_child_remains_with_exact_admission_and_does_not_wake_room_session(peer, monkeypatch):
    spawned, finish, notices = Event(), Event(), queue.Queue()
    monkeypatch.setattr(process_module.process_registry, 'completion_queue', notices)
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
            epoch, row = _claim_turn(store, sid, peer=peer)
            authority = _authority(sid, scope.profile_dir, Platform.API_SERVER if peer else Platform.LOCAL)
            handle = asyncio.run(execute_finite_admission(authority, SimpleNamespace(session_id=sid), asdict(row)))
            assert handle['status'] == 'dispatched' and spawned.wait(5)
            ids, origin = [handle['delegation_id']], {'session_id': sid, 'admission_id': row.admission_id}
            assert room_delegations.describe(store, **origin) == {'ready': False, 'delegation_ids': ids}
            with pytest.raises(AuthorityRefusal):
                room_delegations.completion_context(store, **origin, delegation_ids=ids)
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
            newer, _ = store.admissions.admit(epoch=epoch, principal_id='room-owner', session_id=sid,
                                              request_id='newer', payload={'text': 'later room parent'})
            assert current_owner.get() is None
            finish.set()
            background._executor.shutdown(wait=True)
            assert notices.empty()
        with open_persistence(profile_scope()) as reopened:
            assert not reopened.coordination.claim_delivery(delegation_id=ids[0], claim_id='ordinary-chat')
            assert room_delegations.describe(reopened, **origin) == {'ready': True, 'delegation_ids': ids}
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
        ('user', Platform.LOCAL, 'ordinary', {'text': 'original ordinary text'}),
        ('api', Platform.API_SERVER, 'api-request', {'api_turn_v1': {'settings': {'room_dispatch': None}}}),
        ('user', Platform.TELEGRAM, _hosted_request_id('spoof'), {'text': 'a messaging event'}),
    ]:
        row = {'principal_id': principal, 'request_id': request_id, 'payload': payload}
        with room_delegations.admission_scope(_authority('sid', tmp_path, platform), ref, row):
            assert current_owner.get() is None


def test_verified_reporting_turn_binds_children_to_itself_instead_of_its_ancestor(tmp_path):
    row = {'principal_id': 'api', 'admission_id': 'report', 'generation': 7, 'payload': {
        'api_turn_v1': {'settings': {'room_dispatch': {'thread_id': 'thread', 'room_followup': {
            'task_id': 'original', 'execution_generation': 2, 'delegation_ids': ['old-child']}}}}}}
    with room_delegations.admission_scope(_authority('sid', tmp_path, Platform.API_SERVER), SimpleNamespace(session_id='sid'), row):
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
    sid = 'member'
    with open_persistence(profile_scope()) as store:
        epoch, row = _claim_turn(store, sid, request_id='task', text='original')
        store.coordination.record_delegation_dispatch(
            delegation_id='dead-child', origin_session='room', origin_ui_session_id='', parent_session_id=sid,
            dispatched_at=1.0, owner=OwnerStamp(pid=1234, started_at=123.0), task=task,
            completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation))
        if remove_parent:
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
            session = store.sessions.get(sid)
            store.runtime.mutate(epoch, principal_id='room', session_id=sid, request_id='remove-member-session',
                                 expected_revision=session.runtime_revision, expected_generation=session.runtime_generation,
                                 command=Delete(), owner=None)
    monkeypatch.setattr(background, '_owner_liveness', lambda: lambda pid, started: False)
    assert background.recover_abandoned_delegations() == 1
    assert background.recover_abandoned_delegations() == 0
    with open_persistence(profile_scope()) as reopened:
        origin = dict(session_id=sid, admission_id=row.admission_id)
        if remove_parent:
            assert room_delegations.describe(reopened, **origin) is None
        else:
            assert room_delegations.describe(reopened, **origin) == {'ready': True, 'delegation_ids': ['dead-child']}
            assert 'outcome unknown' in room_delegations.completion_context(reopened, **origin, delegation_ids=['dead-child'])
        assert reopened.coordination.reopen_admitted_completion(delegation_id='dead-child') is None
        assert reopened.coordination.take_replayable_completions() == ()


@pytest.mark.asyncio
async def test_full_cohort_rejects_more_children_and_releases_parent_turn():
    scope, sid = profile_scope(), 'full-cohort'
    with open_persistence(scope) as store:
        epoch, row = _claim_turn(store, sid, task='original', thread='thread', text='original')
        store.admissions.admit(epoch=epoch, principal_id='room', session_id=sid,
                               request_id=_hosted_request_id('next'), payload={'text': 'next'})
        ids = []
        # The runner may only admit as many unique units as consumers can represent in one receipt.
        while True:
            key = f'child-{len(ids):04d}'
            try:
                validate_delegation_ids(ids + [key])
            except DriverValidationError:
                break
            store.coordination.record_delegation_dispatch(
                delegation_id=key, origin_session='room', origin_ui_session_id='', parent_session_id=sid,
                dispatched_at=1., owner=OwnerStamp(pid=1234, started_at=1.), task={},
                completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation))
            ids.append(key)
        with room_delegations.admission_scope(_authority(sid, scope.profile_dir, Platform.LOCAL),
                                              SimpleNamespace(session_id=sid), asdict(row)):
            result = await asyncio.to_thread(background.dispatch_async_delegation, goal='excess', context=None, toolsets=None,
                role='leaf', model=None, session_key=sid, parent_session_id=sid,
                runner=lambda: pytest.fail('an excess child was launched'))
        assert result['status'] == 'rejected'
        assert room_delegations.describe(store, session_id=sid, admission_id=row.admission_id) == {'ready': False, 'delegation_ids': ids}
        store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed')
        assert store.admissions.claim(epoch=epoch, session_id=sid).request_id == _hosted_request_id('next')


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("peer", [False, True], ids=["local", "linked-peer"])
async def test_notify_process_returns_only_to_the_exact_room_admission(monkeypatch, tmp_path, peer):
    registry = process_module.ProcessRegistry()
    monkeypatch.setattr(process_module, "process_registry", registry)
    release, sid, output = tmp_path / "release", "room-member", "process result for the original room turn"
    secret = "ghp_" + "Ab3dE5gH7jK9mN1pQ3sT5vX7zB9dF1hJ3kL5"
    command = f"while [ ! -f {shlex.quote(str(release))} ]; do sleep 0.1; done; printf '%s\n' {shlex.quote(output + ' ' + secret)}"
    platform = Platform.API_SERVER if peer else Platform.LOCAL

    async def execute(_authority, _ref, _row):
        tokens = set_session_vars(platform=platform.value, source="bot_room", session_key=sid,
                                  session_id=sid, chat_id=sid, async_delivery=not peer)
        try:
            return json.loads(await asyncio.to_thread(
                spawn_background_process, command=command, env=None, env_type="local", effective_task_id=sid,
                task_id=sid, session_key=sid, workdir=None, cwd=str(tmp_path), effective_pty=False,
                notify_on_complete=True, watch_patterns=None, approval_note=None, pty_disabled_reason=None))
        finally:
            clear_session_vars(tokens)

    monkeypatch.setattr("gateway.session_ingress.execute_admission", execute)
    scope, launch_scope, session = profile_scope(home=tmp_path / "member-home"), profile_scope(), None
    try:
        with open_persistence(scope) as store:
            epoch, row = _claim_turn(store, sid, peer=peer, task="task", thread="original-room-thread", text="Run the background process")
            result = await execute_finite_admission(_authority(sid, store, platform), SimpleNamespace(session_id=sid), asdict(row))
            session = registry.get(result["session_id"])
            ids, origin = [session.id], {"session_id": sid, "admission_id": row.admission_id}
            assert room_delegations.describe(store, **origin) == {"ready": False, "delegation_ids": ids}
            assert result.get("notify_on_complete") is True, result
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome="completed")
            newer, _ = store.admissions.admit(epoch=epoch, principal_id="api", session_id=sid, request_id="later",
                                              payload={"text": "A later request on the same member"})
            release.touch()
            assert await asyncio.to_thread(session._completion_event.wait, 5)
            assert not registry.pending_watchers and registry.completion_queue.empty()
            with scoped_current_session_id(sid):
                retained = process_module.ProcessRegistry().poll(session.id)
            assert retained["status"] == "exited" and "completion_handoff" not in retained
        with open_persistence(scope) as reopened:
            assert room_delegations.describe(reopened, **origin) == {"ready": True, "delegation_ids": ids}
            assert room_delegations.describe(reopened, session_id=sid, admission_id=newer.admission_id) is None
            context = room_delegations.completion_context(reopened, **origin, delegation_ids=ids)
            assert output in context and str(release) not in context and secret not in context
            assert room_delegations.child_activity(reopened, **origin) == []
            assert reopened.coordination.take_replayable_completions() == ()
        with open_persistence(launch_scope) as launch:
            assert room_delegations.describe(launch, **origin) is None
    finally:
        release.touch()
        if session is not None:
            assert await asyncio.to_thread(session._completion_event.wait, 5)


@pytest.mark.platforms("posix")
def test_unlaunched_process_is_withdrawn_and_instant_exit_reports_once(monkeypatch, tmp_path):
    registry = process_module.ProcessRegistry()
    monkeypatch.setattr(process_module, "process_registry", registry)
    sid, ref = "room-member", SimpleNamespace(session_id="room-member")
    launch = partial(spawn_background_process, command="printf owned-success", env=None, env_type="local",
                     effective_task_id=sid, task_id=sid, session_key=sid, workdir=None, cwd=str(tmp_path),
                     effective_pty=False, notify_on_complete=True, watch_patterns=["owned-success"],
                     approval_note=None, pty_disabled_reason=None, heartbeat_seconds=30)
    actual_spawn = registry.spawn_local

    def finish_before_return(*args, **kwargs):
        session = actual_spawn(*args, **kwargs)
        assert session._completion_event.wait(5)
        return session

    with open_persistence(profile_scope()) as store:
        _epoch, row = _claim_turn(store, sid, request_id="hosted:test", text="launch a command")
        origin = {"session_id": sid, "admission_id": row.admission_id}
        with room_delegations.admission_scope(_authority(sid, store, Platform.LOCAL), ref, asdict(row)):
            with monkeypatch.context() as patch:
                patch.setattr(registry, "_spawn_job", lambda *a, **kw: (_ for _ in ()).throw(OSError("fixture: command could not launch")))
                refused = json.loads(launch())
            assert refused["exit_code"] == -1 and "session_id" not in refused
            assert room_delegations.describe(store, **origin) is None and store.coordination.list_inflight_delegations() == ()
            monkeypatch.setattr(registry, "spawn_local", finish_before_return)
            finished = json.loads(launch())
        ids = [finished["session_id"]]
        assert finished["notify_on_complete"] is True and finished["watch_patterns_ignored"] and finished["heartbeat_ignored"]
        assert room_delegations.describe(store, **origin) == {"ready": True, "delegation_ids": ids}
        assert room_delegations.completion_context(store, **origin, delegation_ids=ids).count("owned-success") == 1
        assert registry.completion_queue.empty() and not registry.pending_watchers
