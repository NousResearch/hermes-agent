"""A group's directory belongs to the room's member sessions, at discussion time."""
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from gateway import hosted_room_driver as tasks, hosted_rooms, run
from gateway.hosted_room_context import set_room_workspace
from gateway.session_hosted_service import CanonicalHostedRoomService
from gateway.session_local_recovery import local_adapter
from gateway.session_policy import restore_policy
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import HostedTaskIdentity
from persistence_assembly import open_persistence, profile_scope
from tests.gateway.test_session_hosted_transport import _server
from tui_gateway.hosted_room_driver import HostedRoomBinding


@pytest.fixture(params=['default', 'other'])
def member_route(hosted_owner, tmp_path, monkeypatch, request):
    """For a sibling Bot the source owns a separate room store and attests over real private sockets."""
    from gateway.session_hosted_transport import install_hosted_transport
    authority, loop, _, _ = hosted_owner
    if request.param == 'default':
        yield CanonicalHostedRoomService(authority, loop), 'default'
        return
    source = tmp_path / 'source'
    target = source / 'profiles' / 'other'
    source.mkdir(mode=0o700)
    target.mkdir(parents=True, mode=0o700)
    monkeypatch.setenv('HERMES_HOME', str(source))
    authority.profile_id = str(target)
    with open_persistence(profile_scope(home=source)) as store:
        owner = SimpleNamespace(profile_id=str(source), persistence=store,
                                epoch=store.runtime.begin_epoch(instance_id='source'))
        service = CanonicalHostedRoomService(owner, loop)
        servers = [_server(source), _server(target)]
        install_hosted_transport(servers[0], owner, loop, attest=service.attest)
        install_hosted_transport(servers[1], authority, loop, attest=lambda *args: None)
        try:
            for server in servers:
                assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
            yield service, 'other'
        finally:
            for server in servers:
                asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


@pytest.mark.parametrize('backend', ['local', 'ssh'])
def test_room_member_workspace_follows_discussion_across_moves_and_reset(
        hosted_owner, monkeypatch, tmp_path, member_route, backend):
    from terminal_backends import terminal_scope
    authority, _, _, _ = hosted_owner
    service, profile = member_route
    store = service.store
    member_store = authority.persistence
    if backend == 'ssh':
        monkeypatch.setattr(terminal_scope, 'build_profile_terminal_scope',
                            lambda *a, **kw: {'TERMINAL_ENV': 'ssh', 'TERMINAL_CWD': '/srv/isolated'})
    # The real workspace mutation evicts the cached agent and publishes session.info.
    monkeypatch.setattr(authority.runner, '_adapter_for_source', lambda source: local_adapter(authority), raising=False)
    monkeypatch.setattr(authority.runner, '_evict_cached_agent', lambda route: None, raising=False)
    monkeypatch.setattr(run, '_load_gateway_config', lambda path=None: {'model': {'default': 'fixture'}})
    homes = {'default': Path(service.authority.profile_id), 'other': tmp_path / 'profiles' / 'other'}
    homes[profile] = Path(authority.profile_id)
    monkeypatch.setattr(service, 'profile_homes', lambda: homes)
    gateway = hosted_rooms.local_authority_gateway_id()
    service.insert_room(room_id='room', name='Room', owner='alice', members=[
        {'member_id': name, 'profile': name, 'handle': name} for name in homes])
    lease = tasks.acquire_lease(store, placement='profile', room_id='room', gateway_id=gateway, authority_epoch=1,
                                process_generation='test', ttl_seconds=120, clock=time.time)
    idle = SimpleNamespace(status=lambda _: {'working': False, 'blocked': False, 'pending_actions': []})
    folders = [tmp_path / 'first project', tmp_path / 'second']
    for folder in folders:
        folder.mkdir()
    session_id = original = None
    for index, folder in enumerate([str(folders[0]), str(folders[1]), '']):
        set_room_workspace(store, placement='profile', room_id='room', event_id=f'folder-{index}',
                           cwd=folder, service=idle)
        message = hosted_rooms.append_event(
            store, placement='profile', room_id='room', event_id=f'message-{index}', kind='message.user',
            actor={'kind': 'user', 'id': 'desktop'}, payload={'text': 'hello', 'thread_id': f'thread-{index}'},
            authority_gateway_id=gateway, authority_epoch=1)
        if index == 0:
            # A later selection cannot redirect a discussion that is already in the room log.
            set_room_workspace(store, placement='profile', room_id='room', event_id='later',
                               cwd=str(folders[1]), service=idle)
        task_id = HostedTaskIdentity('room', f'task-{index}', f'thread-{index}', f'turn-{index}')
        tasks.admit_task(store, task_id, placement='profile', clock=time.time, payload={
            'target_member_id': profile, 'target_profile': profile, 'source_event_seq': message['seq'],
            'prompt': 'hello'})
        attempt = tasks.start_task(store, task_id, lease, placement='profile',
                                   expected_cancel_generation=0, clock=time.time)
        if index == 0 and profile == 'other':
            # An older target cannot silently discard the folder. A new attempt still uses
            # the directory at the opening message, even after another selection.
            selector = dict(room_id='room', member_id=profile, profile=profile)
            legacy = dict(task=asdict(task_id), execution_generation=1, prompt='hello',
                          _target_home=authority.profile_id)
            with pytest.raises(AuthorityRefusal, match='runtime_coordination_required'):
                service.attest(selector, 'submit', legacy)
            tasks.requeue_not_admitted_task(store, attempt, placement='profile', clock=time.time)
            attempt = tasks.start_task(store, task_id, lease, placement='profile',
                                       expected_cancel_generation=0, clock=time.time)
            assert attempt.execution_generation == 2
        task = tasks.get_task(store, task_id, placement='profile')
        rpc = service._resolve_member_transport(HostedRoomBinding('room', gateway, 1), task)
        coords = dict(profile=profile, source='bot_room')
        if session_id is None:
            session_id = rpc.create(**coords, title='Group: room')['session_id']
            original = restore_policy(member_store.bindings.receipt(session_id).policy).cwd
        args = dict(**coords, session_id=session_id, prompt='hello', task=task_id,
                    execution_generation=attempt.execution_generation, on_terminal=None)
        admission = rpc.submit(**args)
        assert rpc.submit(**args)['admission_id'] == admission['admission_id']
        policy = restore_policy(member_store.bindings.receipt(session_id).policy)
        expected = Path(folder or original).resolve()
        assert Path(policy.cwd) == Path(member_store.sessions.get(session_id).cwd) == expected
        terminal_cwd = json.loads(policy.terminal_json)['TERMINAL_CWD']
        if backend == 'ssh':
            assert terminal_cwd == '/srv/isolated'
        else:
            assert Path(terminal_cwd) == expected
        entry = member_store.admissions.claim(epoch=authority.epoch, session_id=session_id)
        member_store.admissions.settle(epoch=authority.epoch, admission_id=entry.admission_id,
                                       generation=entry.generation, outcome='completed',
                                       result={'result': {'final_response': 'ok'}, 'usage': {}})
        tasks.settle_task(store, attempt, placement='profile', settlement_id=f'settlement-{index}', status='settled',
                          result={'text': 'ok'}, clock=time.time)


@pytest.mark.parametrize('remote_cwd', ['/srv/member', None])
def test_repair_a_host_path_frozen_in_an_isolated_room_terminal(tmp_path, monkeypatch, remote_cwd):
    from gateway.session_mutation_policy import workspace_terminal
    from terminal_backends import terminal_scope

    previous, current = str(tmp_path / 'old'), str(tmp_path / 'new')
    frozen = {'TERMINAL_ENV': 'ssh', 'TERMINAL_CWD': previous, 'TERMINAL_SSH_HOST': 'frozen'}
    defaults = {'TERMINAL_ENV': 'ssh', 'TERMINAL_SSH_HOST': 'new'}
    if remote_cwd:
        defaults['TERMINAL_CWD'] = remote_cwd
    monkeypatch.setattr(terminal_scope, 'build_profile_terminal_scope', lambda home: defaults)
    policy = SimpleNamespace(source='bot_room', cwd=previous, terminal_json=json.dumps(frozen))
    repaired = workspace_terminal(policy, current, tmp_path)
    assert repaired.get('TERMINAL_CWD') == remote_cwd
    assert repaired['TERMINAL_SSH_HOST'] == 'frozen'

    # Explicit moves of ordinary chats still update both working directories.
    policy.source = 'gui'
    assert workspace_terminal(policy, current, tmp_path)['TERMINAL_CWD'] == current


@pytest.mark.parametrize('other_profile', [False, True])
@pytest.mark.parametrize('failure', ['missing', 'session_busy', 'revision_conflict', 'lease'])
def test_workspace_refusal_is_known_before_submit(hosted_owner, tmp_path, monkeypatch, other_profile, failure):
    from gateway import session_mutations
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from gateway.session_hosted_transport import HostedRoomOwnerRPC, install_hosted_transport
    from persistence.core.errors import TurnLeaseLost

    authority, loop, principal, _ = hosted_owner
    selector = dict(room_id='room', member_id='member', profile='default')
    folder = tmp_path / 'project'
    attempts = []

    async def refuse(authority, principal, ref, move):
        attempts.append(move['request_id'])
        if failure == 'lease':
            raise TurnLeaseLost(ref.session_id)
        raise AuthorityRefusal(failure)

    if failure != 'missing':
        folder.mkdir()
        monkeypatch.setattr(session_mutations, 'mutate_session', refuse)
    servers = []
    if other_profile:
        source, target = tmp_path / 'source', tmp_path / 'target'
        source.mkdir(mode=0o700)
        target.mkdir(mode=0o700)
        authority.profile_id = str(target)

        def attest(selector, operation, params):
            return {'owner': 'room-owner', 'target_home': str(target), 'workspace': str(folder),
                    'prompt': 'hello', 'attachments': []}

        servers = [_server(source), _server(target)]
        install_hosted_transport(servers[0], SimpleNamespace(profile_id=str(source)), loop, attest=attest)
        install_hosted_transport(servers[1], authority, loop, attest=lambda *args: None)
        rpc = HostedRoomOwnerRPC(home=target, source_home=source, **selector, workspace_for_task=lambda _: str(folder))
    else:
        rpc = HostedRoomAuthorityRPC(authority, loop, **selector, principal=principal,
                                     authorize=lambda *args: True, workspace_for_task=lambda _: str(folder))
    try:
        for server in servers:
            assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
        coords = dict(profile='default', source='bot_room')
        sid = rpc.create(**coords, title='Group: room')['session_id']
        task = HostedTaskIdentity('room', 'task', 'thread', 'turn')
        with pytest.raises(AuthorityRefusal) as caught:
            rpc.submit(**coords, session_id=sid, prompt='hello', task=task, execution_generation=1,
                       on_terminal=lambda _: None)
        if failure == 'missing':
            assert caught.value.reason == 'workspace_unavailable' and caught.value.refused_before_submit
        else:
            assert caught.value.reason == 'session_busy' and caught.value.not_admitted
            assert len(attempts) == (2 if failure == 'revision_conflict' else 1)
        assert not authority.persistence.admissions.list(session_id=sid, pending_only=False)
        assert not rpc.callbacks
    finally:
        for server in servers:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


def test_older_target_is_refused_before_transmitting_a_workspace_turn(tmp_path, monkeypatch):
    from gateway import session_hosted_transport as transport

    def old_target(home, verb, envelope):
        assert envelope['operation'] == 'resume', "An old daemon must never receive the submit"
        return {'session_id': 'member-session', 'title': 'Group: room'}

    monkeypatch.setattr(transport, 'owner_request', old_target)
    rpc = transport.HostedRoomOwnerRPC(home=tmp_path, source_home=tmp_path / 'source', room_id='room',
                                       member_id='other', profile='other', workspace_for_task=lambda _: str(tmp_path))
    coords = dict(profile='other', source='bot_room', session_id='member-session')
    rpc.resume(**coords)
    with pytest.raises(AuthorityRefusal, match='runtime_coordination_required') as caught:
        rpc.submit(**coords, task=HostedTaskIdentity('room', 'task', 'thread', 'turn'), execution_generation=1,
                   prompt='hello', on_terminal=None)
    assert caught.value.refused_before_submit
